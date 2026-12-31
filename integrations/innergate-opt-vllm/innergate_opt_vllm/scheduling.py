"""Prompt splits on the Qwen4 engine's chunk boundaries (innergate, 2026-12-23).

The engine runs a prompt in chunks of 128 tokens and every other token alone, a device step each.
vLLM cuts a prompt wherever a step's token budget ends, so a cut inside a chunk would leave the
prompt's following tokens to single steps. These schedulers end every unfinished piece of a prompt
on a chunk boundary.

With `QWEN4_SHARE=1` the engine's chips step ahead of the scheduler, each at its own pace. A step then
has only the users whose token is made, and a prompt goes over without its last token, which follows
once the prompt ran: no step waits for a prompt.
"""

from __future__ import annotations

import importlib
import os
import secrets
from typing import TYPE_CHECKING

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

if TYPE_CHECKING:
    from vllm.v1.request import Request

CHUNK = 128


def aligned(total: int, computed: int, new: int) -> int:
    """How many of `new` tokens after `computed` to run: all when they finish the `total`, else up to
    the last chunk boundary, none when no boundary is reached."""
    end = computed + new
    return new if end >= total else max(end - end % CHUNK - computed, 0)


def held_back(total: int, computed: int, new: int) -> int:
    """[`aligned`], but a prompt's last token waits for a step of its own."""
    new = aligned(total, computed, new)
    return new - 1 if new > 1 and computed + new >= total else new


class _Chunked:
    """What both schedulers change of vLLM's."""

    ahead = os.environ.get("QWEN4_SHARE") == "1"
    # The engine's module whose `ready` answers.
    family = "qwen4_moe"
    # The running users whose token is not made yet, as the step began.
    _waiting_for: frozenset[str] = frozenset()

    def schedule(self, *args, **kwargs):
        if self.ahead:
            self._waiting_for = self._not_ready()
        return super().schedule(*args, **kwargs)

    def _not_ready(self) -> frozenset[str]:
        ready = importlib.import_module(f"furiosa_opt_engine.{self.family}").ready
        users = [(request, self._key(request)) for request in self.running]
        users = [(request, key) for request, key in users if key is not None]
        last = [r.num_prompt_tokens - r.num_computed_tokens == 1 for r, _ in users]
        # A new request can start at once if a place is free: no waiting for the others then.
        full = len(self.running) >= self.max_num_running_reqs
        patience = 0.0 if len(users) < len(self.running) or (self.waiting and not full) else 0.002
        # The engine drops every user that is not in this list.
        made = ready([key for _, key in users], last, patience)
        return frozenset(r.request_id for (r, _), made in zip(users, made, strict=True) if not made)

    def _key(self, request: Request) -> int | None:
        """The block the engine knows a user by: the first of its first recurrent group."""
        blocks = self.kv_cache_manager.get_block_ids(request.request_id)
        return blocks[1][0] if len(blocks) > 1 and blocks[1] else None

    def _reserve_prefill_lookahead(
        self, request: Request, num_computed_tokens: int, num_new_tokens: int
    ) -> int:
        new = super()._reserve_prefill_lookahead(request, num_computed_tokens, num_new_tokens)
        if not self.ahead:
            return aligned(request.num_tokens, num_computed_tokens, new)
        if request.request_id in self._waiting_for:
            return 0
        return held_back(request.num_tokens, num_computed_tokens, new)


class ChunkedScheduler(_Chunked, Scheduler):
    pass


class AsyncChunkedScheduler(_Chunked, AsyncScheduler):
    pass


# The number the NemoChonk engine knows each running request by. A request's blocks do not name it: with prefix caching
# users share the first ones, and the block of the running state changes.
NUMBERS: dict[str, int] = {}


class _Mistral5:
    """NemoChonk Nano's chips always step ahead, and keep the pages and states that vLLM's prefix cache counts on.

    vLLM decides what a prompt goes on from. The engine is told which block numbers stand for which part of which text,
    and reads again whatever it does not have: a hit can cost time, but not change an answer."""

    ahead = True
    family = "mistral5"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._seeds: dict[str, int] = {}
        interval = self.cache_config.prefix_cache_retention_interval
        # Without an interval vLLM keeps the state after every block.
        self._every = 1 if interval is None else interval // self.block_size

    def schedule(self, *args, **kwargs):
        output = super().schedule(*args, **kwargs)
        engine = importlib.import_module("furiosa_opt_engine.mistral5")
        cached = output.scheduled_cached_reqs
        begun = {new.req_id: new.num_computed_tokens for new in output.scheduled_new_reqs}
        resumed = zip(cached.req_ids, cached.num_computed_tokens, strict=True)
        begun |= {req_id: computed for req_id, computed in resumed if req_id in cached.resumed_req_ids}
        for req_id in output.num_scheduled_tokens:
            request = self.requests[req_id]
            if req_id in begun:
                known = list(request.all_token_ids[: begun[req_id]])
                engine.introduce(self._key(request), known, self._sampling(request))
            if req_id in begun or request.num_output_tokens == 0:
                pages, states = self.kv_cache_manager.get_block_ids(req_id)[:2]
                engine.numbers(self._key(request), pages, states, self._every)
        return output

    def _sampling(self, request: Request) -> tuple[float, float, int, float, int] | None:
        """How the engine draws the request's tokens; none if it takes the best."""
        params = request.sampling_params
        if params is None or params.temperature == 0:
            return None
        # Without a seed any will do, but one: a request that starts anew goes on as before.
        seed = params.seed if params.seed is not None else self._seeds.setdefault(request.request_id, secrets.randbits(64))
        return params.temperature, params.top_p, max(params.top_k, 0), params.min_p, seed % 2**64

    def _not_ready(self) -> frozenset[str]:
        for gone in self._seeds.keys() - self.requests.keys():
            del self._seeds[gone]
        for gone in NUMBERS.keys() - self.requests.keys():
            del NUMBERS[gone]
        return super()._not_ready()

    def _key(self, request: Request) -> int:
        if request.request_id not in NUMBERS:
            taken = set(NUMBERS.values())
            NUMBERS[request.request_id] = next(n for n in range(1, len(taken) + 2) if n not in taken)
        return NUMBERS[request.request_id]


class Mistral5Scheduler(_Mistral5, ChunkedScheduler):
    pass


class AsyncMistral5Scheduler(_Mistral5, AsyncChunkedScheduler):
    pass
