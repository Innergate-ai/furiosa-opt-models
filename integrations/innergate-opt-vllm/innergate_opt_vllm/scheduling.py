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

import hashlib
import importlib
import os
import secrets
from typing import TYPE_CHECKING

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

if TYPE_CHECKING:
    from vllm.v1.structured_output import StructuredOutputManager
    from vllm.v1.structured_output.backend_types import StructuredOutputGrammar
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


def _grammar(manager: StructuredOutputManager, request: Request) -> StructuredOutputGrammar:
    """A second grammar of the request, in its start state. Not by vLLM's own `compile_grammar` for guidance, which passes the
    text through the backend: two threads could swap theirs."""
    from vllm.v1.structured_output.backend_guidance import GuidanceBackend, GuidanceGrammar, serialize_guidance_grammar

    backend = manager.backend
    if not isinstance(backend, GuidanceBackend):
        return manager._create_grammar(request)
    import llguidance

    kind, text = request.structured_output_request.structured_output_key
    text = serialize_guidance_grammar(
        kind, text, backend.disable_any_whitespace, backend.disable_additional_properties
    )
    grammar = GuidanceGrammar(
        ll_matcher=llguidance.LLMatcher(backend.ll_tokenizer, text),
        ll_tokenizer=backend.ll_tokenizer,
        vocab_size=backend.vocab_size,
    )
    grammar.check_error()
    return grammar


def _owner(salt: str | None) -> int:
    """The engine's number for those who share a cache: requests with the same `cache_salt`, or all without one."""
    return int.from_bytes(hashlib.sha256(salt.encode()).digest()[:8], "little") if salt else 0


class _Mistral5:
    """NemoChonk Nano's chips always step ahead, and keep the pages and states that vLLM's prefix cache counts on.

    vLLM decides what a prompt goes on from. The engine is told which block numbers stand for which part of which text,
    and reads again whatever it does not have: a hit can cost time, but not change an answer."""

    ahead = True
    family = "mistral5"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._seeds: dict[str, int] = {}
        # Whether a request's grammar holds from its first token on, or from the end of its reasoning.
        self._constrained: dict[str, bool] = {}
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
                engine.introduce(self._key(request), known, self._sampling(request), self._guide(request), _owner(request.cache_salt))
            if req_id in begun or request.num_output_tokens == 0:
                pages, states = self.kv_cache_manager.get_block_ids(req_id)[:2]
                engine.numbers(self._key(request), pages, states, self._every)
        return output

    def make_stats(self, spec_decoding_stats=None, *args, **kwargs):
        """vLLM's counters of guessed tokens, which the engine guesses and checks: a step's tokens come back one a call."""
        count = int(os.environ.get("NEMO_GUESS_TOKENS") or 0)
        if count and self.log_stats:
            from vllm.v1.spec_decode.metrics import SpecDecodingStats

            steps, guesses, held = importlib.import_module("furiosa_opt_engine.mistral5").guessed()
            if steps:
                spec_decoding_stats = SpecDecodingStats.new(count)
                spec_decoding_stats.num_drafts = steps
                spec_decoding_stats.num_draft_tokens = guesses
                spec_decoding_stats.num_accepted_tokens = sum(held)
                spec_decoding_stats.num_accepted_tokens_per_pos = held[:count]
                spec_decoding_stats.num_draft_tokens_per_pos = [steps] * count
        return super().make_stats(spec_decoding_stats, *args, **kwargs)

    def get_grammar_bitmask(self, scheduler_output):
        # The engine has asked the grammars itself, steps ago. vLLM's own still checks every token that comes back.
        return None

    def _update_after_schedule(self, scheduler_output) -> None:
        super()._update_after_schedule(scheduler_output)
        # No token has to be back before the next one can be chosen.
        scheduler_output.pending_structured_output_tokens = False

    def _guide(self, request: Request):
        """What the engine asks for the tokens that may come next; none if any may."""
        structured = request.structured_output_request
        if structured is None:
            return None
        from innergate_opt_vllm.guide import Guide

        manager = self.structured_output_manager
        prompt = list(request.prompt_token_ids or [])
        if request.request_id not in self._constrained:
            # As vLLM decides it, before any token: later it notes the end of the reasoning in the request.
            self._constrained[request.request_id] = manager._get_constraint_start(request, ()) == 0
        ended = None
        if not self._constrained[request.request_id]:
            # A parser of its own: the request's belongs to vLLM's side, which is some tokens behind.
            reasoner = manager.reasoner_cls(tokenizer=manager.tokenizer, **(structured.reasoning_parser_kwargs or {}))
            ended = reasoner.is_reasoning_end_streaming
        return Guide(
            compile=lambda: _grammar(manager, request),
            allocate=lambda: manager.backend.allocate_token_bitmask(1),
            ended=ended,
            prompt=prompt,
            output=list(request.output_token_ids),
        )

    def _sampling(self, request: Request) -> tuple[float, float, int, float, int] | None:
        """How the engine draws the request's tokens; none if it takes the best."""
        params = request.sampling_params
        if params is None or params.temperature == 0:
            return None
        # Without a seed any will do, but one: a request that starts anew goes on as before.
        seed = params.seed if params.seed is not None else self._seeds.setdefault(request.request_id, secrets.randbits(64))
        return params.temperature, params.top_p, max(params.top_k, 0), params.min_p, seed % 2**64

    def _not_ready(self) -> frozenset[str]:
        for kept in (self._seeds, self._constrained):
            for gone in kept.keys() - self.requests.keys():
                del kept[gone]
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
