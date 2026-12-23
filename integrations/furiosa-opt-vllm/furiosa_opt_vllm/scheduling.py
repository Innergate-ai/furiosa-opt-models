"""Prompt splits on the Qwen4 engine's chunk boundaries (innergate, 2026-12-23).

The engine runs a prompt in chunks of 128 tokens and every other token alone, a device step each.
vLLM cuts a prompt wherever a step's token budget ends, so a cut inside a chunk would leave the
prompt's following tokens to single steps. These schedulers end every unfinished piece of a prompt
on a chunk boundary.
"""

from __future__ import annotations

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


class ChunkedScheduler(Scheduler):
    def _reserve_prefill_lookahead(
        self, request: Request, num_computed_tokens: int, num_new_tokens: int
    ) -> int:
        new = super()._reserve_prefill_lookahead(request, num_computed_tokens, num_new_tokens)
        return aligned(request.num_tokens, num_computed_tokens, new)


class AsyncChunkedScheduler(AsyncScheduler):
    def _reserve_prefill_lookahead(
        self, request: Request, num_computed_tokens: int, num_new_tokens: int
    ) -> int:
        new = super()._reserve_prefill_lookahead(request, num_computed_tokens, num_new_tokens)
        return aligned(request.num_tokens, num_computed_tokens, new)
