"""Which tokens a grammar lets come next, for one request, one token at a time.

The engine drives a Guide from a single helper thread: it calls `first` once the
request is ready, then `after` with every token the engine picks. A Guide also
tracks a reasoning phase: while `ended` has not fired, any token may come next and
tokens only extend the list of all tokens; once it fires, the grammar holds from
the next token on.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Protocol

# JSON on one line, with at most a space after a comma or a colon. (A `whitespace_pattern` sets no limit: llguidance
# lets it match again and again.)
ONE_LINE = {"whitespace_flexible": False, "item_separator": ", ?", "key_separator": ": ?"}


def one_line(grammar: str) -> str:
    """A Lark grammar whose `%json` schemas are written as [`ONE_LINE`], unless a schema has an `x-guidance` of its own. With
    free blanks a model that would rather not write JSON can write them until its last token."""
    parts, at = [], 0
    while (found := grammar.find("%json", at)) >= 0:
        start = found + len("%json")
        start += len(grammar[start:]) - len(grammar[start:].lstrip())
        try:
            schema, end = json.JSONDecoder().raw_decode(grammar, start)
        except ValueError:
            schema, end = None, start
        parts.append(grammar[at:start])
        if isinstance(schema, dict):
            own = schema.get("x-guidance", ONE_LINE)
            parts.append(json.dumps({**schema, "x-guidance": own}))
        else:
            parts.append(grammar[start:end])
        at = end
    return "".join([*parts, grammar[at:]])


class Grammar(Protocol):
    """One request's grammar: takes the tokens it is given and fills the next-token bitmask."""

    def accept_tokens(self, request_id: str, tokens: list[int]) -> bool:
        """Take the tokens if the grammar allows them, and report whether it did."""
        ...

    def is_terminated(self) -> bool:
        """True once the grammar is complete and no further tokens are needed."""
        ...

    def fill_bitmask(self, bitmask: Any, batch_index: int) -> None:
        """Write the tokens allowed next into this request's slot of the bitmask."""
        ...


class Guide:
    """What may come next in one request's answer, token by token.

    `compile` builds a fresh grammar in its start state; it may be slow, so `first`
    calls it, never `__init__`. `allocate` builds the zeroed bitmask this request
    reuses. `ended`, when given, decides per token whether the reasoning part ends
    within the new tokens, the last of all tokens; with `None` the grammar holds
    from the first token on. `prompt` holds the request's prompt tokens, the first of
    all tokens that `ended` sees. `output` holds the tokens already answered when the request starts
    anew, often empty. A mask is `None` while anything may come: while the
    reasoning has not ended, and once the grammar is terminated.
    """

    def __init__(
        self,
        compile: Callable[[], Grammar],
        allocate: Callable[[], Any],
        ended: Callable[[list[int], list[int]], bool] | None,
        prompt: list[int],
        output: list[int],
    ) -> None:
        self._compile = compile
        self._allocate = allocate
        self._ended = ended
        self._output = list(output)
        self._grammar: Grammar | None = None
        self._bitmask: Any = None
        self._all_tokens = list(prompt)
        self._answered = 0
        self._reasoning_done = ended is None

    def first(self) -> bytes | None:
        """Compile, allocate the mask and replay `output`; return the mask for the next token."""
        self._grammar = self._compile()
        self._bitmask = self._allocate()
        for token in self._output:
            self._feed(token)
        return self._mask()

    def after(self, token: int) -> bytes | None:
        """Take the token the engine chose and return the mask for the one after it."""
        if self._grammar is None:
            raise RuntimeError("Guide.first() must run before Guide.after()")
        self._feed(token)
        return self._mask()

    def _feed(self, token: int) -> None:
        """Advance the state with one chosen token; no mask is produced here."""
        grammar = self._grammar
        if grammar.is_terminated():
            return
        if not self._reasoning_done:
            self._all_tokens.append(token)
            self._answered += 1
            if self._ended(self._all_tokens, [token]):
                self._reasoning_done = True
            return
        if not grammar.accept_tokens("", [token]):
            raise ValueError(
                f"token {token} is not allowed by the grammar after {self._answered} tokens"
            )
        self._answered += 1

    def _mask(self) -> bytes | None:
        """None while anything may come, else this request's filled mask for the next token."""
        grammar = self._grammar
        if not self._reasoning_done or grammar.is_terminated():
            return None
        grammar.fill_bitmask(self._bitmask, 0)
        return self._bitmask.numpy()[0].tobytes()
