"""Tests for guide: a fake grammar for the mechanics, the real llguidance for a JSON schema.

guide.py is loaded by path because the package's platform.py hides Python's own when
the package folder sits on PYTHONPATH, so the test runs without it. Needs no vLLM: run it
with `--noconftest`.
"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_GUIDE_PATH = Path(__file__).resolve().parents[1] / "innergate_opt_vllm" / "guide.py"
_SPEC = importlib.util.spec_from_file_location("guide", _GUIDE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
guide = importlib.util.module_from_spec(_SPEC)
sys.modules["guide"] = guide
_SPEC.loader.exec_module(guide)

Guide = guide.Guide


class NumpyBitmask:
    """The zeroed bitmask one request reuses: an int32 (1, words) array behind .numpy()."""

    def __init__(self, array: np.ndarray) -> None:
        self._array = array

    def numpy(self) -> np.ndarray:
        return self._array


class FakeGrammar:
    """A grammar that allows one fixed set of tokens per step, then terminates."""

    def __init__(self, steps: list[set[int]], words: int = 2) -> None:
        self._steps = steps
        self._step = 0
        self.accepted: list[int] = []

    def accept_tokens(self, request_id: str, tokens: list[int]) -> bool:
        if len(tokens) != 1 or tokens[0] not in self._steps[self._step]:
            return False
        self.accepted.append(tokens[0])
        self._step += 1
        return True

    def is_terminated(self) -> bool:
        return self._step >= len(self._steps)

    def fill_bitmask(self, bitmask: NumpyBitmask, batch_index: int) -> None:
        array = bitmask.numpy()
        array[batch_index, :] = 0
        for token in self._steps[self._step]:
            array[batch_index, token // 32] |= 1 << (token % 32)


def mask_of(tokens: set[int], words: int = 2) -> bytes:
    """The bytes the fake bitmask holds for these allowed tokens."""
    array = np.zeros((1, words), dtype=np.int32)
    for token in tokens:
        array[0, token // 32] |= 1 << (token % 32)
    return array[0].tobytes()


def counters() -> tuple[dict[str, int], Any, Any]:
    """Counters for compile and allocate calls, plus closures returning them."""
    counts = {"compile": 0, "allocate": 0}

    def compile_grammar() -> FakeGrammar:
        counts["compile"] += 1
        return FakeGrammar([{10, 11}, {20}, {30}])

    def allocate_mask() -> NumpyBitmask:
        counts["allocate"] += 1
        return NumpyBitmask(np.zeros((1, 2), dtype=np.int32))

    return counts, compile_grammar, allocate_mask


def test_masks_termination_and_tokens_after_the_end() -> None:
    counts, compile_grammar, allocate_mask = counters()
    guide_instance = Guide(compile_grammar, allocate_mask, None, [], [])
    assert counts == {"compile": 0, "allocate": 0}  # both wait for first()

    assert guide_instance.first() == mask_of({10, 11})
    assert counts == {"compile": 1, "allocate": 1}
    assert guide_instance.after(10) == mask_of({20})
    assert guide_instance.after(20) == mask_of({30})
    assert guide_instance.after(30) is None  # the grammar terminated: anything may come
    assert guide_instance.after(99) is None  # tokens after the end are ignored
    assert counts == {"compile": 1, "allocate": 1}  # one compile, one mask, reused


def test_a_rejected_token_raises() -> None:
    _, compile_grammar, allocate_mask = counters()
    guide_instance = Guide(compile_grammar, allocate_mask, None, [], [])
    guide_instance.first()
    guide_instance.after(10)
    with pytest.raises(ValueError) as error:
        guide_instance.after(11)
    assert "token 11" in str(error.value)
    assert "after 1 tokens" in str(error.value)  # one token had been answered


def test_reasoning_that_ends_at_a_given_token() -> None:
    ended_calls: list[tuple[list[int], list[int]]] = []
    grammar = FakeGrammar([{10}, {20}])

    def ended(all_tokens: list[int], new_tokens: list[int]) -> bool:
        ended_calls.append((list(all_tokens), list(new_tokens)))
        return new_tokens[-1] == 7

    guide_instance = Guide(
        lambda: grammar,
        lambda: NumpyBitmask(np.zeros((1, 2), dtype=np.int32)),
        ended,
        [1, 2],
        [],
    )
    assert guide_instance.first() is None  # reasoning has not ended: anything may come
    assert guide_instance.after(3) is None
    assert ended_calls == [([1, 2, 3], [3])]
    assert guide_instance.after(7) == mask_of({10})  # the ending token feeds no grammar
    assert grammar.accepted == []
    assert ended_calls == [([1, 2, 3], [3]), ([1, 2, 3, 7], [7])]
    assert guide_instance.after(10) == mask_of({20})
    assert grammar.accepted == [10]
    assert guide_instance.after(20) is None  # terminated
    assert guide_instance.after(5) is None  # ignored after the end
    assert len(ended_calls) == 2  # ended is never called again once it fired


def test_output_replayed_equals_feeding_the_same_tokens() -> None:
    _, compile_grammar, allocate_mask = counters()
    replayed = Guide(compile_grammar, allocate_mask, None, [], [10, 20])
    fed = Guide(compile_grammar, allocate_mask, None, [], [])
    fed.first()
    fed.after(10)
    assert replayed.first() == mask_of({30})
    assert fed.after(20) == mask_of({30})


def test_after_before_first_raises() -> None:
    _, compile_grammar, allocate_mask = counters()
    guide_instance = Guide(compile_grammar, allocate_mask, None, [], [])
    with pytest.raises(RuntimeError):
        guide_instance.after(10)


def test_llguidance_json_schema_generation_and_replay() -> None:
    llguidance = pytest.importorskip("llguidance")
    llguidance_numpy = pytest.importorskip("llguidance.numpy")

    class ByteTokenizer:
        """A byte-level tokenizer: token i is the one byte i, so answers decode bytewise."""

        eos_token_id = 0
        bos_token_id = None
        tokens = [bytes([i]) for i in range(256)]
        special_token_ids: list[int] = []

        def __call__(self, text: str | bytes) -> list[int]:
            data = text.encode("utf-8") if isinstance(text, str) else bytes(text)
            return list(data)

    class LLGrammar:
        """The llguidance matcher behind guide's Grammar protocol."""

        def __init__(self, tokenizer: llguidance.LLTokenizer, grammar: str) -> None:
            self._matcher = llguidance.LLMatcher(tokenizer, grammar)

        def accept_tokens(self, request_id: str, tokens: list[int]) -> bool:
            return self._matcher.consume_tokens(tokens)

        def is_terminated(self) -> bool:
            return self._matcher.is_stopped()

        def fill_bitmask(self, bitmask: NumpyBitmask, batch_index: int) -> None:
            llguidance_numpy.fill_next_token_bitmask(self._matcher, bitmask.numpy(), batch_index)

    tokenizer = llguidance.LLTokenizer(llguidance.TokenizerWrapper(ByteTokenizer()), slices=[])
    vocab_size = tokenizer.vocab_size
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}},
        "required": ["a"],
        "additionalProperties": False,
    }
    grammar = llguidance.LLMatcher.grammar_from_json_schema(schema)

    def compile_grammar() -> LLGrammar:
        return LLGrammar(tokenizer, grammar)

    def allocate_mask() -> NumpyBitmask:
        return NumpyBitmask(llguidance_numpy.allocate_token_bitmask(1, vocab_size))

    def allowed_tokens(mask: bytes) -> list[int]:
        words = np.frombuffer(mask, dtype=np.int32)
        return [
            word_index * 32 + bit
            for word_index, word in enumerate(words)
            for bit in range(32)
            if word >> bit & 1 and word_index * 32 + bit < vocab_size
        ]

    random_generator = random.Random(7)
    for _ in range(20):
        guide_instance = Guide(compile_grammar, allocate_mask, None, [], [])
        mask = guide_instance.first()
        masks = [mask]  # masks[k] is the mask after tokens[:k] were fed
        tokens: list[int] = []
        while mask is not None and len(tokens) < 200:
            token = random_generator.choice(allowed_tokens(mask))
            tokens.append(token)
            mask = guide_instance.after(token)
            masks.append(mask)
        assert mask is None and len(tokens) < 200  # the grammar terminated on its own
        answer = json.loads(tokenizer.decode_bytes(tokens))
        assert isinstance(answer["a"], int)
        for cut in {0, len(tokens) // 2, len(tokens) - 1, len(tokens)}:
            replayed = Guide(compile_grammar, allocate_mask, None, [], tokens[:cut])
            assert replayed.first() == masks[cut]  # the same state, reached through output


def test_one_line_ends_blanks() -> None:
    llguidance = pytest.importorskip("llguidance")

    class ByteTokenizer:
        eos_token_id = 0
        bos_token_id = None
        tokens = [bytes([i]) for i in range(256)]
        special_token_ids: list[int] = []

        def __call__(self, text: str | bytes) -> list[int]:
            return list(text.encode("utf-8") if isinstance(text, str) else bytes(text))

    tokenizer = llguidance.LLTokenizer(llguidance.TokenizerWrapper(ByteTokenizer()), slices=[])
    inner: dict[str, Any] = {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}
    for _ in range(6):
        inner = {"type": "object", "properties": {"a": {"type": "array", "items": inner}}, "required": ["a"]}
    lark = "start: WS? %json " + json.dumps(inner) + " WS? | \"no\" %json {}\nWS: /[ \\t\\r\\n]{1,8}/"

    def taken(grammar: str, text: str) -> int:
        matcher = llguidance.LLMatcher(tokenizer, grammar)
        assert not matcher.get_error()
        return matcher.validate_tokens(list(text.encode()))

    value: Any = {"x": "%json { \n\n\n }"}
    for _ in range(6):
        value = {"a": [value, value]}
    for text in (json.dumps(value), json.dumps(value, separators=(",", ":"))):
        assert taken(guide.one_line(lark), text) == len(text.encode())
    for start in ("{", '{"a":', '{"a": []', '{"a": ['):
        endless = start + " \t  \n" * 100
        assert taken(lark, endless) == len(endless)  # the trap
        assert taken(guide.one_line(lark), endless) <= len(start) + 1
    assert guide.one_line("start: /a+/") == "start: /a+/"
    assert guide.one_line("start: %json true") == "start: %json true"
