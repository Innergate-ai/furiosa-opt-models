"""Prompt pieces a scheduler cuts end on the engine's chunk boundaries, so the tokens after a cut
stay in full chunks instead of falling to single steps."""

import pytest

from innergate_opt_vllm.scheduling import CHUNK, aligned, held_back


@pytest.mark.parametrize(
    ("total", "computed", "new", "expected"),
    [
        (200, 0, 200, 200),
        (200, 0, 47, 0),
        (1000, 0, 900, 896),
        (1000, 896, 104, 104),
        (4096, 0, 2030, 1920),
        (301, 300, 1, 1),
        (1000, 47, 500, 465),
    ],
    ids=["fits-in-full", "cut-early", "cut", "finishes", "cut-mid-prompt", "decode", "off-boundary"],
)
def test_aligned(total: int, computed: int, new: int, expected: int) -> None:
    assert aligned(total, computed, new) == expected


def test_repeated_aligned_finishes_a_long_prompt() -> None:
    """Applying `aligned` with a fixed budget until the prompt is done leaves every piece but the
    last ending on a multiple of CHUNK."""
    total, budget = 131073, 2033
    computed = 0
    ends: list[int] = []
    while computed < total:
        piece = aligned(total, computed, min(budget, total - computed))
        assert piece > 0, (computed, budget)
        computed += piece
        ends.append(computed)
    assert computed == total
    assert all(end % CHUNK == 0 for end in ends[:-1])


@pytest.mark.parametrize(
    ("total", "computed", "new", "expected"),
    [(200, 0, 200, 199), (200, 199, 1, 1), (1, 0, 1, 1), (1000, 0, 900, 896), (1000, 896, 104, 103), (301, 300, 1, 1)],
    ids=["whole", "last", "one-token", "cut", "finishes", "decode"],
)
def test_held_back(total: int, computed: int, new: int, expected: int) -> None:
    assert held_back(total, computed, new) == expected
