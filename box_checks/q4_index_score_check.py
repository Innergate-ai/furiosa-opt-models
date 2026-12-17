#!/usr/bin/env python3
"""Check Qwen4 QSA index-score tiles on one NPU against FP32 torch."""

import math

import torch
import furiosa_opt_engine as engine

PAGES = 65_536
PAGE_BLOCKS = 4
HEADS = 4
DIM = 128
PAGE_BYTES = PAGE_BLOCKS * DIM * 2
TILE_PAGES = 256
TILE_BLOCKS = TILE_PAGES * PAGE_BLOCKS
TILES = 8
CHECK_ROWS = (0, 1, 17, 127)


def bytes_of(tensor):
    return tensor.contiguous().view(torch.uint8).numpy().tobytes()


def reference(q, pool, tile_pages):
    """q [R, 4, 128], pool [P, 4, 128], tile_pages [8, 256] -> [8, R, 1024]."""
    keys = pool[tile_pages].reshape(TILES, TILE_BLOCKS, DIM).float()
    dots = torch.einsum("rhd,tbd->trhb", q, keys)
    return dots.relu().sum(dim=2) / math.sqrt(DIM)


def errors(name, actual, expected):
    absolute = (actual - expected).abs()
    relative = absolute / expected.abs().clamp_min(1e-12)
    print(
        f"{name}: max_abs={absolute.max().item():.7g} "
        f"max_rel={relative.max().item():.7g}",
        flush=True,
    )
    assert torch.isfinite(actual).all(), f"{name}: non-finite device output"


def overlaps(name, actual, expected, rows, labels=None):
    for index, row in enumerate(rows):
        device_set = set(torch.topk(actual[row], 512).indices.tolist())
        reference_set = set(torch.topk(expected[row], 512).indices.tolist())
        label = row if labels is None else labels[index]
        print(
            f"{name} row={label}: top512_overlap={len(device_set & reference_set)}/512",
            flush=True,
        )


def main():
    torch.set_grad_enabled(False)
    generator = torch.Generator().manual_seed(4104)
    pool = torch.randn((PAGES, PAGE_BLOCKS, DIM), generator=generator).to(torch.bfloat16)
    q = torch.randn((128, HEADS, DIM), generator=generator).to(torch.bfloat16).float()
    shuffled = torch.randperm(PAGES, generator=generator)
    tile_pages = shuffled[: TILES * TILE_PAGES].reshape(TILES, TILE_PAGES)
    expected = reference(q, pool, tile_pages)

    device = engine.Device(engine.Placement.visible([0], range(8)))
    scores = engine.qwen4_moe.IndexScores(device, PAGES)
    scores.upload(bytes_of(pool))
    actual128 = torch.stack(
        [
            torch.frombuffer(bytearray(scores.run(bytes_of(q), [p * 1024 for p in pages.tolist()])), dtype=torch.float32)
            for pages in tile_pages
        ]
    ).reshape(TILES, 128, TILE_BLOCKS)
    errors("R=128", actual128, expected)
    overlaps(
        "R=128",
        actual128.permute(1, 0, 2).reshape(128, TILES * TILE_BLOCKS),
        expected.permute(1, 0, 2).reshape(128, TILES * TILE_BLOCKS),
        CHECK_ROWS,
    )

    actual1 = []
    for row in CHECK_ROWS:
        one = q[row : row + 1].contiguous()
        actual1.append(
            torch.stack(
                [
                    torch.frombuffer(
                        bytearray(scores.run(bytes_of(one), [p * 1024 for p in pages.tolist()])), dtype=torch.float32
                    )
                    for pages in tile_pages
                ]
            ).reshape(TILES, TILE_BLOCKS)
        )
    actual1 = torch.stack(actual1)
    expected1 = expected[:, CHECK_ROWS, :].permute(1, 0, 2)
    errors("R=1", actual1, expected1)
    overlaps(
        "R=1",
        actual1.reshape(len(CHECK_ROWS), TILES * TILE_BLOCKS),
        expected1.reshape(len(CHECK_ROWS), TILES * TILE_BLOCKS),
        range(len(CHECK_ROWS)),
        CHECK_ROWS,
    )


if __name__ == "__main__":
    main()
