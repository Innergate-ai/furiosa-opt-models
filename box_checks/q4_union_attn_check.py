#!/usr/bin/env python3
"""Check Qwen4 sparse union-window attention against 128-row attention and Torch."""

import gc

import torch
import furiosa_opt_engine as engine

ROWS = 128
ENTRIES = 513
BLOCK_BYTES = 2048


def bytes_of(values):
    return values.contiguous().numpy().tobytes()


def outputs(values):
    return torch.frombuffer(bytearray(values), dtype=torch.bfloat16).reshape(
        ROWS, 2, 8, 256
    )


def reference(q, keys, values, blocks, bias):
    keys = keys.view(-1, 4, 2, 256)[blocks].float()
    values = values.view(-1, 4, 2, 256)[blocks].float()
    scores = torch.einsum("hgd,ethd->hget", q, keys)
    scores = scores + bias.reshape(1, 1, ENTRIES, 4)
    weights = torch.softmax(scores.flatten(2), dim=2).unflatten(2, (ENTRIES, 4))
    attended = torch.einsum("hget,ethd->hgd", weights, values)
    return attended.to(torch.bfloat16).float()


def compare(name, got, want):
    got = outputs(got).float()
    finite = torch.isfinite(got)
    non_finite = int((~finite).sum())
    absolute = torch.where(finite, (got - want).abs(), torch.zeros_like(got))
    row_scale = want.abs().amax(dim=(1, 2, 3)).clamp_min(1e-6)
    row_relative = absolute / row_scale[:, None, None, None]
    maximum = row_relative.max().item()
    over = int(((row_relative > 2e-2) & finite).sum())
    print(
        f"{name}: max abs {absolute.max().item():.8g}, "
        f"max row rel {maximum:.8g}, over 2e-2 {over}/{want.numel()}, "
        f"non-finite {non_finite}",
        flush=True,
    )
    return non_finite + over


def run_case(device, windows, seed):
    union_size = windows * 512 - (17 if windows > 1 else 0)
    generator = torch.Generator().manual_seed(seed)
    tables = torch.empty((ROWS, ENTRIES), dtype=torch.int64)
    biases = torch.full((ROWS, ENTRIES, 4), -1e30, dtype=torch.float32)
    for row in range(ROWS):
        # A visible partial tail cannot also be a complete pick. Union plans
        # deduplicate offsets, whereas rows128 and Torch count both entries.
        partial = row % 4 != 3 and union_size > 512
        if partial:
            tail = int(torch.randint(union_size, (), generator=generator))
            picked = torch.randperm(union_size - 1, generator=generator)[:512]
            picked += picked >= tail
        else:
            picked = torch.randperm(union_size, generator=generator)[:512]
            tail = int(picked[int(torch.randint(512, (), generator=generator))])
        tables[row, :512], _ = picked.sort()
        tables[row, -1] = tail
        biases[row, :512] = 0.0
        own = row % 4
        if partial:
            biases[row, -1, : own + 1] = 0.0

    union = tables.flatten().unique().sort().values
    # Random picks need not cover every block: the union is what the rows actually use.
    union_size = union.numel()
    assert (union_size + 511) // 512 == windows, (union_size, windows)
    offsets = union * BLOCK_BYTES
    offsets = torch.nn.functional.pad(offsets, (0, windows * 512 - union_size))
    pages = int(union.max()) // 4 + 1
    keys = (
        torch.randn((pages, 16, 2, 256), generator=generator, dtype=torch.float32)
        * 0.1
    ).to(torch.float8_e4m3fn)
    values = (
        torch.randn((pages, 16, 2, 256), generator=generator, dtype=torch.float32)
        * 0.1
    ).to(torch.float8_e4m3fn)
    # The model's queries come from BF16 projections; the union kernel rounds them to BF16.
    q = (torch.randn((ROWS, 2, 8, 256), generator=generator, dtype=torch.float32) * 0.05).bfloat16().float()

    attention = engine.qwen4_moe.KvDecodeAttention(device, pages)
    attention.upload(0, bytes_of(keys.view(torch.uint8)), bytes_of(values.view(torch.uint8)))
    entries = (tables * BLOCK_BYTES).flatten().tolist()
    many = attention.run_many(0, bytes_of(q), entries, bytes_of(biases))
    union_output = attention.run_union(
        0, bytes_of(q), entries, bytes_of(biases), offsets.tolist(), union_size
    )
    want = torch.stack(
        [
            reference(q[row], keys, values, tables[row], biases[row])
            for row in range(ROWS)
        ]
    )
    bad = compare(f"W={windows} union vs rows128", union_output, outputs(many).float())
    bad += compare(f"W={windows} union vs torch", union_output, want)
    bad += compare(f"W={windows} rows128 vs torch", many, want)
    print(f"W={windows}: union {union_size}, bias/offset {windows * 526336} B", flush=True)
    del attention, keys, values, q, tables, biases, offsets, many, union_output, want
    gc.collect()
    return bad


def main():
    torch.set_grad_enabled(False)
    device = engine.Device(engine.Placement.visible([0], range(8)))
    bad = 0
    for index, windows in enumerate((1, 2, 5, 24)):
        bad += run_case(device, windows, 7300 + index)
    print(f"total: {bad} failures (non-finite or row-relative error > 2e-2)", flush=True)
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
