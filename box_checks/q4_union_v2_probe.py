#!/usr/bin/env python3
"""Probe Qwen4 union-window attention v2 with W=1 targeted checks."""

import argparse
import gc
import os

import torch

parser = argparse.ArgumentParser()
parser.add_argument("--v1", action="store_true", help="Use v1 attention (do not set QWEN4_ATTN_WINDOW_V2).")
args = parser.parse_args()

if not args.v1:
    os.environ["QWEN4_ATTN_WINDOW_V2"] = "1"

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
    """Per-row reference attention used by q4_union_attn_check.py."""
    keys = keys.view(-1, 4, 2, 256)[blocks].float()
    values = values.view(-1, 4, 2, 256)[blocks].float()
    scores = torch.einsum("hgd,ethd->hget", q, keys)
    scores = scores + bias.reshape(1, 1, ENTRIES, 4)
    weights = torch.softmax(scores.flatten(2), dim=2).unflatten(2, (ENTRIES, 4))
    attended = torch.einsum("hget,ethd->hgd", weights, values)
    return attended.to(torch.bfloat16).float()


def report(name, got, want):
    """Print max abs/relative errors and a few values for the first two rows."""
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
    print(f"  row0 head0 got: {got[0, 0, 0, :8].tolist()}", flush=True)
    print(f"  row0 head0 exp: {want[0, 0, 0, :8].tolist()}", flush=True)
    print(f"  row1 head0 got: {got[1, 0, 0, :8].tolist()}", flush=True)
    print(f"  row1 head0 exp: {want[1, 0, 0, :8].tolist()}", flush=True)
    return non_finite + over


def make_full_visibility_tables():
    """Tables/biases where every row picks all 512 blocks and the tail is masked."""
    tables = torch.zeros((ROWS, ENTRIES), dtype=torch.int64)
    tables[:, :512] = torch.arange(512)
    biases = torch.full((ROWS, ENTRIES, 4), -1e30, dtype=torch.float32)
    biases[:, :512, :] = 0.0
    return tables, biases


def upload_and_prepare(device, keys, values, q, tables, biases):
    """Upload KV pool and return attention object plus union run arguments."""
    union = torch.arange(512)
    union_size = 512
    offsets = union * BLOCK_BYTES
    pages = 128

    attention = engine.qwen4_moe.KvDecodeAttention(device, pages)
    attention.upload(0, bytes_of(keys.view(torch.uint8)), bytes_of(values.view(torch.uint8)))
    entries = (tables * BLOCK_BYTES).flatten().tolist()
    return attention, entries, biases, offsets.tolist(), union_size


def probe_const_v(device):
    """Constant values: output should be exactly the constant."""
    print("\nprobe const-V", flush=True)
    tables, biases = make_full_visibility_tables()
    pages = 128
    generator = torch.Generator().manual_seed(1001)

    keys = (
        torch.randn((pages, 16, 2, 256), generator=generator, dtype=torch.float32) * 0.1
    ).to(torch.float8_e4m3fn)
    values = torch.full((pages, 16, 2, 256), 0.5, dtype=torch.float32).to(torch.float8_e4m3fn)
    q = (
        torch.randn((ROWS, 2, 8, 256), generator=generator, dtype=torch.float32) * 0.05
    ).bfloat16().float()

    attention, entries, biases_b, offsets, union_size = upload_and_prepare(
        device, keys, values, q, tables, biases
    )
    got = attention.run_union(0, bytes_of(q), entries, bytes_of(biases_b), offsets, union_size)
    want = torch.full((ROWS, 2, 8, 256), 0.5, dtype=torch.float32)

    bad = report("const-V union vs expected", got, want)
    del attention, keys, values, q, tables, biases, got, want
    gc.collect()
    return bad


def probe_zero_k(device):
    """Zero keys: output should be the mean value per kv head."""
    print("\nprobe zero-K", flush=True)
    tables, biases = make_full_visibility_tables()
    pages = 128
    generator = torch.Generator().manual_seed(1002)

    keys = torch.zeros((pages, 16, 2, 256), dtype=torch.float32).to(torch.float8_e4m3fn)
    values = (
        torch.randn((pages, 16, 2, 256), generator=generator, dtype=torch.float32) * 0.1
    ).to(torch.float8_e4m3fn)
    q = (
        torch.randn((ROWS, 2, 8, 256), generator=generator, dtype=torch.float32) * 0.05
    ).bfloat16().float()

    attention, entries, biases_b, offsets, union_size = upload_and_prepare(
        device, keys, values, q, tables, biases
    )
    got = attention.run_union(0, bytes_of(q), entries, bytes_of(biases_b), offsets, union_size)

    # Uniform attention => mean over all 2048 positions, per kv head.
    mean_per_kv = values.view(-1, 2, 256).float().mean(dim=0)
    want = mean_per_kv.unsqueeze(0).unsqueeze(2).expand(ROWS, 2, 8, 256).contiguous()

    bad = report("zero-K union vs expected", got, want)
    del attention, keys, values, q, tables, biases, got, want
    gc.collect()
    return bad


def probe_one_hot(device):
    """One visible position per row: output should be that position's value."""
    print("\nprobe one-hot", flush=True)
    tables = torch.zeros((ROWS, ENTRIES), dtype=torch.int64)
    tables[:, :512] = torch.arange(512)
    biases = torch.full((ROWS, ENTRIES, 4), -1e30, dtype=torch.float32)

    visible_blocks = torch.empty(ROWS, dtype=torch.int64)
    for row in range(ROWS):
        b = (row * 3) % 512
        visible_blocks[row] = b
        # tables[row, :512] is arange(512), so entry b corresponds to block b.
        biases[row, b, 0] = 0.0

    pages = 128
    generator = torch.Generator().manual_seed(1003)
    keys = (
        torch.randn((pages, 16, 2, 256), generator=generator, dtype=torch.float32) * 0.1
    ).to(torch.float8_e4m3fn)
    values = (
        torch.randn((pages, 16, 2, 256), generator=generator, dtype=torch.float32) * 0.1
    ).to(torch.float8_e4m3fn)
    q = (
        torch.randn((ROWS, 2, 8, 256), generator=generator, dtype=torch.float32) * 0.05
    ).bfloat16().float()

    attention, entries, biases_b, offsets, union_size = upload_and_prepare(
        device, keys, values, q, tables, biases
    )
    union_got = attention.run_union(
        0, bytes_of(q), entries, bytes_of(biases_b), offsets, union_size
    )
    many_got = attention.run_many(0, bytes_of(q), entries, bytes_of(biases_b))

    # Expected value for row r is values[block=b, position=0, :, :].
    values_blocks = values.view(-1, 4, 2, 256)
    want = torch.empty((ROWS, 2, 8, 256), dtype=torch.float32)
    for row in range(ROWS):
        b = visible_blocks[row].item()
        want[row] = values_blocks[b, 0, :, :].float().unsqueeze(1).expand(2, 8, 256)

    bad = report("one-hot union vs expected", union_got, want)
    bad += report("one-hot run_many vs expected", many_got, want)
    del attention, keys, values, q, tables, biases, union_got, many_got, want
    gc.collect()
    return bad


def main():
    torch.set_grad_enabled(False)
    device = engine.Device(engine.Placement.visible([0], range(8)))
    bad = 0
    bad += probe_const_v(device)
    bad += probe_zero_k(device)
    bad += probe_one_hot(device)
    print(f"\ntotal: {bad} failures (non-finite or row-relative error > 2e-2)", flush=True)
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
