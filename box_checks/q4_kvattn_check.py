#!/usr/bin/env python3
"""Check Qwen4 FP8 paged attention on one NPU against FP32 torch."""

import gc

import torch
import furiosa_opt_engine as engine

ENTRIES = 513
BLOCK = 4
PAGE_TOKENS = 16
KV = 2
GROUPS = 8
HEAD = 256
PAGE_BYTES = PAGE_TOKENS * KV * HEAD
BLOCK_BYTES = BLOCK * KV * HEAD
HIDDEN = -1e30
POSITIONS = [0, 1, 2, 3, 4, 5, 127, 2047, 2050]


def pool(pages, seed):
    generator = torch.Generator().manual_seed(seed)
    codes = torch.randint(
        0,
        256,
        (pages * PAGE_BYTES,),
        dtype=torch.uint8,
        generator=generator,
    )
    nan = (codes & 0x7F) == 0x7F
    codes[nan] = 0
    return codes


def dense_row(position, pages):
    complete = (position + 1) // BLOCK
    tail = position // BLOCK
    assert complete <= ENTRIES - 1

    def offset(block):
        return int(pages[block // 4]) * PAGE_BYTES + (block % 4) * BLOCK_BYTES

    table = torch.full((ENTRIES,), offset(0), dtype=torch.int32)
    for block in range(complete):
        table[block] = offset(block)
    table[-1] = offset(tail)
    bias = torch.full((ENTRIES, BLOCK), HIDDEN, dtype=torch.float32)
    bias[:complete] = 0
    if (position + 1) % BLOCK:
        bias[-1, : position % BLOCK + 1] = 0
    return table, bias


def sparse_row(pages, generator):
    blocks = torch.randperm(pages * 4, generator=generator)[:ENTRIES]
    table = ((blocks // 4) * PAGE_BYTES + (blocks % 4) * BLOCK_BYTES).to(torch.int32)
    own = int(torch.randint(0, BLOCK, (), generator=generator))
    bias = torch.zeros((ENTRIES, BLOCK), dtype=torch.float32)
    if own == BLOCK - 1:
        bias[-1] = HIDDEN
    else:
        bias[-1, own + 1 :] = HIDDEN
    return table, bias


def rows(count, pages, dense_pages, seed, kind="dense"):
    generator = torch.Generator().manual_seed(seed)
    tables, biases = [], []
    for row in range(count):
        dense = kind == "dense" or (kind == "mixed" and row % 2 == 0)
        if dense:
            position = POSITIONS[row % len(POSITIONS)]
            table, bias = dense_row(position, dense_pages)
        else:
            table, bias = sparse_row(pages, generator)
        tables.append(table)
        biases.append(bias)
    return torch.stack(tables), torch.stack(biases)


def queries(rows, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(
        (rows, KV, GROUPS, HEAD),
        dtype=torch.float32,
        generator=generator,
    ) / 16


def reference(q, keys, values, table, bias):
    out = torch.empty((q.shape[0], GROUPS, KV, HEAD), dtype=torch.float32)
    run = torch.arange(BLOCK_BYTES, dtype=torch.int64)
    for row in range(q.shape[0]):
        offsets = table[row].to(torch.int64)[:, None] + run[None, :]
        k = keys[offsets].view(torch.float8_e4m3fn).float()
        v = values[offsets].view(torch.float8_e4m3fn).float()
        k = k.reshape(ENTRIES * BLOCK, KV, HEAD).permute(1, 0, 2)
        v = v.reshape(ENTRIES * BLOCK, KV, HEAD).permute(1, 0, 2)
        scores = q[row] @ k.transpose(1, 2) + bias[row].reshape(1, 1, -1)
        weights = torch.softmax(scores, dim=-1)
        out[row] = (weights @ v).permute(1, 0, 2)
    return out


def bytes_of(tensor):
    return tensor.contiguous().numpy().tobytes()


def result(name, attention, q, keys, values, table, bias):
    expected = reference(q, keys, values, table, bias)
    actual_bytes = attention.attend(bytes_of(q), bytes_of(table), bytes_of(bias))
    actual = torch.frombuffer(bytearray(actual_bytes), dtype=torch.float32).reshape(expected.shape)
    absolute = (actual - expected).abs()
    relative = absolute / expected.abs().clamp_min(1e-12)
    over = int((relative > 1e-3).sum())
    print(
        f"{name}: max_abs={absolute.max().item():.7g} "
        f"max_rel={relative.max().item():.7g} "
        f"over_1e-3={over}/{expected.numel()}",
        flush=True,
    )
    assert torch.isfinite(actual).all(), f"{name}: non-finite device output"


def main():
    torch.set_grad_enabled(False)
    device = engine.Device(engine.Placement.visible([0], range(8)))

    pages = 2048
    keys, values = pool(pages, 1001), pool(pages, 1002)
    attention = engine.qwen4_moe.KvAttention(device, pages)
    attention.upload(bytes_of(keys), bytes_of(values))
    shuffled = torch.randperm(pages, generator=torch.Generator().manual_seed(1003))
    q = queries(1, 1004)
    table, bias = rows(1, pages, shuffled, 1005)
    result("dense R=1", attention, q, keys, values, table, bias)
    q = queries(16, 1006)
    table, bias = rows(16, pages, shuffled, 1007)
    result("dense R=16", attention, q, keys, values, table, bias)
    del attention, keys, values, q, table, bias
    gc.collect()

    pages = 65536
    keys, values = pool(pages, 2001), pool(pages, 2002)
    attention = engine.qwen4_moe.KvAttention(device, pages)
    attention.upload(bytes_of(keys), bytes_of(values))
    q = queries(1, 2004)
    table, bias = rows(1, pages, shuffled, 2005, kind="sparse")
    result("sparse R=1", attention, q, keys, values, table, bias)
    q = queries(16, 2006)
    table, bias = rows(16, pages, shuffled, 2007, kind="sparse")
    result("sparse R=16", attention, q, keys, values, table, bias)

    q = queries(128, 3001)
    table, bias = rows(128, pages, shuffled, 3002, kind="mixed")
    result("mixed R=128", attention, q, keys, values, table, bias)


if __name__ == "__main__":
    main()
