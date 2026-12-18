"""Check one 128-row Qwen4 sparse-attention launch against per-row and Torch."""

import gc

import torch
import furiosa_opt_engine as engine


ROWS = 128
ENTRIES = 513
BLOCK_BYTES = 2048


def queries(seed):
    generator = torch.Generator().manual_seed(seed)
    return (
        torch.randn((ROWS, 2, 8, 256), generator=generator, dtype=torch.float32)
        * 0.05
    )


def pool_bytes(pool):
    return pool.view(torch.uint8).numpy().tobytes()


def float_bytes(values):
    return values.contiguous().numpy().tobytes()


def random_blocks(pool, blocks, seed):
    generator = torch.Generator().manual_seed(seed)
    for chunk in blocks.unique().split(4096):
        values = torch.randn(
            (chunk.numel(), 4, 2, 256), generator=generator, dtype=torch.float32
        )
        pool.view(-1, 4, 2, 256)[chunk] = values.to(torch.float8_e4m3fn)


def reference(q, keys, values, blocks, bias):
    keys = keys.view(-1, 4, 2, 256)[blocks].float()
    values = values.view(-1, 4, 2, 256)[blocks].float()
    scores = torch.einsum("hgd,ethd->hget", q, keys)
    scores = scores + bias.reshape(1, 1, ENTRIES, 4)
    weights = torch.softmax(scores.flatten(2), dim=2).unflatten(2, (ENTRIES, 4))
    attended = torch.einsum("hget,ethd->hgd", weights, values)
    return attended.to(torch.bfloat16).float()


def outputs(bytes_values):
    return torch.frombuffer(bytearray(bytes_values), dtype=torch.bfloat16).reshape(
        ROWS, 2, 8, 256
    )


def compare(name, got, want):
    got = outputs(got).float()
    finite = torch.isfinite(got)
    non_finite = int((~finite).sum())
    absolute = torch.where(finite, (got - want).abs(), torch.zeros_like(got))
    row_scale = want.abs().amax(dim=(1, 2, 3)).clamp_min(1e-6)
    row_relative = absolute / row_scale[:, None, None, None]
    over = int(((row_relative > 1e-3) & finite).sum())
    print(
        f"{name}: max abs {absolute.max().item():.8g}, "
        f"max row rel {row_relative.max().item():.8g}, "
        f"over 1e-3 row rel {over}/{want.numel()}, non-finite {non_finite}"
    )
    return over + non_finite


def run_case(name, attention, q, tables, biases, keys, values):
    want = torch.stack(
        [
            reference(q[row], keys, values, tables[row], biases[row])
            for row in range(ROWS)
        ]
    )
    single = []
    for row in range(ROWS):
        single.append(
            attention.run(
                0,
                float_bytes(q[row]),
                (tables[row] * BLOCK_BYTES).tolist(),
                float_bytes(biases[row]),
            )
        )
    single = b"".join(single)
    many = attention.run_many(
        0,
        float_bytes(q),
        (tables.flatten() * BLOCK_BYTES).tolist(),
        float_bytes(biases),
    )

    bad = compare(f"{name} many vs torch", many, want)
    bad += compare(f"{name} per-row vs torch", single, want)
    bit_differences = int(
        (outputs(many).view(torch.int16) != outputs(single).view(torch.int16)).sum()
    )
    print(f"{name} many vs per-row: {bit_differences} bit differences")
    return bad + bit_differences


def dense_rows(device):
    pages = 256
    positions = torch.tensor(
        [0, 1, 2, 3, 4, 7, 127, 2046, 2047, 2050, 2051]
        + [32 + row * 15 for row in range(ROWS - 11)],
        dtype=torch.int64,
    )
    generator = torch.Generator().manual_seed(100)
    tables = torch.empty((ROWS, ENTRIES), dtype=torch.int64)
    biases = torch.full((ROWS, ENTRIES, 4), -1e30, dtype=torch.float32)
    used = []
    for row, position in enumerate(positions):
        position = int(position)
        permutation = torch.randperm(pages, generator=generator)
        logical = torch.arange(ENTRIES)
        physical = permutation[logical // 4] * 4 + logical % 4
        listed = position // 4
        tables[row] = physical[:1].repeat(ENTRIES)
        tables[row, :listed] = physical[:listed]
        tables[row, -1] = physical[position // 4]
        biases[row, :listed] = 0.0
        biases[row, -1, : position % 4 + 1] = 0.0
        used.append(tables[row, :listed])
        used.append(tables[row, -1:])

    keys = torch.zeros((pages, 16, 2, 256), dtype=torch.float8_e4m3fn)
    values = torch.zeros_like(keys)
    used = torch.cat(used)
    random_blocks(keys, used, 101)
    random_blocks(values, used, 102)
    attention = engine.qwen4_moe.KvDecodeAttention(device, pages)
    attention.upload(0, pool_bytes(keys), pool_bytes(values))
    return run_case(
        "dense", attention, queries(1000), tables, biases, keys, values
    )


def sparse_rows(device):
    pages = 65_536
    block_count = pages * 4
    positions = torch.linspace(4096, 1_000_000, ROWS, dtype=torch.int64)
    generator = torch.Generator().manual_seed(200)
    tables = torch.empty((ROWS, ENTRIES), dtype=torch.int64)
    biases = torch.full((ROWS, ENTRIES, 4), -1e30, dtype=torch.float32)
    for row, position in enumerate(positions):
        position = int(position)
        tail = (position // 4) % block_count
        picked = torch.randperm(block_count - 1, generator=generator)[:512]
        picked += picked >= tail
        tables[row, :512] = picked
        tables[row, -1] = tail
        biases[row, :512] = 0.0
        biases[row, -1, : position % 4 + 1] = 0.0

    keys = torch.zeros((pages, 16, 2, 256), dtype=torch.float8_e4m3fn)
    values = torch.zeros_like(keys)
    random_blocks(keys, tables.flatten(), 201)
    random_blocks(values, tables.flatten(), 202)
    attention = engine.qwen4_moe.KvDecodeAttention(device, pages)
    attention.upload(0, pool_bytes(keys), pool_bytes(values))
    return run_case(
        "sparse", attention, queries(2000), tables, biases, keys, values
    )


def main():
    device = engine.Device(engine.Placement.visible([0], range(8)))
    bad = dense_rows(device)
    gc.collect()
    bad += sparse_rows(device)
    print(f"total: {bad} failures (row-relative, non-finite, or per-row mismatch)")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
