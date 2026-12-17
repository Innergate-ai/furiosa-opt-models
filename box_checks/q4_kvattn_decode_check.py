"""Check Qwen4 paged FP8 decode attention on one RNGD chip."""

import gc

import torch
import furiosa_opt_engine as engine


ENTRIES = 513
BLOCK_BYTES = 2048
POSITIONS = [0, 1, 2, 3, 4, 7, 127, 2046, 2047, 2050, 2051]


def query(seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn((2, 8, 256), generator=generator, dtype=torch.float32) * 0.05


def pool_bytes(pool):
    return pool.view(torch.uint8).numpy().tobytes()


def float_bytes(values):
    return values.contiguous().numpy().tobytes()


def random_blocks(pool, blocks, seed):
    generator = torch.Generator().manual_seed(seed)
    values = torch.randn(
        (blocks.numel(), 4, 2, 256), generator=generator, dtype=torch.float32
    )
    pool.view(-1, 4, 2, 256)[blocks] = values.to(torch.float8_e4m3fn)


def reference(q, keys, values, blocks, bias):
    keys = keys.view(-1, 4, 2, 256)[blocks].float()
    values = values.view(-1, 4, 2, 256)[blocks].float()
    scores = torch.einsum("hgd,ethd->hget", q, keys)
    scores = scores + bias.reshape(1, 1, ENTRIES, 4)
    weights = torch.softmax(scores.flatten(2), dim=2).unflatten(2, (ENTRIES, 4))
    attended = torch.einsum("hget,ethd->hgd", weights, values)
    return attended.to(torch.bfloat16).float()


def compare(name, got, want):
    got = torch.frombuffer(bytearray(got), dtype=torch.bfloat16).reshape(2, 8, 256).float()
    finite = torch.isfinite(got)
    non_finite = int((~finite).sum())
    absolute = torch.where(finite, (got - want).abs(), torch.zeros_like(got))
    relative = absolute / want.abs().clamp_min(1e-6)
    row_relative = absolute / want.abs().max().clamp_min(1e-6)
    over = int(((row_relative > 1e-3) & finite).sum())
    print(
        f"{name}: max abs {absolute.max().item():.8g}, "
        f"max rel {relative.max().item():.8g}, "
        f"max row rel {row_relative.max().item():.8g}, "
        f"over 1e-3 row rel {over}/{want.numel()}, non-finite {non_finite}"
    )
    return over + non_finite


def dense_rows(device):
    pages = 256
    generator = torch.Generator().manual_seed(100)
    permutation = torch.randperm(pages, generator=generator)
    logical = torch.arange(ENTRIES)
    physical = permutation[logical // 4] * 4 + logical % 4
    keys = torch.zeros((pages, 16, 2, 256), dtype=torch.float8_e4m3fn)
    values = torch.zeros_like(keys)
    random_blocks(keys, physical, 101)
    random_blocks(values, physical, 102)
    attention = engine.qwen4_moe.KvDecodeAttention(device, pages)
    attention.upload(0, pool_bytes(keys), pool_bytes(values))

    bad = 0
    for position in POSITIONS:
        listed = position // 4
        blocks = physical[:1].repeat(ENTRIES)
        blocks[:listed] = physical[:listed]
        blocks[-1] = physical[position // 4]
        bias = torch.full((ENTRIES, 4), -1e30, dtype=torch.float32)
        bias[:listed] = 0.0
        bias[-1, : position % 4 + 1] = 0.0
        q = query(1000 + position)
        want = reference(q, keys, values, blocks, bias)
        got = attention.run(
            0,
            float_bytes(q),
            (blocks * BLOCK_BYTES).tolist(),
            float_bytes(bias),
        )
        bad += compare(f"dense position {position}", got, want)
    return bad


def sparse_rows(device):
    pages = 65_536
    generator = torch.Generator().manual_seed(200)
    picked = torch.randperm(pages * 4, generator=generator)[:512]
    tails = torch.tensor([400_000 % (pages * 4), 17_777, 93_421, 262_143])
    assert not torch.isin(tails, picked).any()
    keys = torch.zeros((pages, 16, 2, 256), dtype=torch.float8_e4m3fn)
    values = torch.zeros_like(keys)
    used = torch.cat((picked, tails))
    random_blocks(keys, used, 201)
    random_blocks(values, used, 202)
    attention = engine.qwen4_moe.KvDecodeAttention(device, pages)
    attention.upload(0, pool_bytes(keys), pool_bytes(values))

    bad = 0
    for own, tail in enumerate(tails):
        blocks = torch.cat((picked, tail.reshape(1)))
        bias = torch.full((ENTRIES, 4), -1e30, dtype=torch.float32)
        bias[:512] = 0.0
        bias[-1, : own + 1] = 0.0
        q = query(2000 + own)
        want = reference(q, keys, values, blocks, bias)
        got = attention.run(
            0,
            float_bytes(q),
            (blocks * BLOCK_BYTES).tolist(),
            float_bytes(bias),
        )
        bad += compare(f"sparse tail {int(tail)}, visible {own + 1}", got, want)
    return bad


def main():
    device = engine.Device(engine.Placement.visible([0], range(8)))
    bad = dense_rows(device)
    gc.collect()
    bad += sparse_rows(device)
    print(f"total: {bad} failing elements (row-relative error or non-finite)")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
