#!/usr/bin/env python3
"""Check Qwen4 QSA indexer prep on one RNGD chip against the numpy reference."""

import numpy as np
import furiosa_opt_engine as engine

import q4_qsa_ref as ref

ROWS = 128
HEADS = 4
DIM = 128
ROT = 32
BLOCK = 4
PAGE_BLOCKS = 4
PAGE_VALUES = PAGE_BLOCKS * DIM
PAGES = 9
SINK = PAGES - 1
# The model's rotary dim is 64 (2 * ROT): inv_freq[i] = theta^(-2i / 64).
INV_FREQ = 1.0 / (1e7 ** (np.arange(ROT, dtype=np.float32) / ROT))


def bf16_bits(x):
    """Little-endian-independent BF16 bit patterns, rounded nearest even."""
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    b = (b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))) & np.uint32(
        0xFFFF0000
    )
    return (b >> np.uint32(16)).astype(np.uint16)


def bf16_bytes(x):
    return np.ascontiguousarray(bf16_bits(x), dtype="<u2").tobytes()


def f32_bytes(x):
    return np.ascontiguousarray(x, dtype="<f4").tobytes()


def angles(positions):
    theta = (
        np.asarray(positions, dtype=np.float32)[:, None] * INV_FREQ[None, :]
    ).astype(np.float32)
    return ref.bf16(np.cos(theta)), ref.bf16(np.sin(theta))


def projected(rng, shape, scale):
    return ref.bf16((scale * rng.standard_normal(shape)).astype(np.float32))


def full(table):
    """The reference takes HF-style 64-wide tables, each angle twice (cat(freqs, freqs))."""
    return np.concatenate([table, table], axis=-1)


def query_reference(q, norm_w, cos, sin):
    normed = np.stack([ref.rms_norm(q[:, h, :], norm_w) for h in range(HEADS)], axis=1)
    return ref.rope(normed, full(cos)[:, None, :], full(sin)[:, None, :])


def ordered(bits):
    """Map sign-magnitude BF16 bits to adjacent integers for ULP distances."""
    bits = np.asarray(bits, dtype=np.uint16).astype(np.int32)
    magnitude = bits & 0x7FFF
    return np.where(bits & 0x8000, 0x8000 - magnitude, 0x8000 + magnitude)


def compare(name, got, want, results):
    got = np.asarray(got, dtype=np.uint16)
    want = np.asarray(want, dtype=np.uint16)
    assert got.shape == want.shape, (name, got.shape, want.shape)
    gf = (got.astype(np.uint32) << 16).view(np.float32)
    wf = (want.astype(np.uint32) << 16).view(np.float32)
    diff = np.abs(gf - wf)
    different = int(np.count_nonzero(got != want))
    max_ulp = int(np.max(np.abs(ordered(got) - ordered(want)), initial=0))
    mask = got != want
    flat = mask.reshape(-1, mask.shape[-1]) if mask.ndim > 1 else mask.reshape(1, -1)
    cols = np.nonzero(flat.any(axis=0))[0]
    print(
        f"{name}: {different}/{want.size} BF16 values differ, max ULP {max_ulp}; "
        f"max|diff| {np.nanmax(diff):.4g}, max|want| {np.nanmax(np.abs(wf)):.4g}, "
        f"non-finite got {int((~np.isfinite(gf)).sum())}; "
        f"differing last-axis indices (n={len(cols)}): "
        f"{cols[:12].tolist()}..{cols[-4:].tolist()}",
        flush=True,
    )
    results.append((different, max_ulp))


def page_offsets(physical):
    return [int(page) * PAGE_VALUES * 2 for page in physical]


def pool_array(data=None):
    if data is None:
        return np.zeros(PAGES * PAGE_VALUES, dtype=np.uint16)
    return np.frombuffer(data, dtype="<u2").copy()


def run_chunk(prep, q_norm, k_norm, positions, seed, results):
    rng = np.random.default_rng(seed)
    q = projected(rng, (ROWS, HEADS, DIM), 1.0)
    raw_k = projected(rng, (ROWS, DIM), 0.5)
    cos, sin = angles(positions)
    physical = np.array([5, 0, 7, 2, 4, 1, 6, 3], dtype=np.int64)
    pool = pool_array()
    query_bytes, pool_bytes = prep.chunk(
        bf16_bytes(q),
        bf16_bytes(raw_k),
        f32_bytes(cos),
        f32_bytes(sin),
        pool.astype("<u2").tobytes(),
        page_offsets(physical),
    )
    got_q = np.frombuffer(query_bytes, dtype="<f4").reshape(ROWS, HEADS, DIM)
    want_q = query_reference(q, q_norm, cos, sin)
    compare(f"chunk {positions[0]} queries", bf16_bits(got_q), bf16_bits(want_q), results)

    want_keys = ref.block_keys(raw_k, k_norm, full(cos), full(sin))
    want_pool = pool.reshape(PAGES, PAGE_BLOCKS, DIM)
    want_pool[physical] = bf16_bits(want_keys).reshape(8, PAGE_BLOCKS, DIM)
    got_pool = pool_array(pool_bytes).reshape(PAGES, PAGE_BLOCKS, DIM)
    compare(
        f"chunk {positions[0]} block keys and untouched pool",
        got_pool,
        want_pool,
        results,
    )


def run_decode(prep, q_norm, k_norm, positions, seed, results):
    rng = np.random.default_rng(seed)
    count = 8
    base = int(positions[0])
    q = projected(rng, (count, HEADS, DIM), 1.0)
    raw_k = projected(rng, (count, DIM), 0.5)
    cos, sin = angles(positions)
    physical_page = 5
    pool = pool_array()
    want_pool = pool.reshape(PAGES, PAGE_BLOCKS, DIM).copy()
    got_queries, want_queries = [], []
    got_keys, want_keys = [], []

    for i, position in enumerate(positions):
        position = int(position)
        block_start = position - position % BLOCK
        angle_at = block_start - base
        complete = position % BLOCK == BLOCK - 1
        offset = (
            physical_page * PAGE_VALUES * 2 + (position // BLOCK % PAGE_BLOCKS) * DIM * 2
            if complete
            else SINK * PAGE_VALUES * 2
        )
        before = pool.copy()
        query_bytes, pool_bytes = prep.row(
            position,
            bf16_bytes(q[i]),
            bf16_bytes(raw_k[i]),
            f32_bytes(cos[i]),
            f32_bytes(sin[i]),
            f32_bytes(cos[angle_at]),
            f32_bytes(sin[angle_at]),
            pool.astype("<u2").tobytes(),
            offset,
        )
        pool = pool_array(pool_bytes)
        got_queries.append(np.frombuffer(query_bytes, dtype="<f4").reshape(HEADS, DIM))
        want_queries.append(query_reference(q[i : i + 1], q_norm, cos[i : i + 1], sin[i : i + 1])[0])
        if complete:
            want = ref.block_keys(raw_k[: i + 1], k_norm, full(cos[: i + 1]), full(sin[: i + 1]))[-1]
            at = physical_page * PAGE_VALUES + (position // BLOCK % PAGE_BLOCKS) * DIM
            got_keys.append(pool[at : at + DIM])
            want_keys.append(bf16_bits(want))
            want_pool.reshape(-1)[at : at + DIM] = bf16_bits(want)
        else:
            assert np.array_equal(
                pool[: SINK * PAGE_VALUES], before[: SINK * PAGE_VALUES]
            ), f"incomplete row {position} changed a usable page"

    compare(
        f"decode {base} queries",
        bf16_bits(np.stack(got_queries)),
        bf16_bits(np.stack(want_queries)),
        results,
    )
    compare(f"decode {base} block keys", np.stack(got_keys), np.stack(want_keys), results)
    compare(
        f"decode {base} usable pool",
        pool[: SINK * PAGE_VALUES].reshape(SINK, PAGE_BLOCKS, DIM),
        want_pool[:SINK],
        results,
    )


def main():
    device = engine.Device(engine.Placement.visible([0], range(8)))
    rng = np.random.default_rng(4100)
    q_norm = projected(rng, (DIM,), 0.1)
    k_norm = projected(rng, (DIM,), 0.1)
    prep = engine.qwen4_moe.IndexerPrep(device, bf16_bytes(q_norm), bf16_bytes(k_norm))
    results = []

    for start, seed in [(0, 4200), (128, 4201), (1_048_448, 4202)]:
        run_chunk(prep, q_norm, k_norm, np.arange(start, start + ROWS), seed, results)

    for start, seed in [(0, 4300), (1_048_448, 4301)]:
        # Each decode case starts with a fresh four-raw-key ring.
        decode_prep = engine.qwen4_moe.IndexerPrep(
            device, bf16_bytes(q_norm), bf16_bytes(k_norm)
        )
        run_decode(
            decode_prep, q_norm, k_norm, np.arange(start, start + 8), seed, results
        )

    print(
        f"total: {sum(item[0] for item in results)} differing BF16 values, "
        f"max ULP {max(item[1] for item in results)}"
    )
    if max(item[1] for item in results) > 2:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
