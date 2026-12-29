"""q4_qsa_ref.py

Pure-numpy reference reimplementation of the QSA (query-sparse-attention)
block indexer selection for ONE sequence.

Dependencies: numpy only (bf16 rounding is done on the bits).
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["bf16", "rms_norm", "rope", "block_keys", "select"]

BLOCK = 4            # tokens per block
HEAD_DIM = 128       # key/query head dim
ROT_DIM = 64         # rotary dim == width of the cos/sin tables
BUDGET_BLOCKS = 512  # default block budget


def bf16(x):
    """Round float32 values to bfloat16 precision, nearest even (as torch's bf16 cast; finite inputs)."""
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    b = (b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return b.view(np.float32)


def rms_norm(x, w, eps=1e-6):
    """Qwen4ExpTextRMSNorm: x / sqrt(mean(x^2) + eps) * (1 + w) in float32, then cast to bf16."""
    x = np.asarray(x, dtype=np.float32)
    w = np.asarray(w, dtype=np.float32)
    ms = np.mean(x * x, axis=-1, keepdims=True)
    y = (x / np.sqrt(ms + eps)) * (1.0 + w)
    return bf16(y)


def rope(x, cos, sin):
    """Rotate-half rotary on the first ``cos.shape[-1]`` dims; rest untouched."""
    x = np.asarray(x, dtype=np.float32)
    cos = np.asarray(cos, dtype=np.float32)
    sin = np.asarray(sin, dtype=np.float32)

    d = cos.shape[-1]          # rotary dim (64)
    h = d // 2                 # 32

    out = x.copy()
    x1 = x[..., :h]
    x2 = x[..., h:d]
    rot = np.concatenate([-x2, x1], axis=-1)
    # transformers runs this in the bf16 dtype of q/k and cos/sin: each product and the sum round.
    cos, sin = bf16(cos), bf16(sin)
    out[..., :d] = bf16(bf16(x[..., :d] * cos) + bf16(rot * sin))
    return bf16(out)


def block_keys(raw_k, k_norm_w, cos_table, sin_table):
    """raw_k [T, 128] -> pooled/normalised/roped block keys [T // 4, 128]."""
    raw_k = np.asarray(raw_k, dtype=np.float32)
    cos_table = np.asarray(cos_table, dtype=np.float32)
    sin_table = np.asarray(sin_table, dtype=np.float32)

    T, D = raw_k.shape
    nb = T // BLOCK
    if nb == 0:
        return np.zeros((0, D), dtype=np.float32)

    groups = raw_k[: nb * BLOCK].reshape(nb, BLOCK, D)
    pooled = bf16(groups.mean(axis=1))                 # [nb, D]
    normed = rms_norm(pooled, k_norm_w)                # [nb, D]

    starts = (BLOCK * np.arange(nb, dtype=np.int64))   # token index of each block
    cos = cos_table[starts]                           # [nb, 64]
    sin = sin_table[starts]                           # [nb, 64]
    return rope(normed, cos, sin)


def select(q, bk, pos, budget_blocks=BUDGET_BLOCKS):
    """q [4, 128] (normed + roped), bk [N, 128], pos -> sorted token positions."""
    q = np.asarray(q, dtype=np.float32)
    bk = np.asarray(bk, dtype=np.float32)

    n = (pos + 1) // BLOCK                            # complete visible blocks
    vis = bk[:n]

    if n > 0:
        s = q @ vis.T                                 # [heads, n] (float32)
        scores = np.maximum(s, 0.0).sum(axis=0) / math.sqrt(q.shape[-1])
    else:
        scores = np.zeros(0, dtype=np.float32)

    k = min(budget_blocks, n)
    if k > 0:
        keep = np.argpartition(-scores, k - 1)[:k]    # any tie order
        keep = np.sort(keep).astype(np.int64)
    else:
        keep = np.zeros(0, dtype=np.int64)

    blocks = (keep[:, None] * BLOCK + np.arange(BLOCK, dtype=np.int64)[None, :])
    tail = np.arange(BLOCK * n, pos + 1, dtype=np.int64)

    sel = np.concatenate([blocks.reshape(-1), tail]).astype(np.int64)
    return np.sort(sel)


if __name__ == "__main__":
    rng = np.random.default_rng(1234)

    T = 3000
    P = T + 16

    raw_k = (0.5 * rng.standard_normal((T, HEAD_DIM))).astype(np.float32)
    k_norm_w = (1.0 + 0.05 * rng.standard_normal(HEAD_DIM)).astype(np.float32)
    theta = (0.1 * rng.standard_normal((P, ROT_DIM))).astype(np.float32)
    cos_table = np.cos(theta).astype(np.float32)
    sin_table = np.sin(theta).astype(np.float32)

    bk = block_keys(raw_k, k_norm_w, cos_table, sin_table)
    assert bk.shape == (T // BLOCK, HEAD_DIM)
    assert bk.dtype == np.float32

    q = bf16(0.5 * rng.standard_normal((4, HEAD_DIM)).astype(np.float32))

    for pos in range(2051):
        sel = select(q, bk, pos)
        assert sel.dtype.kind in "iu"
        assert np.array_equal(sel, np.arange(pos + 1, dtype=sel.dtype)), pos

    pos = T - 1
    sel = select(q, bk, pos)
    n_expected = BUDGET_BLOCKS * BLOCK + (T % BLOCK)
    assert sel.shape == (n_expected,), (sel.shape, n_expected)
    assert sel.min() >= 0
    assert sel.max() <= pos
    assert np.unique(sel).shape[0] == sel.shape[0]

    print("ok")
