#!/usr/bin/env python3
"""Offline replay of QWEN4_SELECT_DUMP selections: row-group union windows.

Reads the binary dump written by qwen4_index_score.rs `select128` (one record per
128-row chunk: u64 LE `start`, then 128 rows x 512 u32 LE block ids; dense rows are
512 x 0xFFFFFFFF). Dense rows are ignored. For each group size g (rows split into
128/g consecutive groups) it reports the per-group union of distinct block ids, the
number of `window`-sized attention windows that union needs, and the row-window work
(sum over groups of g * windows, proportional to attention work if kernel cost scales
with rows). The per-row causal tail is NOT part of the dump and is ignored.

Usage: q4_union_replay.py DUMP [--groups 128,64,32,16] [--window 512]
       q4_union_replay.py DUMP --selftest
"""

import argparse
import math
import struct
import sys
import tempfile
import os

import numpy as np

ROWS = 128
BLOCKS = 512
RECORD_BYTES = 8 + ROWS * BLOCKS * 4
DENSE_ID = 0xFFFFFFFF


def load_records(path):
    """(starts, rows) per record; rows are [128, 512] uint32 block ids."""
    with open(path, "rb") as fh:
        buf = fh.read()
    if len(buf) % RECORD_BYTES:
        sys.exit(f"{path}: {len(buf)} bytes is not a multiple of the {RECORD_BYTES}-byte record size")
    starts, rows_list = [], []
    for off in range(0, len(buf), RECORD_BYTES):
        (start,) = struct.unpack_from("<Q", buf, off)
        rows = np.frombuffer(buf, dtype="<u4", count=ROWS * BLOCKS, offset=off + 8).reshape(ROWS, BLOCKS)
        starts.append(start)
        rows_list.append(rows)
    return starts, rows_list


def sparse_rows(rows):
    """Indices and block ids of the rows that are not dense (all 0xFFFFFFFF)."""
    dense = np.all(rows == DENSE_ID, axis=1)
    idx = np.flatnonzero(~dense)
    return idx, rows[idx]


def analyze(starts, rows_list, groups, window):
    per_group_union = {g: [] for g in groups}
    per_group_windows = {g: [] for g in groups}
    per_record_totals = {g: [] for g in groups}
    per_record_work = {g: [] for g in groups}
    overlaps_per_record = []
    for rows in rows_list:
        idx, ids = sparse_rows(rows)
        for g in groups:
            total_windows = 0
            work = 0
            for lo in range(0, ROWS, g):
                group_ids = ids[(idx >= lo) & (idx < lo + g)]
                union = np.unique(group_ids) if group_ids.size else np.empty(0, dtype=ids.dtype)
                windows = math.ceil(len(union) / window)
                per_group_union[g].append(len(union))
                per_group_windows[g].append(windows)
                total_windows += windows
                work += g * windows
            per_record_totals[g].append(total_windows)
            per_record_work[g].append(work)
        # Each sparse row's overlap with the sparse row before it (dense rows ignored).
        if ids.shape[0] > 1:
            sets = [set(row.tolist()) for row in ids]
            shared = [len(a & b) / BLOCKS for a, b in zip(sets[1:], sets[:-1])]
            overlaps_per_record.append(sum(shared) / len(shared))
    summary = {}
    for g in groups:
        union = np.array(per_group_union[g], dtype=np.float64)
        windows = np.array(per_group_windows[g], dtype=np.float64)
        summary[g] = {
            "union_mean": union.mean(),
            "union_p50": np.percentile(union, 50),
            "union_p95": np.percentile(union, 95),
            "windows_mean": windows.mean(),
            "total_windows": float(np.mean(per_record_totals[g])),
            "row_window_work": float(np.mean(per_record_work[g])),
        }
    return {
        "records": len(starts),
        "summary": summary,
        "per_record_totals": per_record_totals,
        "per_record_work": per_record_work,
        "overlap_per_record": overlaps_per_record,
        "overlap_mean": float(np.mean(overlaps_per_record)) if overlaps_per_record else float("nan"),
    }


def report(result, groups, window):
    print(
        f"q4_union_replay: {result['records']} records, window {window}, "
        f"groups {','.join(map(str, groups))}"
    )
    for g in groups:
        s = result["summary"][g]
        print(
            f"g={g:<4} union blocks: mean={s['union_mean']:.1f} p50={s['union_p50']:.1f} "
            f"p95={s['union_p95']:.1f} | windows/group mean={s['windows_mean']:.2f} | "
            f"total windows/record={s['total_windows']:.2f} | "
            f"row-window work={s['row_window_work']:.1f}"
        )
    print(
        f"overlap: each row shares {result['overlap_mean']:.3f} of its {BLOCKS} blocks "
        f"with the row before it (mean over records)"
    )


def selftest():
    """Two synthetic records with hand-computed unions; asserts the replay numbers."""
    # Record 1: every row picks blocks 0..511 -> every group's union is 512 blocks.
    rec1 = np.tile(np.arange(BLOCKS, dtype=np.uint32), (ROWS, 1))
    # Record 2: rows 0..15 dense; rows 16..127 alternate 0..511 (even) / 512..1023 (odd).
    rec2 = np.empty((ROWS, BLOCKS), dtype=np.uint32)
    rec2[:16] = DENSE_ID
    rec2[np.arange(16, ROWS, 2)] = np.arange(BLOCKS, dtype=np.uint32)
    rec2[np.arange(17, ROWS, 2)] = np.arange(BLOCKS, 2 * BLOCKS, dtype=np.uint32)
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tmp:
        path = tmp.name
        for start, rows in ((0, rec1), (512, rec2)):
            tmp.write(struct.pack("<Q", start))
            tmp.write(rows.tobytes())
    try:
        starts, rows_list = load_records(path)
        groups = [128, 64, 32, 16]
        result = analyze(starts, rows_list, groups, window=512)
        assert result["records"] == 2, result["records"]
        # Record 1: union 512 -> 1 window per group at any g; work = g * (128/g) = 128.
        assert result["per_record_totals"][128] == [1, 2], result["per_record_totals"][128]
        assert result["per_record_totals"][64] == [2, 4], result["per_record_totals"][64]
        assert result["per_record_totals"][32] == [4, 8], result["per_record_totals"][32]
        assert result["per_record_totals"][16] == [8, 14], result["per_record_totals"][16]
        assert result["per_record_work"][128] == [128, 256], result["per_record_work"][128]
        assert result["per_record_work"][64] == [128, 256], result["per_record_work"][64]
        assert result["per_record_work"][32] == [128, 256], result["per_record_work"][32]
        assert result["per_record_work"][16] == [128, 224], result["per_record_work"][16]
        # Pooled unions for g=128: [512, 1024]; for g=16: eight 512s (record 1), then record 2's
        # dense group (0) plus seven 1024s — 16 groups in all.
        assert abs(result["summary"][128]["union_mean"] - 768.0) < 1e-9
        pooled16 = (8 * 512 + 0 + 7 * 1024) / 16
        assert abs(result["summary"][16]["union_mean"] - pooled16) < 1e-9
        # Record 1 rows overlap fully; record 2's even/odd rows never overlap.
        assert result["overlap_per_record"] == [1.0, 0.0], result["overlap_per_record"]
        assert abs(result["overlap_mean"] - 0.5) < 1e-9
        print("selftest: record unions and window counts as designed; all assertions passed")
        report(result, groups, 512)
    finally:
        os.unlink(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dump", nargs="?", help="QWEN4_SELECT_DUMP binary file")
    ap.add_argument("--groups", default="128,64,32,16", help="comma-separated row-group sizes")
    ap.add_argument("--window", type=int, default=512, help="attention window size in blocks")
    ap.add_argument("--selftest", action="store_true", help="run the built-in synthetic check")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.dump:
        ap.error("DUMP is required unless --selftest")
    groups = []
    for raw in args.groups.split(","):
        g = int(raw)
        if g <= 0 or ROWS % g:
            sys.exit(f"invalid group size {g}: must divide {ROWS}")
        groups.append(g)
    if args.window <= 0:
        sys.exit(f"invalid window {args.window}")
    starts, rows_list = load_records(args.dump)
    report(analyze(starts, rows_list, groups, args.window), groups, args.window)


if __name__ == "__main__":
    main()