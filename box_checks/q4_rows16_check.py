#!/usr/bin/env python3
"""Check 16 rows' routed experts in one launch bit for bit on one NPU (innergate, 2026-12-23)."""

import furiosa_opt_engine as engine


def main():
    device = engine.Device(engine.Placement.visible([0], range(8)))
    for name, value in engine.qwen4_moe.rows16_check(device, 50):
        print(f"{name}: {value:.6g}", flush=True)


if __name__ == "__main__":
    main()
