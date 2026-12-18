#!/usr/bin/env python3
"""Check the Qwen4 block-FP8 prefill row projection on one NPU (innergate, 2026-12-18)."""

import furiosa_opt_engine as engine


def main():
    device = engine.Device(engine.Placement.visible([0], range(8)))
    for name, value in engine.qwen4_moe.dense8_check(device, 20):
        print(f"{name}: {value:.6g}", flush=True)


if __name__ == "__main__":
    main()
