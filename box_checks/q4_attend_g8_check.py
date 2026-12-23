#!/usr/bin/env python3
"""Check decode attention's grouped passes and time its gathers on one NPU (innergate, 2026-12-23)."""

import furiosa_opt_engine as engine


def main():
    device = engine.Device(engine.Placement.visible([0], range(8)))
    for name, value in engine.qwen4_moe.attend_g8_check(device, 100):
        print(f"{name}: {value:.6g}", flush=True)


if __name__ == "__main__":
    main()
