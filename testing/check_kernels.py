#!/usr/bin/env python3
"""check_kernels.py [CHECK...]: run the Mistral 5 Nano kernels' checks on the first visible card and print what they measure."""

import sys

import furiosa_opt_engine as engine

CHECKS = ("wide", "gdp", "gdp16", "gdpflat", "attend", "front", "route", "experts", "shared", "dense", "join", "head")


def main():
    device = engine.Device(engine.Placement.visible([0], range(8)))
    for check in sys.argv[1:] or CHECKS:
        print(check)
        for name, value in engine.mistral5.check(device, check):
            print(f"  {name}: {value:.6g}", flush=True)


if __name__ == "__main__":
    main()
