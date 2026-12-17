"""Check Qwen4's paged FP8 commits on one RNGD chip."""

import torch
import furiosa_opt_engine as engine


SPECIAL = torch.tensor(
    [
        0.0,
        -0.0,
        1.0,
        -2.0,
        448.0,
        -448.0,
        480.0,
        -480.0,
        10000.0,
        -10000.0,
        2**-9,
        -(2**-9),
        2**-10,
        -(2**-10),
        3 * 2**-10,
        1.0625,
        1.1875,
        2**-24,
        -(2**-24),
    ],
    dtype=torch.float32,
)


def bf16_rows(rows, seed):
    generator = torch.Generator().manual_seed(seed)
    values = torch.randn((rows, 2, 256), generator=generator, dtype=torch.float32) * 96
    flat = values.view(-1)
    flat[: SPECIAL.numel()] = SPECIAL
    return values.to(torch.bfloat16)


def bf16_bytes(values):
    return values.view(torch.uint16).numpy().tobytes()


def expected(values):
    return values.clamp(-448, 448).to(torch.float8_e4m3fn).float()


def read_back(pool, layer, slot, start, stop):
    keys, values = pool.read_back(layer, slot, start, stop)
    shape = (stop - start, 2, 256)
    return tuple(
        torch.frombuffer(bytearray(data), dtype=torch.float32).reshape(shape)
        for data in (keys, values)
    )


def compare(name, got, want):
    different = (got != want).sum().item()
    print(f"{name}: {different} of {want.numel()} elements differ")
    return different


def main():
    device = engine.Device(engine.Placement.visible([0], range(8)))
    pool = engine.qwen4_moe.KvPool(device, 24, 2)
    pool.reserve(0, 16)
    pool.reserve(1, 32)
    pool.reserve(0, 160)
    pool.reserve(1, 160)

    differing = 0
    for slot in range(2):
        keys = bf16_rows(128, 100 + slot)
        values = bf16_rows(128, 200 + slot)
        pool.commit_chunk(0, slot, 0, bf16_bytes(keys), bf16_bytes(values))
        got_keys, got_values = read_back(pool, 0, slot, 0, 128)
        differing += compare(f"chunk slot {slot} keys", got_keys, expected(keys))
        differing += compare(f"chunk slot {slot} values", got_values, expected(values))

    rows = [(row % 2, 128 + row // 2) for row in range(64)]
    keys = bf16_rows(64, 300)
    values = bf16_rows(64, 400)
    pool.commit_rows(0, rows, bf16_bytes(keys), bf16_bytes(values))
    for slot in range(2):
        selected = torch.arange(slot, 64, 2)
        got_keys, got_values = read_back(pool, 0, slot, 128, 160)
        differing += compare(f"rows slot {slot} keys", got_keys, expected(keys[selected]))
        differing += compare(f"rows slot {slot} values", got_values, expected(values[selected]))

    pool.reserve(0, 161)
    key = bf16_rows(1, 500)
    value = bf16_rows(1, 600)
    pool.commit_rows(0, [(0, 160)], bf16_bytes(key), bf16_bytes(value))
    got_key, got_value = read_back(pool, 0, 0, 160, 161)
    differing += compare("single row key", got_key, expected(key))
    differing += compare("single row value", got_value, expected(value))

    pool.reserve(0, 192)
    keys = bf16_rows(2, 700)
    values = bf16_rows(2, 800)
    pool.commit_rows(0, [(0, 176), (0, 191)], bf16_bytes(keys), bf16_bytes(values))
    first_key, first_value = read_back(pool, 0, 0, 176, 177)
    last_key, last_value = read_back(pool, 0, 0, 191, 192)
    differing += compare("page first key", first_key, expected(keys[0]))
    differing += compare("page first value", first_value, expected(values[0]))
    differing += compare("page last key", last_key, expected(keys[1]))
    differing += compare("page last value", last_value, expected(values[1]))

    pool.release(0)
    pool.release(1)
    print(f"total: {differing} differing elements")
    if differing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
