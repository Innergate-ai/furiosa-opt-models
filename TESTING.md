# Testing the Mistral 5 Nano kernels on RNGD

This branch of Innergate's fork adds kernels for Mistral 5 Nano ("NemoChonk") to Furiosa's furiosa-opt-models. They are the `mistral5_*` files in [`crates/furiosa-opt-engine/src/decoder/`](crates/furiosa-opt-engine/src/decoder/). **The model can't be served yet:** there are single kernels, each with its own check, and no engine around them. For a model that runs, see the `qwen4` branch. This is not a Furiosa or Mistral product.

## What you need

- An RNGD card with the driver of Furiosa SDK 2026.4 or later, and the packages in [the installation guide's prerequisites](docs/getting-started/installation.md#prerequisites) (Ubuntu 24.04, `uv`, `rustup`, the aarch64 toolchain).
- `cargo-furiosa-opt` **0.9.0+g7c347e1a**, the version we test with. The installation guide installs the newest snapshot, which may refuse this branch's kernels.

```bash
V=v0.9.0+g7c347e1a; U=https://github.com/furiosa-ai/furiosa-opt-preview/releases/download/${V/+/%2B}
F=cargo-furiosa-opt-$V-x86_64-unknown-linux-gnu.tgz
mkdir -p ~/furiosa-opt-$V && cd ~/furiosa-opt-$V
curl -fsSLO "$U/SHA256SUMS" && curl -fsSL -o "$F" "$U/${F/+/%2B}" && grep "$F" SHA256SUMS | sha256sum -c - && tar xzf "$F"
export PATH=$(dirname "$(find "$PWD" -name furiosa-opt-driver -type f | head -1)"):$PATH
```

## Build

The build compiles every kernel: 15 minutes with 48 cores.

```bash
git clone -b nemochonk https://github.com/Innergate-ai/furiosa-opt-models && cd furiosa-opt-models
uv venv && source .venv/bin/activate
CARGO=cargo-furiosa-opt uv pip install --torch-backend cpu ./integrations/furiosa-opt-vllm
```

The number in `FURIOSA_VISIBLE_CHIPS` and `DEVICES` below is the card's: `0` for `/dev/rngd/npu0*`.

## Check the kernels

No model is needed: each check makes its own data, runs the kernel on the card and compares it with a reference calculation on the host.

```bash
FURIOSA_VISIBLE_CHIPS=0 python testing/check_kernels.py            # all of them
FURIOSA_VISIBLE_CHIPS=0 python testing/check_kernels.py route gdp  # some
```

| Check | Kernel |
| --- | --- |
| `wide` | reading and writing the residual streams |
| `gdp`, `gdp16`, `gdpflat` | the recurrence: for one group of users, for 16 users, and for 16 users in one round (the fast one) |
| `attend` | attention over the context |
| `front` | the router's scores and the projection to the experts' width, 16 rows |
| `route` | choosing each token's experts |
| `experts` | the 4-bit experts, 64 blocks of 8 rows |
| `shared` | the expert every token uses, 16 rows |
| `dense` | the plain feed-forward layer of four blocks, 16 rows |
| `join` | the end of an expert layer: sums, norm, back to full width, plus the shared expert, 16 rows |
| `head` | the output head, 32 rows (makes 1.6 GB of weights first) |

A check prints its largest errors or the number of values that are off, and the microseconds of a second launch. The first launch of a kernel includes loading it.
