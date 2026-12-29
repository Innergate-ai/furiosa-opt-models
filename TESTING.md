# Testing Qwen4 on RNGD

This branch of Innergate's fork adds kernels and an engine for [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) to Furiosa's furiosa-opt-models. The kernels are the `qwen4_*` files in [`crates/furiosa-opt-engine/src/decoder/`](crates/furiosa-opt-engine/src/decoder/); start reading at `qwen4_engine.rs`. It is work in progress and not a Furiosa product.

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
git clone -b qwen4 https://github.com/Innergate-ai/furiosa-opt-models && cd furiosa-opt-models
uv venv && source .venv/bin/activate
CARGO=cargo-furiosa-opt uv pip install --torch-backend cpu ./integrations/furiosa-opt-vllm
```

The number in `FURIOSA_VISIBLE_CHIPS` and `DEVICES` below is the card's: `0` for `/dev/rngd/npu0*`.

## Check single kernels

These need no model. Each runs one kernel on the card and compares it with a reference calculation:

```bash
for check in rows16 dense8 attend_g8 indexer_prep; do FURIOSA_VISIBLE_CHIPS=0 python box_checks/q4_${check}_check.py; done
```

Look at the counts of differing values, which should be 0. The exception is `indexer_prep`, where a few values may differ in their last bit (3 in our run). `us` is the time of a launch in microseconds.

## Serve the model

Download the whole model repository (about 60 GB; its `tokenizer-compat` folder is needed too), then start the server on one card or on two that share the experts:

```bash
uvx --from huggingface_hub hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir ~/Qwen4-35B-A3B-FP8
DEVICES=0,1 testing/serve_qwen4.sh ~/Qwen4-35B-A3B-FP8     # two cards, 32 users
DEVICES=0 testing/serve_qwen4.sh ~/Qwen4-35B-A3B-FP8       # one card, 16 users
```

When the log says the server has started, ask it questions with known answers from another terminal. The second form adds a prompt of about 100,000 tokens:

```bash
python testing/try_qwen4.py 8000
python testing/try_qwen4.py 8000 100000
```

## What we measured

Two cards sharing the experts, engine bff80c0b, 2026-12-29:

| Test | Result |
| --- | --- |
| 1,819 Portuguese exam questions, 32 at once | 94.4% right, 0 errors, 617 answer tokens/s over the whole run |
| One prompt of 262,000 tokens | hidden code found, 122 s |
| One prompt of 770,000 tokens (`CTX=776000`) | hidden code found, 607 s |

## Known limits

- Greedy answers only: a request with a temperature other than 0 fails with HTTP 500.
- All users share one memory pool for their context. If it runs full, the server stops.
- Prefix caching is off.
