# Testing Mistral 5 Nano on RNGD

This branch of Innergate's fork adds kernels for Mistral 5 Nano ("NemoChonk") to Furiosa's furiosa-opt-models, and an engine and server for two RNGD cards around them. They are the `mistral5_*` files in [`crates/innergate/engine/src/decoder/`](crates/innergate/engine/src/decoder/). It is work in progress: the server takes the model's full context of 1,048,576 tokens and answers greedily. This is not a Furiosa or Mistral product.

## What you need

- An RNGD card (two to serve the model) with the driver of Furiosa SDK 2026.4 or later, and the packages in [the installation guide's prerequisites](docs/getting-started/installation.md#prerequisites) (Ubuntu 24.04, `uv`, `rustup`, the aarch64 toolchain).
- `cargo-furiosa-opt` **0.9.0+g3b48f06f**, the version we test with. The installation guide installs the newest snapshot, which may refuse this branch's kernels.

```bash
V=v0.9.0+g3b48f06f; U=https://github.com/furiosa-ai/furiosa-opt-preview/releases/download/${V/+/%2B}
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
CARGO=cargo-furiosa-opt uv pip install --torch-backend cpu ./integrations/innergate-opt-vllm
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

## Serve the model

You need two cards and the checkpoint in Mistral's own format (`params.json`, `tekken.json`, `consolidated-*.safetensors`) from whoever may give it to you; we do not hand it out.

```bash
DEVICES=0,1 PORT=8000 bash testing/serve_nemochonk.sh /path/to/nemochonk-nano
curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' -d '{"model": "nemochonk",
  "messages": [{"role": "user", "content": "What is 17 * 23?"}], "reasoning_effort": "low", "max_tokens": 600}'
```

It listens on 127.0.0.1 without a key. Up to 32 requests run at once; more wait.

- **What a request may ask for:** `temperature`, `top_p`, `top_k`, `min_p` and `seed`; without a temperature it is 0. JSON answers (`response_format`), tools with a free choice, forced tool calls (`tool_choice` of `required` or a name) and vLLM's `structured_outputs` work, also streamed, and cost no measurable speed. Such JSON comes on one line (an `x-guidance` in the schema changes that). Logprobs and penalties get HTTP 400.
- **Thinking counts towards `max_tokens`**, also before a JSON answer: with a small limit the answer may be empty or cut off. `reasoning_effort` is `low`, `high` or `max`.
- **Prefix caching is on.** A follow-up reads only what is new, from the last whole block of 2,048 tokens on. A text that shares only its start with an earlier one goes on from the last 16,384 tokens they share (`NEMO_STATE_EVERY`). `--no-enable-prefix-caching` turns it off.
- **The same prompt may get another answer, even at temperature 0**, where two tokens are nearly equal: the experts' outputs are added in an order that depends on what else is in the step. We have seen it for a prompt sent alone, too.
- **A long prompt slows the other users down while it is read**: each of them gets a token about every 170 ms, and the prompt takes about 20% longer. `NEMO_STEP_MS` (150) sets how often they step: more favours prompts, also many short ones at once.
- **A short prompt waits up to half a second for others to be read with**, if users are decoding: a chunk of prompts takes nearly as long for one as for four. `NEMO_GATHER_MS` (500) changes it, 0 turns it off.
- **Guessing ahead is vLLM's own option and off by default** (experimental): `--speculative-config '{"method": "mtp", "num_speculative_tokens": 2}'`, 1 to 3 tokens a step; 2 was the fastest with coding requests. The chips guess with the model's draft layer and take wrong guesses back themselves, so vLLM's scheduler and its metrics do not see guesses. It works while at most 4 users a chip are decoding and none has a JSON schema or a forced tool; otherwise the normal step runs. Other methods are refused.
- `NEMO_LOG=1` prints every five seconds what either chip did; `NEMO_SPANS=16` where the time of every 16th chunk and step went, at a small cost.

The two cards work side by side: each has 16 of the users and half of every expert. A prompt that comes alone is read by both, a chunk each.

Measured through the server on two cards, pieces of ordinary text, 2026-12-31 and 2027-01-01:

| Load | Result |
| --- | --- |
| 32 prompts of 1,000 tokens at once | 3,590 to 4,270 tokens/s read |
| 32 prompts of 2,000 tokens at once | 4,240 tokens/s read |
| 32 users, 200 new tokens each, the likeliest token / drawn | 739 / 657 to 660 tokens/s written, the start included |
| 32 short chats, 200 new tokens each, plain or JSON | 606 to 758 tokens/s written, the start included |
| A follow-up of 1,100 tokens in a chat of 25,000 to 31,000 | first token after 1.4 to 1.7 s; 10 to 12 s without prefix caching |
| 32 users, 1,000 tokens read and 300 written | 490 tokens/s written, 2,120 of both |
| one prompt of 120,000 tokens | first token after 53 s, then 48 ms a token |
| two prompts of 120,000 tokens at once | first tokens after 87 and 90 s |
| one prompt of 400,000 tokens | first token after 197 s, then 71 ms a token |
| one prompt of 1,048,000 tokens | first token after 621 s, then 128 ms a token |

To run it as a service (start, stop, status, restart after a crash): [OPERATIONS.md](OPERATIONS.md).
