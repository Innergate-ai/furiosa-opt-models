# Running the NemoChonk Nano server

`testing/nemochonk_ctl.sh` starts, stops and watches the server of `testing/serve_nemochonk.sh`. Build and check first: [TESTING.md](TESTING.md). Run it in the
Python environment that the vLLM plugin was installed into.

```bash
export DEVICES=0,1 PORT=8000
bash testing/nemochonk_ctl.sh start /path/to/nemochonk-nano      # returns when /health answers
bash testing/nemochonk_ctl.sh status                             # exit code 0: running and healthy
bash testing/nemochonk_ctl.sh watch /path/to/nemochonk-nano      # starts it if needed, and again after a crash
bash testing/nemochonk_ctl.sh stop
```

What follows the model's folder goes to `vllm serve`. `stop` and `restart` cut off the answers under way. `watch` stays in the foreground: run it under systemd, tmux
or the like. Ending `watch` leaves the server running.

| Setting | Default | Meaning |
|---|---|---|
| `DEVICES` | `0,1` | the two NPUs |
| `PORT` | `8000` | on 127.0.0.1 only: put a gateway with authentication in front |
| `CTX` | `1048576` | longest prompt and answer together, in tokens |
| `FOLDER` | `~/.cache/nemochonk-serve` | the model's folder as vLLM wants it, made at every start |
| `NEMO_STATE_EVERY` | `16384` | see `serve_nemochonk.sh` |
| `NEMO_STEP_MS` | `100` | while prompts are read, the others step every so many milliseconds: more favours first tokens and long prompts, less the answers under way |
| `STATE` | `~/.nemochonk` | pid file and one log a start; old logs are never deleted |
| `WAIT` | `900` | seconds until a start counts as failed; the server is then left as it is |
| `WATCH_EVERY` | `15` | seconds between two looks; four failures of `/health` in a row mean a restart |
| `WATCH_BACKOFF` | `10` | seconds before the first restart, doubled up to 300, back to this after 10 healthy minutes |

Use the same `STATE` and `PORT` for all commands of one server, and others for a second server.

## Faster answers for few users

`--speculative-config '{"method": "mtp", "num_speculative_tokens": 2}'` lets the model's draft layer guess two tokens ahead. Coding requests were 36 to 41% faster with one to four
users. It works with at most 4 users on a chip (8 in all), none of them with a JSON schema or a forced tool; otherwise the server steps as without it. It takes about 2 GB a chip.

## Several customers on one server

Texts that begin alike are read once and kept. Without more, that holds across customers: a fast first token tells that somebody has sent the same text before. Let the
gateway put a `cache_salt` of each customer's own into every request, and replace what a client sends there itself.

## What to look at

- `/health`: 200 while the server works.
- `/metrics`: `vllm:num_requests_running` (at most 32) and `vllm:num_requests_waiting` (above 0 for long: too many users), `vllm:kv_cache_usage_perc` (near 1: the texts do
  not fit at once, requests wait), `vllm:time_to_first_token_seconds`, and with guesses `vllm:spec_decode_num_accepted_tokens_total`.
- The log in `STATE`: `panicked` or `Traceback` is a fault worth reporting, with the lines around it.

## Known limits

- Logprobs, penalties and some other sampling options are refused with HTTP 400 and the reason. Text only.
- The model thinks before it answers, and that counts: with a low `max_tokens` the answer can be empty with finish reason `length`.
- Temperature 0 does not promise equal texts: a user's neighbours change the last digits of the sums, and a near-tie can then go the other way.
- New text takes time to read: about 37 s to the first token for 84,000 tokens, 12 minutes for a million; two new prompts of 120,000 tokens at once about 90 s. A follow-up on a
  kept text starts in one or two seconds.
- What is kept of earlier texts is lost at a restart.
