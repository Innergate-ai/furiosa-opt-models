#!/usr/bin/env bash
# serve_nemochonk.sh MODEL_DIR [vllm args]: NemoChonk Nano on two NPUs, 32 users, on 127.0.0.1:PORT as model `nemochonk`, in the foreground (Ctrl-C stops it).
# DEVICES  the two NPUs; default 0,1
# PORT     default 8000
# CTX      longest prompt plus answer in tokens; default and at most 1048576, all users share the memory of a few such texts
# FOLDER   where a config.json for vLLM and links to MODEL_DIR's files go; default ~/.cache/nemochonk-serve
# NEMO_STATE_EVERY  a prompt's running state is kept after every so many tokens (a multiple of 2048), about 36 MB of host memory each, for later
#          texts with the same start; default 16384. --no-enable-prefix-caching turns all reuse off.
# Guessing ahead with the model's own draft layer is vLLM's option, off without it (experimental; used while at most 4 users a chip decode,
#          none of them with a JSON schema or a forced tool): --speculative-config '{"method": "mtp", "num_speculative_tokens": 2}'
# Run it in the Python environment the vLLM plugin was installed into. Text only; a request takes temperature, top_p, top_k, min_p and seed
# (without a temperature: 0), JSON schemas and forced tool calls; no logprobs or penalties.
set -euo pipefail
MODEL=${1:?usage: serve_nemochonk.sh MODEL_DIR [vllm args]}; shift
DEVICES=${DEVICES:-0,1}; PORT=${PORT:-8000}; CTX=${CTX:-1048576}; FOLDER=${FOLDER:-$HOME/.cache/nemochonk-serve}
[[ $DEVICES =~ ^[0-9]+,[0-9]+$ ]] || { echo "DEVICES must name two NPUs, as 0,1"; exit 1; }
python -m innergate_opt_vllm.mistral5_config "$MODEL" "$FOLDER"
export VLLM_ENABLE_V1_MULTIPROCESSING=0 FURIOSA_VISIBLE_CHIPS=$DEVICES FURIOSA_PAIR=$DEVICES
# vLLM refuses an interval without caching.
CACHE=(--enable-prefix-caching --prefix-cache-retention-interval "${NEMO_STATE_EVERY:-16384}")
for option in "$@"; do [[ $option != --no-enable-prefix-caching ]] || CACHE=(); done
exec vllm serve "$FOLDER" --host 127.0.0.1 --port "$PORT" --served-model-name nemochonk \
  --config-format hf --tokenizer-mode mistral --generation-config vllm --override-generation-config '{"temperature": 0}' \
  --max-model-len "$CTX" --block-size 2048 --max-num-seqs 32 --max-num-batched-tokens 4096 ${CACHE[@]+"${CACHE[@]}"} \
  --reasoning-parser mistral --enable-auto-tool-choice --tool-call-parser mistral "$@"
