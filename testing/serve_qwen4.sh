#!/usr/bin/env bash
# serve_qwen4.sh MODEL_DIR [vllm args]: Qwen4-35B-A3B-FP8 on 127.0.0.1:PORT as model `qwen4`, in the foreground (Ctrl-C stops it).
# DEVICES  one NPU (`0`, 16 users) or two that share the experts (`0,1`, 32 users); default 0
# PORT     default 8000
# CTX      longest prompt plus answer in tokens; default 262144
# Run it in the Python environment the vLLM plugin was installed into. Requests must be greedy (temperature 0).
set -euo pipefail
MODEL=${1:?usage: serve_qwen4.sh MODEL_DIR [vllm args]}; shift
DEVICES=${DEVICES:-0}; PORT=${PORT:-8000}; CTX=${CTX:-262144}
[ -d "$MODEL/tokenizer-compat" ] || { echo "$MODEL/tokenizer-compat is missing: download the whole model repository"; exit 1; }
export VLLM_ENABLE_V1_MULTIPROCESSING=0 FURIOSA_VISIBLE_CHIPS=$DEVICES
export QWEN4_PREFILL=1 QWEN4_PREFILL_BATCH=16 QWEN4_PREFIX_SAVES=0 QWEN4_FP8_DENSE=1 QWEN4_FP8_HEAD=1 QWEN4_GDN_CHUNK=0
USERS=16; BATCH=2048
if [[ $DEVICES == *,* ]]; then
  export QWEN4_SHARE=1 FURIOSA_PAIR=$DEVICES FURIOSA_PAIR_BYTES=1073741824; USERS=32; BATCH=4096
fi
exec vllm serve "$MODEL" --host 127.0.0.1 --port "$PORT" --served-model-name qwen4 --tokenizer "$MODEL/tokenizer-compat" \
  --max-model-len "$CTX" --block-size 1072 --max-num-seqs $USERS --max-num-batched-tokens $BATCH --no-enable-prefix-caching \
  --override-generation-config '{"temperature": 0, "top_p": 1.0, "top_k": 0}' \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder "$@"
