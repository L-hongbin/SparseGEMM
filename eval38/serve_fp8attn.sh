#!/bin/bash
set -eu
cd "$(dirname "$0")"
case "$1" in
  0|1) variant=FP8 ;;
  2|3) variant=NVFP4 ;;
  *) exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES=$1 SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
exec python fp8_attention.py --model-path "$(realpath ../../model/Qwen3.8-27B-${variant})" \
    --port "$((31210+$1))" --host 127.0.0.1 --served-model-name q38 \
    --chat-template "$(realpath ../../model/Qwen3.8-27B/chat_template.jinja)" \
    --mem-fraction-static 0.86 --max-running-requests 64 --cuda-graph-max-bs 64 \
    --mamba-radix-cache-strategy extra_buffer --page-size 64 \
    --attention-backend trtllm_mha --kv-cache-dtype fp8_e4m3
