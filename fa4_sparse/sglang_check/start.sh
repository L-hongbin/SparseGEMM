#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=5
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
exec python -m sglang.launch_server --model-path "$(realpath ../model/Qwen3.8-27B-FP8)" --host 127.0.0.1 --port 31205 --attention-backend fa4 --kv-cache-dtype "$1" --mem-fraction-static 0.55 --max-running-requests 8 --cuda-graph-max-bs 8 --context-length 8192 --cuda-graph-backend-prefill disabled --served-model-name q38
