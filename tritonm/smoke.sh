#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=5
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
exec python -m tritonm.launch --model-path "$(realpath ../model/Qwen3.8-27B-FP8)" --host 127.0.0.1 --port 31205 --attention-backend triton --kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.55 --max-running-requests 8 --cuda-graph-max-bs 8 --cuda-graph-backend-prefill disabled --context-length 8192 --served-model-name q38
