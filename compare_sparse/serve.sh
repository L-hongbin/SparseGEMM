#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=6 SGLANG_JIT_DEEPGEMM_PRECOMPILE=0 TRITONM_IMPL=native FA4_SPARSE_SPLIT_KV=${FA4_SPARSE_SPLIT_KV:-0}
case "$1" in
 tritonm) module=tritonm.launch; backend=triton;;
 fa4_sparse) module=fa4_sparse.launch; backend=fa4;;
 *) exit 1;;
esac
exec python -m "$module" --model-path "$(realpath ../model/Qwen3.8-27B-FP8)" --host 127.0.0.1 --port 31206 --attention-backend "$backend" --page-size 128 --kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.55 --max-running-requests 8 --cuda-graph-max-bs 8 --cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 32 128 256 512 1024 2048 3072 4096 8192 --context-length 8192 --served-model-name q38 --stream-interval 1
