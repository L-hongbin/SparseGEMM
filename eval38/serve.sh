#!/bin/bash
cd "$(dirname "$0")"
names=("" -FP8 -NVFP4 "")
i=$1
export CUDA_VISIBLE_DEVICES=$i
log=server$i.log
if [[ $# != 1 ]]; then
    echo 'Use serve.sh GPU for the baseline or bench_attn8.py GPU for FP8 attention.' >&2
    exit 2
fi
exec python -m sglang.launch_server --model-path "$(realpath ../../model/Qwen3.8-27B${names[i]})" --port $((31200+i)) --host 127.0.0.1 --served-model-name q38 --chat-template "$(realpath ../../model/Qwen3.8-27B/chat_template.jinja)" --mem-fraction-static 0.86 --max-running-requests 64 --cuda-graph-max-bs 64 > "$log" 2>&1
