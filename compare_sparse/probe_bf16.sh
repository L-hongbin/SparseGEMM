#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
case "$1" in
 fa4_sparse|tritonm) ;;
 *) exit 2;;
esac
sed 's/31205/31206/g;s/"fp8_e4m3"/"bf16"/' "$1/probe.py" | python > "$1/bf16_probe.txt"
Q38_PORT=31206 python fa4_sparse/model_check.py > "$1/bf16_model.jsonl"
cat "$1/bf16_probe.txt"
grep -c '"correct": true' "$1/bf16_model.jsonl"
