#!/bin/bash
# One pair of GPUs per precision. Wait for validated dispatch and free devices.
set -eu
cd "$(dirname "$0")"
export Q38_WEIGHT_KIND=${1:?expected fp8 or nvfp4}
case "$1" in
  fp8|nvfp4) ;;
  *) exit 2 ;;
esac
w=$1
exec 8>".schedule_weight_${w}.lock"
flock -n 8
until [ -s "../weight_sparse/inference_trace_${w}_split2_acc.json" ] && [ -s "../weight_sparse/performance_${w}_split2_acc.json" ];do sleep 60; done
/opt/sglang/bin/python -u queue_weight24.py >> "queue_weight24_${w}.log" 2>&1 &
queue=$!
until [ -d "results/${w}_weight24_xhigh_extra" ]; do
    kill -0 "$queue" || exit 1
    sleep 20
done
bash score_weight24.sh &
scorer=$!
CUDA_VISIBLE_DEVICES="" /tmp/ve38/bin/python -u score_weight24.py >>"report_weight24_${w}.log" 2>&1 &
report=$!
wait "$queue"
wait "$scorer"
wait "$report"
