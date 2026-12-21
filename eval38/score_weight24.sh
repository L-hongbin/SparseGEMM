#!/bin/bash
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
suffix=$(/opt/sglang/bin/python -c "from weight24 import SUFFIX; print(SUFFIX)")
exec 9>".score_weight24${suffix}.lock"
flock -n 9
resume() {
    until /tmp/ve38/bin/python -u score.py weight24 "$1"; do
        echo "Retrying $1" "$(date -u)"
        sleep 90
    done
    echo "Finished $1" "$(date -u)"
}
resume lcb >>"lcb.weight24${suffix}.log" 2>&1 &
pid=$!
resume score >>"score.weight24${suffix}.log" 2>&1
wait "$pid"
