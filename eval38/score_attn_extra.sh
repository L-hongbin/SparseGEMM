#!/bin/bash
# Keep judging independent of the long-running GPU services.
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec 9>.score_attn_extra.lock
flock -n 9
resume() {
    local phase=$1
    until /tmp/ve38/bin/python -u score.py attn_extra "$phase"; do
        echo "Retrying $phase" "$(date -u)"
        sleep 90
    done
    echo "Finished $phase" "$(date -u)"
}
resume lcb >>lcb.attn_extra.log 2>&1 &
pid=$!
resume score >>score.attn_extra.log 2>&1
wait "$pid"
