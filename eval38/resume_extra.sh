#!/bin/bash
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
resume() {
    local task=$1
    until /tmp/ve38/bin/python -u score.py mlp_extra "$task"; do
        date -u
        sleep 90
    done
    echo "Finished $task" "$(date -u)"
}
exec 9>.resume_extra.lock
flock -n 9
resume lcb >> lcb.resume.log 2>&1 &
pid=$!
resume score >> score.resume.log 2>&1
wait "$pid"
python report_mlp_extra.py
