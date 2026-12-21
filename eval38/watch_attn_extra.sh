#!/bin/bash
set -eu
cd "$(dirname "$0")"
exec 9>.report_attn_extra.lock
flock -n 9
export CUDA_VISIBLE_DEVICES=""
while true; do
    if report=$(/opt/sglang/bin/python report_attn_extra.py --write); then
        printf '%s\n' "$report"
        if [[ "$report" == *"All scores and performance measurements complete"* ]]; then
            break
        fi
    else
        date -u
    fi
    sleep 120
done
