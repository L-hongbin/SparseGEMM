#!/bin/bash
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for w in bf16 fp8 nvfp4;do
    (
        export Q38_WEIGHT_KIND="$w"
        while ! python -c 'from weight24 import SUFFIX; import json; d=json.load(open(f"summary_weight24{SUFFIX}.json")); assert len(d)==6 and all("score" in r for r in d.values())' 2>/dev/null;do sleep 120;done
        /tmp/ve38/bin/python -u audit_weight24.py > "audit_weight24_$w.log" 2>&1
    ) &
done
wait
