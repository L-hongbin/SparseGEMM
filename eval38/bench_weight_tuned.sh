#!/bin/bash
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=4
for w in fp8 nvfp4; do
    until [[ -s ../weight_sparse/checks_tuned_${w}.json ]]; do sleep 5; done
done
(cd ..; /opt/sglang/bin/python -u -m weight_sparse.bench_bf16 >weight_sparse/bench_bf16.log 2>&1) || echo "Check BF16 search"
for w in fp8 nvfp4; do
    export Q38_WEIGHT_KIND="$w" Q38_WEIGHT_IMPL=split2_acc
    /opt/sglang/bin/python -u perf_weight24.py >> ../weight_sparse/perf_${w}_split2_acc.log 2>&1 || echo "Check $w throughput"
done
