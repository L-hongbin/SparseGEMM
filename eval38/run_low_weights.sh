#!/bin/bash
# GPU 5 is reserved for the verification and throughput runs.
set -u
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=4
exec 9>.weight24_low_verify.lock
flock -n 9 || exit 1
until [[ -f ../../model/Qwen3.8-27B-NVFP4-MLP-SparseGPT-pair4of8/sparse_mlp.json ]];do sleep 15;done
until [[ -f ../weight_sparse/checks_fp8.json ]];do sleep 10;done
for k in fp8 nvfp4;do
    export Q38_WEIGHT_KIND="$k"
    if [[ ! -f ../weight_sparse/checks_${k}_split2_acc.json ]];then
        (cd .. && /opt/sglang/bin/python -u -m weight_sparse.check_low "$k" --optimized > weight_sparse/check_${k}_split2_acc.log 2>&1) || continue
    fi
    if [[ ! -f ../weight_sparse/performance_${k}_split2_acc.json ]];then
        /opt/sglang/bin/python -u perf_weight24.py >> ../weight_sparse/perf_${k}_split2_acc.log 2>&1 || echo "$k performance/trace check failed"
    fi
done
for k in fp8 nvfp4; do
    export Q38_WEIGHT_KIND="$k"
    /opt/sglang/bin/python -u check_weight24_model.py >> ../weight_sparse/diag_${k}.log 2>&1 || echo "$k model diagnostic failed"
done
