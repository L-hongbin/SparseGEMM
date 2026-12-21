#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

: "${CUSPARSELT_ROOT:?Set CUSPARSELT_ROOT to the cuSPARSELt 0.10.0 include/lib prefix}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
output="${1:-results.csv}"
binary=$(mktemp)
trap 'rm -f -- "$binary"' EXIT

build_flags=(-std=c++17)
modes=(dense sparse)
if [[ -n ${CUTLASS_ROOT:-} ]]; then
  build_flags=(-std=c++20 --expt-relaxed-constexpr -DENABLE_CUTLASS
    -I"$CUTLASS_ROOT/include" -I"$CUTLASS_ROOT/tools/util/include")
  modes=(cutlass)
  output="${1:-cutlass_results.csv}"
fi

header='shape,precision,mode,median_ms,effective_pflops,mfu_pct,candidate_or_config_id,dense_candidates_returned,mismatches,cublaslt_version,cusparselt_version,round1_ms,round2_ms,round3_ms,round4_ms,round5_ms'
if [[ ${2:-} == gemm && -n ${CUTLASS_ROOT:-} ]]; then
  modes=(dense sparse cutlass)
fi
if [[ ${2:-} == dense_full || ${2:-} == sparse ]]; then
  modes=("$2")
  output="${1:-$2.csv}"
fi
if [[ ${2:-} == preprocess ]]; then
  modes=(preprocess)
  if [[ -n ${CUTLASS_ROOT:-} ]]; then
    modes=(preprocess cutlass_preprocess)
  fi
  output="${1:-preprocess_results.csv}"
  header='shape,precision,mode,median_ms,input_bytes,packed_bytes,scratch_bytes,round1_ms,round2_ms,round3_ms,round4_ms,round5_ms'
fi

nvcc -O3 "${build_flags[@]}" -arch=sm_100a -I"$CUSPARSELT_ROOT/include" benchmark.cu \
  -L"$CUSPARSELT_ROOT/lib" -Xlinker -rpath -Xlinker "$CUSPARSELT_ROOT/lib" \
  -lcublas -lcublasLt -l:libcusparseLt.so.0 -o "$binary"

shapes=('4096 4096 4096' '8192 8192 8192' '16384 16384 16384' '5120 4096 16384')
if (( $# > 2 )); then
  shapes=("${@:3}")
fi

{
  printf '%s\n' "$header"
  read -r -a precisions <<< "${BENCHMARK_PRECISIONS:-fp8 fp4}"
  for shape in "${shapes[@]}"; do
    read -r m n k <<< "$shape"
    for precision in "${precisions[@]}"; do
      for mode in "${modes[@]}"; do
        "$binary" "$m" "$n" "$k" "$precision" "$mode"
      done
    done
  done
} | tee "$output"
