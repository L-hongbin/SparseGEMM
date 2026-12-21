#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <memory>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cusparseLt.h>

#define CHECK(call) do { int status = int(call); if (status) { \
  fprintf(stderr, "%s:%d %s => %d\n", __FILE__, __LINE__, #call, status); \
  std::exit(1); } } while (0)

void *allocate(size_t bytes) {
  void *pointer = nullptr;
  if (bytes) CHECK(cudaMalloc(&pointer, bytes));
  return pointer;
}

__device__ unsigned hash(unsigned x) {
  x ^= x >> 16;
  x *= 0x7feb352d;
  x ^= x >> 15;
  x *= 0x846ca68b;
  return x ^ (x >> 16);
}

__global__ void initialize(unsigned char *packed, __nv_bfloat16 *reference,
                           size_t count, int k, bool fp4, bool structured, unsigned seed) {
  size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  int width = fp4 ? 2 : 1;
  if (index >= count / width) return;
  unsigned byte = 0;
  for (int lane = 0; lane < width; ++lane) {
    size_t element = index * width + lane;
    int group = (element % k) / (4 * width);
    int slot = (element % k) / width % 4;
    unsigned pattern = hash(element / k * 17981u + group) % 6;
    const unsigned masks[] = {3, 5, 9, 6, 10, 12};
    bool keep = !structured || (masks[pattern] & (1u << slot));
    unsigned bits = hash(element + seed);
    bool negative = bits & 1;
    bool large = bits & 2;
    reference[element] = __float2bfloat16(keep ? (negative ? -1.f : 1.f) * (large ? 1.f : .5f) : 0.f);
    if (keep) {
      if (fp4) byte |= ((large ? 2 : 1) | (negative ? 8 : 0)) << (4 * lane);
      else byte = (large ? 0x38 : 0x30) | (negative ? 0x80 : 0);
    }
  }
  packed[index] = byte;
}

__global__ void validate(const __nv_bfloat16 *actual, const __nv_bfloat16 *expected,
                         size_t count, unsigned *errors) {
  size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count && __bfloat162float(actual[index]) != __bfloat162float(expected[index]))
    atomicAdd(errors, 1);
}

template<class Operation>
std::vector<double> measure(cudaStream_t stream, Operation operation, int rounds, int replays = 10) {
  for (int i = 0; i < 5; ++i) CHECK(operation());
  CHECK(cudaStreamSynchronize(stream));
  cudaGraph_t graph;
  cudaGraphExec_t executable;
  CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  constexpr int calls = 10;
  for (int i = 0; i < calls; ++i) CHECK(operation());
  CHECK(cudaStreamEndCapture(stream, &graph));
  CHECK(cudaGraphInstantiate(&executable, graph, 0));
  CHECK(cudaGraphLaunch(executable, stream));
  cudaEvent_t start, end;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&end));
  std::vector<double> samples;
  for (int round = 0; round < rounds; ++round) {
    CHECK(cudaEventRecord(start, stream));
    for (int i = 0; i < replays; ++i) CHECK(cudaGraphLaunch(executable, stream));
    CHECK(cudaEventRecord(end, stream));
    CHECK(cudaEventSynchronize(end));
    float elapsed;
    CHECK(cudaEventElapsedTime(&elapsed, start, end));
    samples.push_back(elapsed / (calls * replays));
  }
  CHECK(cudaEventDestroy(start));
  CHECK(cudaEventDestroy(end));
  CHECK(cudaGraphExecDestroy(executable));
  CHECK(cudaGraphDestroy(graph));
  return samples;
}

double median(std::vector<double> samples) {
  std::sort(samples.begin(), samples.end());
  return (samples[(samples.size() - 1) / 2] + samples[samples.size() / 2]) / 2;
}

#include "preprocess.cuh"

#ifdef ENABLE_CUTLASS
#include "cutlass_sparse.cuh"
#endif

int main(int argc, char **argv) {
  const bool profile_range = argc >= 6 && std::strcmp(argv[5], "dense_profile_range") == 0;
  const bool profile = profile_range || (argc >= 6 && std::strcmp(argv[5], "dense_profile") == 0);
  const bool steady = argc >= 6 && std::strcmp(argv[5], "dense_steady") == 0;
  if (argc != ((profile || steady) ? 7 : 6)) {
    fprintf(stderr, "Usage: benchmark M N K bf16|fp8|fp4 MODE [candidate for dense_profile, dense_profile_range or dense_steady]\n");
    return 2;
  }
  int m = atoi(argv[1]), n = atoi(argv[2]), k = atoi(argv[3]);
  bool bf16 = std::strcmp(argv[4], "bf16") == 0;
  bool fp4 = std::strcmp(argv[4], "fp4") == 0;
  bool prep_cutlass = std::strcmp(argv[5], "cutlass_preprocess") == 0;
  bool preprocess = prep_cutlass || std::strcmp(argv[5], "preprocess") == 0;
  bool cutlass = prep_cutlass || std::strcmp(argv[5], "cutlass") == 0;
  bool sparse = std::strcmp(argv[5], "sparse") == 0;
  bool dense_full = profile || steady || std::strcmp(argv[5], "dense_full") == 0;
  if ((!bf16 && !fp4 && std::strcmp(argv[4], "fp8") != 0) ||
      (!preprocess && !cutlass && !sparse && !dense_full && std::strcmp(argv[5], "dense") != 0)) return 2;
#ifndef ENABLE_CUTLASS
  if (cutlass) return 2;
#endif
  sparse = sparse || cutlass || preprocess;
  if (m <= 0 || n <= 0 || k <= 0 || m % 128 || n % 128 || k % 256) return 2;
  cudaStream_t stream;
  CHECK(cudaStreamCreate(&stream));
  auto input = bf16 ? CUDA_R_16BF : fp4 ? CUDA_R_4F_E2M1 : CUDA_R_8F_E4M3;
  constexpr auto output = CUDA_R_16BF;
  size_t workspace_bytes = 256ull << 20;
  void *workspace = allocate(workspace_bytes);
  auto a = static_cast<unsigned char *>(allocate(bf16 ? 2ull*m*k : size_t(m) * k / (fp4 ? 2 : 1)));
  auto b = static_cast<unsigned char *>(allocate(bf16 ? 2ull*n*k : size_t(n) * k / (fp4 ? 2 : 1)));
  auto ar = static_cast<__nv_bfloat16 *>(allocate(size_t(m) * k * 2));
  auto br = static_cast<__nv_bfloat16 *>(allocate(size_t(n) * k * 2));
  auto c = static_cast<__nv_bfloat16 *>(allocate(size_t(m) * n * 2));
  auto d = static_cast<__nv_bfloat16 *>(allocate(size_t(m) * n * 2));
  auto expected = static_cast<__nv_bfloat16 *>(allocate(size_t(m) * n * 2));
  auto errors = static_cast<unsigned *>(allocate(sizeof(unsigned)));
  CHECK(cudaMemsetAsync(c, 0, size_t(m) * n * 2, stream));
  const size_t a_elements = size_t(m) * k, b_elements = size_t(n) * k;
  const int elements_per_byte = fp4 ? 2 : 1;
  initialize<<<(a_elements / elements_per_byte + 255) / 256, 256, 0, stream>>>(
      a, ar, a_elements, k, fp4, !dense_full, 1703u);
  initialize<<<(b_elements / elements_per_byte + 255) / 256, 256, 0, stream>>>(
      b, br, b_elements, k, fp4, false, 98317u);
  CHECK(cudaGetLastError());
  if (bf16) {
    CHECK(cudaMemcpyAsync(a, ar, 2ull*m*k, cudaMemcpyDeviceToDevice, stream));
    CHECK(cudaMemcpyAsync(b, br, 2ull*n*k, cudaMemcpyDeviceToDevice, stream));
  }
  // Unity UE4M3 scales. Oversize to accommodate both dense and sparse scale layouts.
  size_t scales_bytes = size_t(std::max(m, n)) * k / 16;
  void *scales = fp4 ? allocate(scales_bytes) : nullptr;
  if (fp4) CHECK(cudaMemsetAsync(scales, 0x38, scales_bytes, stream));

  std::unique_ptr<Preprocess> preparation;
  if (preprocess) {
    preparation = std::make_unique<Preprocess>(m, n, k, fp4, bf16, a, scales, stream);
    CHECK(preparation->prune());
    preparation->validate(a);
    if (bf16) CHECK(cudaMemcpyAsync(ar, a, 2ull*m*k, cudaMemcpyDeviceToDevice, stream));
    else unpack_reference<<<(m*k+255)/256,256,0,stream>>>(a, ar, m*k, fp4);
    CHECK(cudaGetLastError());
  }
  cublasHandle_t blas;
  CHECK(cublasCreate(&blas));
  CHECK(cublasSetStream(blas, stream));
  float alpha = 1, beta = 0;
  CHECK(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, ar, output, k,
                     br, output, k, &beta, expected, output, m, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  auto correct = [&] {
    CHECK(cudaMemsetAsync(errors, 0, sizeof(unsigned), stream));
    size_t output_elements = size_t(m) * n;
    validate<<<(output_elements+255)/256,256,0,stream>>>(d, expected, output_elements, errors);
    CHECK(cudaGetLastError());
    unsigned mismatches;
    CHECK(cudaMemcpyAsync(&mismatches, errors, sizeof(unsigned), cudaMemcpyDeviceToHost, stream));
    CHECK(cudaStreamSynchronize(stream));
    return mismatches;
  };

  std::vector<double> samples;
  int winner = -1, candidates = 0, sparse_version = 0;
  if (!sparse) {
    cublasLtHandle_t lt;
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t al, bl, cl;
    cublasLtMatmulPreference_t preference;
    CHECK(cublasLtCreate(&lt));
    CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t transpose = CUBLAS_OP_T;
    CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose)));
    CHECK(cublasLtMatrixLayoutCreate(&al, input, k, m, k));
    CHECK(cublasLtMatrixLayoutCreate(&bl, input, k, n, k));
    CHECK(cublasLtMatrixLayoutCreate(&cl, output, m, n, m));
    if (fp4) {
      auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
      CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)));
      CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)));
      CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scales, sizeof(scales)));
      CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scales, sizeof(scales)));
    }
    CHECK(cublasLtMatmulPreferenceCreate(&preference));
    CHECK(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &workspace_bytes, sizeof(workspace_bytes)));
    cublasLtMatmulHeuristicResult_t options[32];
    CHECK(cublasLtMatmulAlgoGetHeuristic(lt, op, al, bl, cl, cl, preference, 32, options, &candidates));
    auto run = [&](int i) {
      return cublasLtMatmul(lt, op, &alpha, a, al, b, bl, &beta, c, cl, d, cl,
                            &options[i].algo, workspace, workspace_bytes, stream);
    };
    if (profile || steady) {
      char *end = nullptr;
      long index = std::strtol(argv[6], &end, 10);
      if (end == argv[6] || *end || index < 0 || index >= candidates ||
          options[index].state != CUBLAS_STATUS_SUCCESS) return 2;
      winner = int(index);
      CHECK(run(winner));
      if (correct()) return 1;
      auto gemm = [&] { return run(winner); };
      double ms = median(measure(stream, gemm, 3, 2));
      int replays = std::max(1, int(1000 / (10 * ms)));
      measure(stream, gemm, 8, replays);
      if (profile) {
        CHECK(cudaProfilerStart());
        const int calls = profile_range ? 32 : 1;
        for (int i = 0; i < calls; ++i) CHECK(gemm());
        CHECK(cudaStreamSynchronize(stream));
        CHECK(cudaProfilerStop());
        return correct() != 0;
      }
      puts("steady_begin");
      fflush(stdout);
      samples = measure(stream, gemm, 10, replays);
      puts("steady_end");
      fflush(stdout);
    } else {
      // Shortlist dense_full candidates with ten GEMMs per round.
      // The winning configuration always gets the full five 100-GEMM rounds.
      const int replays = dense_full ? 1 : 10;
      double best = 1e20;
      for (int i = 0; i < candidates; ++i) {
        if (options[i].state != CUBLAS_STATUS_SUCCESS || run(i) != CUBLAS_STATUS_SUCCESS || correct()) continue;
        double time = median(measure(stream, [&] { return run(i); }, 3, replays));
        if (time < best) { best = time; winner = i; }
      }
      if (winner < 0) { fprintf(stderr, "No valid dense candidate (%d returned)\n", candidates); return 1; }
      samples = measure(stream, [&] { return run(winner); }, 5);
    }
#ifdef ENABLE_CUTLASS
  } else if (cutlass) {
    samples = bf16 ? measure_cutlass<16>(m, n, k, a, b, scales, c, d, alpha, beta, stream, correct, preparation.get())
                  : fp4 ? measure_cutlass<4>(m, n, k, a, b, scales, c, d, alpha, beta, stream, correct, preparation.get())
                  : measure_cutlass<8>(m, n, k, a, b, scales, c, d, alpha, beta, stream, correct, preparation.get());
#endif
  } else {
    cusparseLtHandle_t lt;
    cusparseLtMatDescriptor_t al, bl, cl;
    cusparseLtMatmulDescriptor_t op;
    cusparseLtMatmulAlgSelection_t algo;
    cusparseLtMatmulPlan_t plan;
    CHECK(cusparseLtInit(&lt));
    CHECK(cusparseLtGetVersion(&lt, &sparse_version));
    CHECK(cusparseLtStructuredDescriptorInit(&lt, &al, k, m, k, 16, input,
                                              CUSPARSE_ORDER_COL, CUSPARSELT_SPARSITY_50_PERCENT));
    CHECK(cusparseLtDenseDescriptorInit(&lt, &bl, k, n, k, 16, input, CUSPARSE_ORDER_COL));
    CHECK(cusparseLtDenseDescriptorInit(&lt, &cl, m, n, m, 16, output, CUSPARSE_ORDER_COL));
    CHECK(cusparseLtMatmulDescriptorInit(&lt, &op, CUSPARSE_OPERATION_TRANSPOSE,
          CUSPARSE_OPERATION_NON_TRANSPOSE, &al, &bl, &cl, &cl, CUSPARSE_COMPUTE_32F));
    if (fp4) {
      auto mode = CUSPARSELT_MATMUL_MATRIX_SCALE_VEC32_UE4M3;
      CHECK(cusparseLtMatmulDescSetAttribute(&lt, &op, CUSPARSELT_MATMUL_A_SCALE_MODE, &mode, sizeof(mode)));
      CHECK(cusparseLtMatmulDescSetAttribute(&lt, &op, CUSPARSELT_MATMUL_B_SCALE_MODE, &mode, sizeof(mode)));
      CHECK(cusparseLtMatmulDescSetAttribute(&lt, &op, CUSPARSELT_MATMUL_A_SCALE_POINTER, &scales, sizeof(scales)));
      CHECK(cusparseLtMatmulDescSetAttribute(&lt, &op, CUSPARSELT_MATMUL_B_SCALE_POINTER, &scales, sizeof(scales)));
    }
    CHECK(cusparseLtMatmulAlgSelectionInit(&lt, &algo, &op, CUSPARSELT_MATMUL_ALG_DEFAULT));
    CHECK(cusparseLtMatmulPlanInit(&lt, &plan, &op, &algo));
    CHECK(cusparseLtSpMMAPruneCheck(&lt, &op, a, reinterpret_cast<int *>(errors), stream));
    unsigned invalid;
    CHECK(cudaMemcpyAsync(&invalid, errors, sizeof(unsigned), cudaMemcpyDeviceToHost, stream));
    CHECK(cudaStreamSynchronize(stream));
    if (invalid) { fprintf(stderr, "Input violates sparse structure\n"); return 1; }
    size_t packed_bytes, scratch_bytes;
    CHECK(cusparseLtSpMMACompressedSize(&lt, &plan, &packed_bytes, &scratch_bytes));
    void *packed = allocate(packed_bytes), *scratch = allocate(scratch_bytes);
    CHECK(cusparseLtSpMMACompress(&lt, &plan, a, packed, scratch, stream));
    size_t required;
    CHECK(cusparseLtMatmulGetWorkspace(&lt, &plan, &required));
    if (required > workspace_bytes) return 1;
    auto run = [&] {
      return cusparseLtMatmul(&lt, &plan, &alpha, packed, b, &beta, c, d, workspace, &stream, 1);
    };
    CHECK(run());
    if (auto count = correct()) { fprintf(stderr, "Default sparse mismatches: %u\n", count); return 1; }
    if (preparation) {
      void *custom = allocate(preparation->input_bytes());
      auto cuda_rounds = measure(stream, [&] { return preparation->prune_cuda_launch(custom); }, 5);
      preparation->validate(custom);
      preparation->record("cuda_strip", cuda_rounds);
      auto strip = [&] { return preparation->prune(); };
      auto compress = [&] { return cusparseLtSpMMACompress(&lt, &plan, a, packed, scratch, stream); };
      preparation->record("cusparselt_strip", measure(stream, strip, 5));
      preparation->record("cusparselt_compress", measure(stream, compress, 5), packed_bytes, scratch_bytes);
      preparation->record("cusparselt_strip_compress", measure(stream, [&] {
        CHECK(strip());
        return compress();
      }, 5), packed_bytes, scratch_bytes);
      preparation->validate(a);
      CHECK(run());
      return correct() != 0;
    }
    auto baseline = measure(stream, run, 3);
    CHECK(cusparseLtMatmulSearch(&lt, &plan, &alpha, packed, b, &beta, c, d, workspace, &stream, 1));
    CHECK(cusparseLtMatmulGetWorkspace(&lt, &plan, &required));
    if (required > workspace_bytes) return 1;
    CHECK(cusparseLtMatmulAlgGetAttribute(&lt, &algo, CUSPARSELT_MATMUL_ALG_CONFIG_ID, &winner, sizeof(winner)));
    CHECK(run());
    if (auto count = correct()) { fprintf(stderr, "Searched sparse mismatches: %u\n", count); return 1; }
    auto searched = measure(stream, run, 3);
    if (median(baseline) < median(searched)) {
      CHECK(cusparseLtMatmulPlanDestroy(&plan));
      CHECK(cusparseLtMatmulAlgSelectionInit(&lt, &algo, &op, CUSPARSELT_MATMUL_ALG_DEFAULT));
      CHECK(cusparseLtMatmulPlanInit(&lt, &plan, &op, &algo));
      winner = -1;
    }
    samples = measure(stream, run, 5);
  }
  unsigned mismatches = correct();
  if (preparation) return mismatches != 0;
  double ms = median(samples);
  double peta = 2.0 * m * n * k / ms / 1e12;
  double peak = (bf16 ? 2.25 : fp4 ? 9.0 : 4.5) * (sparse ? 2.0 : 1.0);
  printf("%dx%dx%d,%s,%s,%.9f,%.6f,%.6f,%d,%d,%u,%zu,%d",
         m, n, k, argv[4], argv[5], ms, peta, 100*peta/peak, winner, candidates,
         mismatches, cublasLtGetVersion(), sparse_version);
  for (auto sample : samples) printf(",%.9f", sample);
  puts("");
  return mismatches != 0;
}
