// Each 32-bit word holds four FP8 values or four FP4 pairs.
__device__ unsigned group_score(unsigned byte, bool fp4) {
  if (!fp4) return byte & 127;  // Magnitude encoding is monotonic for finite E4M3.
  const unsigned twice_abs[] = {0, 1, 2, 3, 4, 6, 8, 12};
  return twice_abs[byte & 7] + twice_abs[(byte >> 4) & 7];
}

__global__ void init_prune_input(unsigned *dense, size_t groups, bool fp4) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= groups) return;
  unsigned word = 0;
  for (unsigned j = 0; j < 4; ++j) {
    unsigned bits = hash(4 * i + j);
    unsigned value;
    if (fp4) {
      unsigned low = (bits % 7 + 1) | (bits & 8);
      unsigned high = ((bits >> 8) % 7 + 1) | ((bits >> 8) & 8);
      value = low | (high << 4);
    } else {
      // Exactly representable values from 0.25 to 2, with both signs.
      value = (0x28 + 4 * (bits % 7)) | (bits & 128);
    }
    word |= value << (8 * j);
  }
  dense[i] = word;
}

template<bool Fp4>
__global__ void prune_cuda(const unsigned *dense, unsigned *pruned, size_t groups) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= groups) return;
  unsigned word = dense[i], scores[4];
  #pragma unroll
  for (int lane = 0; lane < 4; ++lane)
    scores[lane] = group_score((word >> (8 * lane)) & 255, Fp4) * 4 + (3 - lane);
  unsigned mask = 0;
  #pragma unroll
  for (int lane = 0; lane < 4; ++lane) {
    int rank = 0;
    #pragma unroll
    for (int other = 0; other < 4; ++other) rank += scores[other] > scores[lane];
    if (rank < 2) mask |= 255u << (8 * lane);
  }
  pruned[i] = word & mask;
}

__global__ void check_pruning(const unsigned *dense, const unsigned *pruned, size_t groups,
                              bool fp4, unsigned *errors) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= groups) return;
  unsigned source = dense[i], output = pruned[i];
  unsigned count = 0, scores[4], selected = 0;
  bool preserved = true;
  for (int lane = 0; lane < 4; ++lane) {
    unsigned original = (source >> (8 * lane)) & 255;
    unsigned result = (output >> (8 * lane)) & 255;
    // E4M3 uses exponent/mantissa spacing that is not linear.
    unsigned e = (original >> 3) & 15;
    scores[lane] = fp4 ? group_score(original, true) : ((8 + (original & 7)) << e);
    if (result != 0) {
      ++count;
      preserved &= result == original;
      selected += scores[lane];
    }
  }
  unsigned best = 0;
  for (int a = 0; a < 4; ++a)
    for (int b = a + 1; b < 4; ++b)
      best = max(best, scores[a] + scores[b]);
  if (count != 2 || !preserved || best != selected) atomicAdd(errors, 1);
}

__global__ void unpack_reference(const unsigned char *packed, __nv_bfloat16 *reference,
                                 int count, bool fp4) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  unsigned byte = packed[fp4 ? i / 2 : i];
  float value;
  if (fp4) {
    unsigned nibble = (byte >> (4 * (i % 2))) & 15;
    value = .5f * group_score(nibble, true);
    if (nibble & 8) value = -value;
  } else {
    unsigned magnitude = byte & 127;
    value = magnitude ? ldexpf(1.f + (magnitude & 7) * .125f, int(magnitude >> 3) - 7) : 0.f;
    if (byte & 128) value = -value;
  }
  reference[i] = __float2bfloat16(value);
}

// BF16 encodings below have the same exponent, so mantissas are linear scores.
__global__ void init_prune_bf16(unsigned short *dense, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  unsigned bits = hash(i);
  dense[i] = (0x3f80 + (bits & 127)) | ((bits & 128) << 8);
}

__global__ void prune_cuda_bf16(const ushort4 *dense, ushort4 *pruned, size_t groups) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= groups) return;
  ushort4 word = dense[i];
  unsigned short values[] = {word.x, word.y, word.z, word.w};
  unsigned scores[4];
  #pragma unroll
  for (int lane = 0; lane < 4; ++lane) scores[lane] = (values[lane] & 32767) * 4 + 3 - lane;
  #pragma unroll
  for (int lane = 0; lane < 4; ++lane) {
    int rank = 0;
    #pragma unroll
    for (int other = 0; other < 4; ++other) rank += scores[other] > scores[lane];
    if (rank >= 2) values[lane] = 0;
  }
  pruned[i] = make_ushort4(values[0], values[1], values[2], values[3]);
}

__global__ void check_pruning_bf16(const ushort4 *dense, const ushort4 *pruned,
                                   size_t groups, unsigned *errors) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= groups) return;
  ushort4 source = dense[i], output = pruned[i];
  unsigned short original[] = {source.x, source.y, source.z, source.w};
  unsigned short result[] = {output.x, output.y, output.z, output.w};
  unsigned count = 0, selected = 0, best = 0;
  bool preserved = true;
  for (int a = 0; a < 4; ++a) {
    if (result[a] & 32767) {
      ++count;
      preserved &= result[a] == original[a];
      selected += original[a] & 32767;
    }
    for (int b = a + 1; b < 4; ++b)
      best = max(best, unsigned((original[a] & 32767) + (original[b] & 32767)));
  }
  if (count != 2 || !preserved || best != selected) atomicAdd(errors, 1);
}

struct Preprocess {
  Preprocess(int m, int n, int k, bool fp4, bool bf16, void *pruned, void *scale, cudaStream_t stream)
      : m(m), n(n), k(k), fp4(fp4), bf16(bf16), pruned(pruned), stream(stream),
        groups(size_t(m) * k / (fp4 ? 8 : 4)), blocks((groups + 255) / 256) {
    auto type = bf16 ? CUDA_R_16BF : fp4 ? CUDA_R_4F_E2M1 : CUDA_R_8F_E4M3;
    dense = allocate(input_bytes());
    if (bf16) init_prune_bf16<<<(m*k+255)/256, 256, 0, stream>>>(static_cast<unsigned short *>(dense), m*k);
    else init_prune_input<<<blocks, 256, 0, stream>>>(static_cast<unsigned *>(dense), groups, fp4);
    CHECK(cudaGetLastError());
    CHECK(cusparseLtInit(&handle));
    CHECK(cusparseLtStructuredDescriptorInit(&handle, &a, k, m, k, 16, type,
        CUSPARSE_ORDER_COL, CUSPARSELT_SPARSITY_50_PERCENT));
    CHECK(cusparseLtDenseDescriptorInit(&handle, &b, k, n, k, 16, type, CUSPARSE_ORDER_COL));
    CHECK(cusparseLtDenseDescriptorInit(&handle, &c, m, n, m, 16, CUDA_R_16BF, CUSPARSE_ORDER_COL));
    CHECK(cusparseLtMatmulDescriptorInit(&handle, &op, CUSPARSE_OPERATION_TRANSPOSE,
          CUSPARSE_OPERATION_NON_TRANSPOSE, &a, &b, &c, &c, CUSPARSE_COMPUTE_32F));
    if (fp4) {
      auto mode = CUSPARSELT_MATMUL_MATRIX_SCALE_VEC32_UE4M3;
      CHECK(cusparseLtMatmulDescSetAttribute(&handle, &op, CUSPARSELT_MATMUL_A_SCALE_MODE, &mode, sizeof(mode)));
      CHECK(cusparseLtMatmulDescSetAttribute(&handle, &op, CUSPARSELT_MATMUL_B_SCALE_MODE, &mode, sizeof(mode)));
      CHECK(cusparseLtMatmulDescSetAttribute(&handle, &op, CUSPARSELT_MATMUL_A_SCALE_POINTER, &scale, sizeof(scale)));
      CHECK(cusparseLtMatmulDescSetAttribute(&handle, &op, CUSPARSELT_MATMUL_B_SCALE_POINTER, &scale, sizeof(scale)));
    }
  }

  auto prune() {
    return cusparseLtSpMMAPrune(&handle, &op, dense, pruned, CUSPARSELT_PRUNE_SPMMA_STRIP, stream);
  }

  auto prune_cuda_launch(void *output) {
    if (bf16) prune_cuda_bf16<<<blocks, 256, 0, stream>>>(
        static_cast<ushort4 *>(dense), static_cast<ushort4 *>(output), groups);
    else if (fp4) prune_cuda<true><<<blocks, 256, 0, stream>>>(
        static_cast<unsigned *>(dense), static_cast<unsigned *>(output), groups);
    else prune_cuda<false><<<blocks, 256, 0, stream>>>(
        static_cast<unsigned *>(dense), static_cast<unsigned *>(output), groups);
    return cudaGetLastError();
  }

  void validate(void *output) {
    auto errors = static_cast<unsigned *>(allocate(sizeof(unsigned)));
    CHECK(cudaMemsetAsync(errors, 0, sizeof(unsigned), stream));
    if (bf16) check_pruning_bf16<<<blocks, 256, 0, stream>>>(
        static_cast<ushort4 *>(dense), static_cast<ushort4 *>(output), groups, errors);
    else check_pruning<<<blocks, 256, 0, stream>>>(
        static_cast<unsigned *>(dense), static_cast<unsigned *>(output), groups, fp4, errors);
    CHECK(cudaGetLastError());
    unsigned count;
    CHECK(cudaMemcpyAsync(&count, errors, sizeof(count), cudaMemcpyDeviceToHost, stream));
    CHECK(cudaStreamSynchronize(stream));
    CHECK(cudaFree(errors));
    if (count) {
      fprintf(stderr, "Pruning errors: %u\n", count);
      std::exit(1);
    }
  }

  size_t input_bytes() const { return groups * (bf16 ? sizeof(ushort4) : sizeof(unsigned)); }

  void record(const char *operation, const std::vector<double> &samples, size_t packed_bytes = 0,
              size_t scratch_bytes = 0) const {
    printf("%dx%dx%d,%s,%s,%.9f,%zu,%zu,%zu", m,n,k,bf16 ? "bf16" : fp4 ? "fp4" : "fp8",
           operation, median(samples), input_bytes(), packed_bytes, scratch_bytes);
    for (auto sample : samples) printf(",%.9f", sample);
    puts("");
  }

  int m, n, k;
  bool fp4, bf16;
  void *pruned;
  cudaStream_t stream;
  size_t groups;
  unsigned blocks;
  void *dense;
  cusparseLtHandle_t handle;
  cusparseLtMatDescriptor_t a, b, c;
  cusparseLtMatmulDescriptor_t op;
};
