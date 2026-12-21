// SM100a single cooperative launch. Pack each activation once, then reuse
// it for all N tiles of the sparse down projection.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>

namespace q38 {
using namespace cute;
using namespace cutlass;
using Row = layout::RowMajor;
using Col = layout::ColumnMajor;
using Arch = arch::Sm100;
// Each translation unit contains one specialization, including one global kernel.
#ifndef Q38_DUAL_SM
#define Q38_DUAL_SM 0
#endif
#ifndef Q38_SPLIT_K
#define Q38_SPLIT_K 1
#endif
#ifndef Q38_DYNAMIC_GRID
#define Q38_DYNAMIC_GRID 0
#endif
static_assert(Q38_SPLIT_K == 1 || (Q38_SPLIT_K == 2 && !Q38_DUAL_SM && BITS != 16));
using Output = std::conditional_t<Q38_SPLIT_K == 2, float, bfloat16_t>;
using Problem = Shape<int, int, int, int>;
constexpr int SMs = Q38_DUAL_SM ? 2 : 1;
using Cluster = Shape<Int<SMs>, _1, _1>;
constexpr int K = 17408, N = 5120;
#if BITS == 16
using Op = arch::OpClassSparseTensorOp;
using Input = bfloat16_t;
using Epi = std::conditional_t<Q38_DUAL_SM, epilogue::TmaWarpSpecialized2Sm,
                               epilogue::TmaWarpSpecialized1Sm>;
using Schedule = std::conditional_t<Q38_DUAL_SM, gemm::KernelSparseTmaWarpSpecialized2SmSm100,
                                    gemm::KernelSparseTmaWarpSpecialized1SmSm100>;
#else
using Op = arch::OpClassBlockScaledSparseTensorOp;
#if BITS == 4
using Input = nv_float4_t<float_e2m1_t>;
using Epi = std::conditional_t<Q38_DUAL_SM, epilogue::TmaWarpSpecialized2SmNvf4,
                               epilogue::TmaWarpSpecialized1SmNvf4>;
using Schedule = std::conditional_t<Q38_DUAL_SM, gemm::KernelSparseTmaWarpSpecialized2SmNvf4Sm100,
                                    gemm::KernelSparseTmaWarpSpecialized1SmNvf4Sm100>;
#else
using Input = mx_float8_t<float_e4m3_t>;
using Epi = std::conditional_t<Q38_DUAL_SM, epilogue::TmaWarpSpecialized2SmMxf8f6f4,
                               epilogue::TmaWarpSpecialized1SmMxf8f6f4>;
using Schedule =
    std::conditional_t<Q38_DUAL_SM, gemm::KernelSparseTmaWarpSpecialized2SmMxf8f6f4Sm100,
                       gemm::KernelSparseTmaWarpSpecialized1SmMxf8f6f4Sm100>;
#endif
#endif
// BF16 uses 107 CTAs for N=5120 at decode. At 129..256 rows, two
// SMs share a 96-column tile. Both shapes have a partial final N tile.
#ifndef Q38_CLUSTER_N
#define Q38_CLUSTER_N 256
#endif
constexpr int TILE_N = Q38_DUAL_SM ? Q38_CLUSTER_N : (BITS == 16 ? 48 : 128);
constexpr int N_TILES = (N + TILE_N - 1) / TILE_N;
static_assert(BITS == 4 || BITS == 8 || BITS == 16);
static_assert(TILE_N % 16 == 0 && (BITS == 16 || N % TILE_N == 0));
using EpiTile = std::conditional_t<TILE_N == 48 || TILE_N == 192, Shape<_128, _16>,
                                   epilogue::collective::EpilogueTileAuto>;
using DownTile = Shape<Int<SMs * 128>, Int<TILE_N>, Int<2048 / BITS>>;
using Epilogue =
    typename epilogue::collective::CollectiveBuilder<Arch, Op, DownTile, Cluster, EpiTile, float,
                                                     float, void, Row, 8, Output, Row,
                                                     16 / sizeof(Output), Epi>::CollectiveOp;
using Mainloop = typename gemm::collective::CollectiveBuilder<
    Arch, Op, Input, Row, 256 / BITS, Input, Col, 128 / BITS, float, DownTile, Cluster,
    gemm::collective::StageCountAutoCarveoutEpi<Epilogue>, Schedule>::CollectiveOp;
using Kernel =
    gemm::kernel::GemmUniversal<Problem, Mainloop, Epilogue, gemm::StaticPersistentScheduler>;
using Config = Mainloop::SparseConfig;

struct Pack {
  const __nv_bfloat16* x;
  uint8_t *a, *e, *sa;
  const float* global;
  int rows, padded;
#if Q38_SPLIT_K == 2
  float* partials;
  __nv_bfloat16* result;
#endif
};
struct alignas(16) Vec {
  __nv_bfloat16 v[8];
};

__device__ __forceinline__ float ratio(float a, float b) {
  float y;
  asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}

// Stable top two in ascending column order, including equal magnitudes.
__device__ __forceinline__ unsigned select2(float a, float b, float c, float d) {
  // A pair wins outright if its smaller score beats the other maximum.
  // The left pair also wins ties. Otherwise take one winner from each.
  bool left = fminf(a, b) >= fmaxf(c, d);
  bool right = fminf(c, d) > fmaxf(a, b);
  return left ? 4u : right ? 14u : ((a >= b ? 0u : 1u) | (c >= d ? 8u : 12u));
}
__device__ __forceinline__ float pick(float a, float b, float c, float d, unsigned i) {
  return i < 2 ? (i ? b : a) : (i == 2 ? c : d);
}
__device__ __forceinline__ int scale_offset(int r, int c, int width) {
  return (r / 128) * width * 128 + (c / 4) * 512 + (r % 32) * 16 + ((r / 32) % 4) * 4 + c % 4;
}

__device__ __forceinline__ void compress(Pack p) {
  constexpr int W = K / 8;
  int id = blockIdx.x * blockDim.x + threadIdx.x;
  // Split-K partitions are logically separate matrices, without padding A.
  int m = Q38_SPLIT_K == 2 ? p.rows : max(p.rows, 8);
  int stride = blockDim.x * gridDim.x;
  auto src = reinterpret_cast<const Vec*>(p.x);
  // M < 8 uses a non-degenerate TMA layout. Duplicate the final input
  // row only in the discarded output rows of the single-SM path.
  auto read = [&](int i, Vec& g, Vec& u) {
    int r = unsigned(i) / W;
    int addr = i + (2 * min(r, p.rows - 1) - r) * W;
    g = src[addr];
    u = src[addr + W];
  };
  // Quantized packing overlaps the next global loads with current math.
  // BF16 needs the registers for more resident packing warps.
  constexpr bool pipeline = BITS != 16;
  Vec gate, up;
  if (pipeline && id < m * W) read(id, gate, up);
  for (int i = id; i < m * W; i += stride) {
    int r = unsigned(i) / W, c = unsigned(i) % W;
    constexpr int partition = W / Q38_SPLIT_K;
    int part = c / partition, local = c % partition;
    int index = (part * p.rows + r) * partition + local;
    Vec g, u;
    if constexpr (pipeline) {
      g = gate;
      u = up;
      if (i + stride < m * W) read(i + stride, gate, up);
    } else {
      read(i, g, u);
    }
    float z[8], v[4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float a = float(g.v[j]), t;
      // A subnormal exponential rounds away when adding 1.f below.
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(t) : "f"(-a * 1.4426950408889634f));
      z[j] = float(__float2bfloat16_rn((a * ratio(1.f, 1.f + t)) * float(u.v[j])));
    }
    unsigned meta = 0;
    constexpr int pair = BITS == 4 ? 2 : 1;
#pragma unroll
    for (int j = 0; j < 2 / pair; ++j) {
      float* q = z + j * 4 * pair;
      float s[4];
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        if constexpr (pair == 1)
          s[l] = fabsf(q[l]);
        else
          s[l] = q[2 * l] * q[2 * l] + q[2 * l + 1] * q[2 * l + 1];
      }
      unsigned idx = select2(s[0], s[1], s[2], s[3]);
      meta |= idx << (4 * j);
#pragma unroll
      for (int l = 0; l < 2 * pair; ++l) {
        float* f = q + (l % pair);
        v[j * 2 * pair + l] =
            pick(f[0], f[pair], f[2 * pair], f[3 * pair], (idx >> (2 * (l / pair))) & 3);
      }
    }
    // E is K-tile major. BF16 also exchanges row bit 3 and byte bit 1.
    int col = c / pair;
    int offset = (col / 16) * p.padded * 16 + r * 16 + col % 16;
    if constexpr (BITS == 16) {
      offset += ((col & 2) << 6) - (col & 2) + ((r & 8) >> 2) - (r & 8) * 16;
      p.e[offset] = meta;
      union {
        uint2 words;
        unsigned short h[4];
      } val;
#pragma unroll
      for (int j = 0; j < 4; ++j) val.h[j] = __bfloat16_as_ushort(__float2bfloat16_rn(v[j]));
      reinterpret_cast<uint2*>(p.a)[index] = val.words;
    } else {
      constexpr int scale_width = K / (8 * BITS * Q38_SPLIT_K);
      auto scales = p.sa + part * p.padded * scale_width;
      float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
      for (int d = 1; d < (BITS == 4 ? 4 : 16); d *= 2)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, d));
      if constexpr (BITS == 8) {
        p.e[offset] = meta;
        // Duplicate each K128 power-of-two scale for the two K64 groups.
        int exp = (__float_as_int(fmaxf(mx, 1.e-10f) * (1.f / 448.f)) + 0x7fffff) >> 23;
        if (!(c & 15))
          *reinterpret_cast<unsigned short*>(scales + scale_offset(r, local / 8, scale_width)) =
              exp * 257;
        float inv = __int_as_float((254 - exp) << 23);
        float4 vals = {v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv};
        reinterpret_cast<unsigned*>(p.a)[index] = __nv_fp8x4_e4m3(vals).__x;
      } else {
        unsigned other = __shfl_xor_sync(0xffffffff, meta, 1);
        if (!(c & 1)) p.e[offset] = meta | (other << 4);
        float global = *p.global;
        __nv_fp8_e4m3 sf(fminf(448.f, fmaxf(mx * global * (1.f / 6.f), 0.001953125f)));
        if (!(c & 3)) scales[scale_offset(r, local / 4, scale_width)] = sf.__x;
        float inv = ratio(global, float(sf));
        unsigned short out;
        asm("{ .reg .b8 a,b; cvt.rn.satfinite.e2m1x2.f32 a,%2,%1;"
            "cvt.rn.satfinite.e2m1x2.f32 b,%4,%3; mov.b16 %0, {a,b}; }"
            : "=h"(out)
            : "f"(v[0] * inv), "f"(v[1] * inv), "f"(v[2] * inv), "f"(v[3] * inv));
        reinterpret_cast<unsigned short*>(p.a)[index] = out;
      }
    }
  }
}

constexpr int Threads =
    Q38_SPLIT_K == 2 ? Kernel::MaxThreadsPerBlock :
    (BITS == 16 ? 1024 : (Q38_DUAL_SM ? 640 : 512));
__global__ __launch_bounds__(Threads) void fused_down(const __grid_constant__ Kernel::Params params,
                                                      Pack p) {
  extern __shared__ __align__(128) char smem[];
  compress(p);
  // TMA reads the packed buffers via the async proxy on all SMs.
  asm volatile("fence.proxy.async.global;" ::: "memory");
  cooperative_groups::this_grid().sync();
  int tiles = ((p.padded / 128 + SMs - 1) / SMs) * SMs * N_TILES * Q38_SPLIT_K;
#if Q38_SPLIT_K == 2
  // All warps participate in the second barrier, including idle CTAs.
  if (blockIdx.x < tiles) Kernel{}(params, smem);
  asm volatile("fence.proxy.async.global;" ::: "memory");
  cooperative_groups::this_grid().sync();
  int count = p.rows * N;
  auto partial = reinterpret_cast<const float4*>(p.partials);
  auto y = reinterpret_cast<__nv_bfloat162*>(p.result);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count / 4; i += blockDim.x * gridDim.x) {
    float4 a = partial[i], b = partial[i + count / 4];
    y[2 * i] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
    y[2 * i + 1] = __floats2bfloat162_rn(a.z + b.z, a.w + b.w);
  }
#else
  // Extra packing warps exit before the first mainloop barrier.
  static_assert(Kernel::MaxThreadsPerBlock <= Threads);
  if (threadIdx.x >= Kernel::MaxThreadsPerBlock || blockIdx.x >= tiles) return;
  Kernel{}(params, smem);
#endif
}
}  // namespace q38
using namespace q38;

extern "C" int q38_fused_launch(int rows, int sm_count, int device, const __nv_bfloat16* x, void* a,
                                void* b, void* e, void* sa, void* sb, float* alpha, float* global,
                                __nv_bfloat16* result, float* partials, cudaStream_t stream) {
#if Q38_SPLIT_K == 2
  Output* d = partials;
  if (rows > 128 || !partials) return -2;
#else
  Output* d = reinterpret_cast<Output*>(result);
#endif
  int padded = (rows + 127) / 128 * 128;
  // Avoid the degenerate single-row TMA layout. Caller reserves at least 8 rows.
  int m = Q38_SPLIT_K == 1 && rows < 8 ? 8 : rows;
  Problem shape{m, N, K / Q38_SPLIT_K, Q38_SPLIT_K};
  auto stride_b = make_cute_packed_stride(Kernel::StrideB{}, {N, K, 1});
  // Slices of each weight row share the full stride. Only scales are reordered.
  if constexpr (Q38_SPLIT_K == 2) get<2>(stride_b) = K / 2;
  auto stride_c = make_cute_packed_stride(Kernel::StrideC{}, {m, N, Q38_SPLIT_K});
  auto stride_d = make_cute_packed_stride(Kernel::StrideD{}, {m, N, Q38_SPLIT_K});
  KernelHardwareInfo hw{};
  hw.device_id = device;
  hw.sm_count = sm_count;
  Kernel::Arguments args{
      Q38_SPLIT_K == 1 ? gemm::GemmUniversalMode::kGemm : gemm::GemmUniversalMode::kBatched,
      shape,
      {},
      {{1.f, 0.f}, nullptr, stride_c, d, stride_d},
      hw};
  args.epilogue.thread.alpha_ptr = alpha;
#if BITS != 16
  using ScaleConfig = Mainloop::Sm1xxBlkScaledConfig;
  using Scale = Input::ScaleFactorType;
#endif
  args.mainloop = {
    static_cast<Mainloop::ArrayElementA*>(a),
    Config::fill_layoutA(shape),
    static_cast<Mainloop::ArrayElementB*>(b),
    stride_b,
    static_cast<Mainloop::ElementE*>(e),
    Config::fill_layoutE(shape),
#if BITS != 16
    static_cast<Scale*>(sa),
    ScaleConfig::tile_atom_to_shape_SFA(shape),
    static_cast<Scale*>(sb),
    ScaleConfig::tile_atom_to_shape_SFB(shape)
#endif
  };
  if (!Kernel::can_implement(args) || Kernel::get_workspace_size(args)) return -1;
  auto params = Kernel::to_underlying_arguments(args, nullptr);
  Pack pack {
    x, (uint8_t*)a, (uint8_t*)e, (uint8_t*)sa, global, rows, padded,
#if Q38_SPLIT_K == 2
        partials, result
#endif
  };
  constexpr int size = Kernel::SharedStorageSize;
  auto err = cudaFuncSetAttribute(fused_down, cudaFuncAttributeMaxDynamicSharedMemorySize, size);
  if (err != cudaSuccess) return err;
#if Q38_DUAL_SM
  cudaLaunchConfig_t cfg{};
  cudaLaunchAttribute attrs[2]{};
  attrs[0].id = cudaLaunchAttributeCooperative;
  attrs[0].val.cooperative = 1;
  attrs[1].id = cudaLaunchAttributeClusterDimension;
  attrs[1].val.clusterDim = {2, 1, 1};
  cfg.attrs = attrs;
  cfg.numAttrs = 2;
  cfg.gridDim = dim3(sm_count / 2 * 2);
  cfg.blockDim = dim3(Threads);
  cfg.dynamicSmemBytes = size;
  cfg.stream = stream;
  int clusters = 0;
  err = cudaOccupancyMaxActiveClusters(&clusters, fused_down, &cfg);
  if (err != cudaSuccess) return err;
  if (clusters < 1) return -3;
  cfg.gridDim = dim3(2 * clusters);
  return cudaLaunchKernelEx(&cfg, fused_down, params, pack);
#else
  void* argv[] = {&params, &pack};
  int threads = Threads;
#if BITS == 16
  // Balance the packing passes across SMs, rounding to whole warps.
  // CUTLASS still needs its full warp set even for a single row.
  int work = (m * (K / 8) + sm_count - 1) / sm_count;
  int passes = (work + Threads - 1) / Threads;
  int warps = (work + passes * 32 - 1) / (passes * 32);
  threads = max(int(Kernel::MaxThreadsPerBlock), warps * 32);
#endif
  int grid = sm_count;
#if Q38_DYNAMIC_GRID
  // At small M only a subset of CTAs owns output tiles. Keep enough CTAs to
  // cover packing while avoiding idle barrier participants.
  int tiles = ((padded / 128 + SMs - 1) / SMs) * SMs * N_TILES * Q38_SPLIT_K;
  int pack_work = m * (K / (8 * Q38_SPLIT_K));
  int pack_ctas = (pack_work + 4095) / 4096;
  grid = min(sm_count, max(tiles, pack_ctas));
#endif
  return cudaLaunchCooperativeKernel((void*)fused_down, dim3(grid), dim3(threads), argv, size,
                                     stream);
#endif
}
