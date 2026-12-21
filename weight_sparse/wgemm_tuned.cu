// SM100a structured sparse A, dense B, BF16 output. No PyTorch ABI dependency.
#include <cuda_runtime.h>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>

using namespace cute;
using namespace cutlass;
using Row = layout::RowMajor;
using Col = layout::ColumnMajor;
using Arch = arch::Sm100;
using Output = bfloat16_t;
using Problem = Shape<int,int,int,int>;
using Cluster = Shape<_1,_1,_1>;
using Op = arch::OpClassBlockScaledSparseTensorOp;
#if BITS == 4
using Input = nv_float4_t<float_e2m1_t>;
using Epi = epilogue::TmaWarpSpecialized1SmNvf4;
using Schedule = gemm::KernelSparseTmaWarpSpecialized1SmNvf4Sm100;
#else
using Input = mx_float8_t<float_e4m3_t>;
using Epi = epilogue::TmaWarpSpecialized1SmMxf8f6f4;
using Schedule = gemm::KernelSparseTmaWarpSpecialized1SmMxf8f6f4Sm100;
#endif
using WeightTile = Shape<_128,Int<TILE_N>,Int<2048/BITS>>;
using Epilogue = typename epilogue::collective::CollectiveBuilder<
    Arch, Op, WeightTile, Cluster, epilogue::collective::EpilogueTileAuto,
    float,float,void,Col,8,Output,Col,8,Epi>::CollectiveOp;
using Mainloop = typename gemm::collective::CollectiveBuilder<
    Arch, Op, Input, Row, 256/BITS, Input, Col, 128/BITS,float,WeightTile,Cluster,
    gemm::collective::StageCountAutoCarveoutEpi<Epilogue>,Schedule>::CollectiveOp;
using WeightKernel = gemm::kernel::GemmUniversal<Problem, Mainloop, Epilogue, void>;
using Gemm = gemm::device::GemmUniversalAdapter<WeightKernel>;
using Config = Mainloop::SparseConfig;
using ScaleConfig = Mainloop::Sm1xxBlkScaledConfig;
using Scale = Input::ScaleFactorType;
static_assert(Mainloop::SFVecSize == (BITS == 4 ? 32 : 64));

extern "C" int64_t wgemm(int m, int n, int k, int splits, int sm_count, int device, void* a, void* b, void* e,
                        void* sa, void* sb, float* alpha, Output* d, void* workspace,
                        cudaStream_t stream) {
  Problem shape{m,n,k,splits};
  auto stride_b = make_cute_packed_stride(WeightKernel::StrideB{}, {n,k,splits});
  auto stride_c = make_cute_packed_stride(WeightKernel::StrideC{}, {m,n,splits});
  auto stride_d = make_cute_packed_stride(WeightKernel::StrideD{}, {m,n,splits});
  KernelHardwareInfo hw;
  hw.device_id=device;
  hw.sm_count=sm_count;
  Gemm::Arguments args{splits==1 ? gemm::GemmUniversalMode::kGemm : gemm::GemmUniversalMode::kBatched, shape, {},
      {{1.f, 0.f}, nullptr, stride_c, d, stride_d}, hw};
  args.epilogue.thread.alpha_ptr = alpha;
  args.mainloop = {static_cast<Mainloop::ArrayElementA*>(a), Config::fill_layoutA(shape),
    static_cast<Mainloop::ArrayElementB*>(b), stride_b, static_cast<Mainloop::ElementE*>(e),
    Config::fill_layoutE(shape), static_cast<Scale*>(sa), ScaleConfig::tile_atom_to_shape_SFA(shape),
    static_cast<Scale*>(sb), ScaleConfig::tile_atom_to_shape_SFB(shape)};
  Gemm op;
  auto status=op.can_implement(args);
  if (status != Status::kSuccess) return -100-int(status);
  if (!workspace) return int64_t(Gemm::get_workspace_size(args));
  status=op.initialize(args,workspace,stream);
  if (status != Status::kSuccess) return -200-int(status);
  status=op.run(stream);
  return status==Status::kSuccess ? 0 : -300-int(status);
}
