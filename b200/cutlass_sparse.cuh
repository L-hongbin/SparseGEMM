// CUTLASS SM100 sparse GEMM configurations based on examples 83 and 84a.
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/transform/device/transform_universal_adapter.hpp>
#include <cutlass/transform/kernel/sparse_gemm_compressor.hpp>
#include <cutlass/util/packed_stride.hpp>

template<int Bits>
std::vector<double> measure_cutlass(int m, int n, int k, unsigned char *a,
                                    unsigned char *b, void *scales, void *c, void *d,
                                    float alpha, float beta, cudaStream_t stream,
                                    auto correct, Preprocess *preparation) {
  using namespace cute;
  constexpr bool Fp4 = Bits == 4;
  using Element = std::conditional_t<Bits == 16, cutlass::bfloat16_t,
      std::conditional_t<Fp4, cutlass::float_e2m1_t, cutlass::float_e4m3_t>>;
  using Input = std::conditional_t<Fp4, cutlass::nv_float4_t<cutlass::float_e2m1_t>, Element>;
  using Output = cutlass::bfloat16_t;
  using Row = cutlass::layout::RowMajor;
  using Col = cutlass::layout::ColumnMajor;
  using Arch = cutlass::arch::Sm100;
  using Op = std::conditional_t<Fp4, cutlass::arch::OpClassBlockScaledSparseTensorOp,
                                cutlass::arch::OpClassSparseTensorOp>;
  using Tile = Shape<_256, _128, Int<1024 / Bits>>;
  using Cluster = Shape<_2, _1, _1>;
  using EpilogueSchedule = std::conditional_t<Fp4, cutlass::epilogue::TmaWarpSpecialized2SmNvf4,
                                               cutlass::epilogue::TmaWarpSpecialized2Sm>;
  using Schedule = std::conditional_t<Fp4, cutlass::gemm::KernelSparseTmaWarpSpecialized2SmNvf4Sm100,
                                       cutlass::gemm::KernelSparseTmaWarpSpecialized2SmSm100>;
  using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      Arch, Op, Tile, Cluster, cutlass::epilogue::collective::EpilogueTileAuto,
      float, float, Output, Col, 8, Output, Col, 8, EpilogueSchedule>::CollectiveOp;
  using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      Arch, Op, Input, Row, 256 / Bits, Input, Col, 128 / Bits, float, Tile, Cluster,
      cutlass::gemm::collective::StageCountAutoCarveoutEpi<Epilogue>, Schedule>::CollectiveOp;
  using Problem = Shape<int, int, int, int>;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<Problem, Mainloop, Epilogue, void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
  using Config = typename Mainloop::SparseConfig;
  using Utility = cutlass::transform::kernel::StructuredSparseCompressorUtility<Problem, Element, Row, Config>;
  using Transform = cutlass::transform::kernel::StructuredSparseCompressor<Problem, Element, Row, Config, Arch>;
  using Compressor = cutlass::transform::device::TransformUniversalAdapter<Transform>;

  Problem shape{m, n, k, 1};
  auto stride_a = cutlass::make_cute_packed_stride(cutlass::gemm::TagToStrideA_t<Row>{}, {m, k, 1});
  auto stride_b = cutlass::make_cute_packed_stride(typename Kernel::StrideB{}, {n, k, 1});
  auto stride_c = cutlass::make_cute_packed_stride(typename Kernel::StrideC{}, {m, n, 1});
  auto stride_d = cutlass::make_cute_packed_stride(typename Kernel::StrideD{}, {m, n, 1});
  Utility utility(shape, stride_a);
  // Widen before multiplying. The 16384² BF16 case needs 2^31 compressed value bits.
  size_t value_bytes = size_t(utility.get_tensorA_m_physical()) *
      utility.get_tensorA_k_physical() * Bits / 8;
  size_t metadata_bytes = size_t(utility.get_metadata_m_physical()) * utility.get_metadata_k_physical();
  auto packed = static_cast<Element *>(allocate(value_bytes));
  auto metadata = static_cast<typename Mainloop::ElementE *>(allocate(metadata_bytes));
  cutlass::KernelHardwareInfo hw;
  CHECK(cudaGetDevice(&hw.device_id));
  hw.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(hw.device_id);
  typename Compressor::Arguments compress_args{shape, {reinterpret_cast<Element *>(a),
                                                         stride_a, packed, metadata}, hw};
  Compressor compressor;
  CHECK(compressor.can_implement(compress_args));
  size_t scratch_bytes = Compressor::get_workspace_size(compress_args);
  CHECK(compressor.initialize(compress_args, allocate(scratch_bytes), stream));
  CHECK(compressor.run(stream));

  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, shape,
      {}, {{alpha, beta}, static_cast<Output *>(c), stride_c, static_cast<Output *>(d), stride_d}, hw};
  auto layout_a = Config::fill_layoutA(shape);
  auto layout_e = Config::fill_layoutE(shape);
  if constexpr (Fp4) {
    using ScaleConfig = typename Mainloop::Sm1xxBlkScaledConfig;
    using Scale = typename Input::ScaleFactorType;
    args.mainloop = {reinterpret_cast<typename Mainloop::ArrayElementA *>(packed), layout_a,
        reinterpret_cast<typename Mainloop::ArrayElementB *>(b), stride_b, metadata, layout_e,
        static_cast<Scale *>(scales), ScaleConfig::tile_atom_to_shape_SFA(shape),
        static_cast<Scale *>(scales), ScaleConfig::tile_atom_to_shape_SFB(shape)};
  } else {
    args.mainloop = {packed, layout_a, reinterpret_cast<Element *>(b), stride_b, metadata, layout_e};
  }
  Gemm gemm;
  CHECK(gemm.can_implement(args));
  CHECK(gemm.initialize(args, allocate(Gemm::get_workspace_size(args)), stream));
  CHECK(gemm.run(stream));
  if (auto count = correct()) {
    fprintf(stderr, "CUTLASS pre-timing mismatches: %u\n", count);
    std::exit(1);
  }
  if (preparation) {
    preparation->record("cutlass_compress", measure(stream, [&] {
      return compressor.run(stream);
    }, 5), value_bytes + metadata_bytes, scratch_bytes);
    preparation->record("cusparselt_strip_cutlass_compress", measure(stream, [&] {
      CHECK(preparation->prune());
      return compressor.run(stream);
    }, 5), value_bytes + metadata_bytes, scratch_bytes);
    preparation->validate(a);
    CHECK(gemm.run(stream));
    return {};
  }
  return measure(stream, [&] { return gemm.run(stream); }, 5);
}
