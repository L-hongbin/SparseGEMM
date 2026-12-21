# B200 上的 FP8、FP4 稠密与结构化稀疏 GEMM

[BF16、FP8、FP4 算子支持与实测汇总](kernel_comparison.md)

[稀疏计算算子 SASS 分析：B200 剪枝、压缩与 FP4 稀疏 GEMM](稀疏计算算子sass分析.md)

在单张 NVIDIA B200 SXM（GPU 0）上运行，功率上限 1000 W，未锁频。驱动 595.112.07，
CUDA 13.0 / nvcc 13.0.88，cuBLASLt 13.1.1，cuSPARSELt 0.10.0。矩阵尺寸沿用
[H100 归档](../README.md)。[CSV](results.csv) 保存全部计时轮次、算法选择和校验结果。

## 测试口径

- 稠密走 cuBLASLt，测试启发式返回的候选并选择最快的有效项，最多请求 32 个。
  稀疏走 cuSPARSELt，比较默认 plan 与库内搜索结果。选出配置后独立复测。
- A 为 M×K 行主序，B 为 K×N 列主序，D 为列主序，FP32 累加、BF16 输出，
  alpha=1、beta=0。A 的同一份已稀疏化输入分别交给稠密和稀疏路径。
  FP8 E4M3 按标量 2:4 生成，FP4 E2M1 按四对保留两对生成，两种精度的掩码不同。
  FP4 使用全 1 UE4M3 块缩放，稠密模式为 VEC16，稀疏模式为 VEC32。
- 用独立的 BF16 cuBLAS GEMM 做参考，比较全部 BF16 输出元素。输入取 ±0.5、±1 和零，
  可精确表示，适用于检查数值与打包路径。本轮评估吞吐，不评估模型量化误差。
- CUDA events 计时，每个 CUDA Graph 包含 10 个 GEMM，每轮重放 10 次，共五轮取中位数。
  输入准备、剪枝、压缩、搜索、分配和校验在计时范围外。各测试在同一张卡上串行运行。
- 稠密和稀疏吞吐统一按 `2*M*N*K / 秒`，稀疏结果为等效吞吐。
  MFU 为实测吞吐除以 [NVIDIA HGX B200 每卡规格](https://www.nvidia.com/en-au/data-center/hgx/#specifications)。
  FP8 稠密/稀疏分别为 4.5/9 PFLOP/s，FP4 分别为 9/18 PFLOP/s。

## 实测结果

每个单元格为耗时（ms） / 等效吞吐（PFLOP/s） / MFU。

| M×N×K | FP8 稠密 | FP8 稀疏 | FP4 稠密 | FP4 稀疏 | FP8 / FP4 稀疏加速 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4096×4096×4096 | 0.04025 / 3.41 / 75.9% | 0.02667 / 5.15 / 57.3% | 0.02338 / 5.88 / 65.3% | 0.01935 / 7.10 / 39.5% | 1.51× / 1.21× |
| 8192×8192×8192 | 0.32642 / 3.37 / 74.9% | 0.21805 / 5.04 / 56.0% | 0.19564 / 5.62 / 62.4% | 0.12504 / 8.79 / 48.9% | 1.50× / 1.56× |
| 16384×16384×16384 | 2.69925 / 3.26 / 72.4% | 1.61947 / 5.43 / 60.3% | 1.45490 / 6.05 / 67.2% | 0.95308 / 9.23 / 51.3% | 1.67× / 1.53× |
| 5120×4096×16384 | 0.23311 / 2.95 / 65.5% | 0.13580 / 5.06 / 56.2% | 0.11577 / 5.94 / 66.0% | 0.07912 / 8.69 / 48.3% | 1.72× / 1.46× |

16 个配置均通过逐元素校验。

## 复现

```bash
python -m pip install --no-deps --target /tmp/b200-cusparselt nvidia-cusparselt-cu13==0.10.0
CUDA_VISIBLE_DEVICES=0 CUSPARSELT_ROOT=/tmp/b200-cusparselt/nvidia/cu13 \
  bash b200/run.sh /tmp/b200-repro.csv
```

[CUDA 基准源码](benchmark.cu) · [编译和运行脚本](run.sh)

## CUTLASS C++ 和 TileLang 稀疏补测

- CUTLASS 提交 `3e81d0d41f8741918e7e4f83f37d219d0f3ea6dc`，GPU 0。沿用本页 cuSPARSELt
  基准的输入、数据布局、BF16 输出和计时函数，使用 CUTLASS 自己的 GPU 压缩器。
  FP8 E4M3 不带块缩放，tile 为 256×128×128。NVFP4 用全 1 UE4M3 块缩放，
  tile 为 256×128×256。两者 cluster 都是 2×1×1，此轮使用固定配置。
- TileLang 0.1.12，GPU 1。固定 128×128×128 tile、128 线程、2 stages，BF16 行主序输出。
  使用独立的随机 2:4 掩码和相同的离散值域，纯 PyTorch 参考压缩在计时范围外。
  官方示例的 TileLang FP16 压缩器在此环境的 CUDA 编译阶段报
  `cutlass::half_t` 到 `__half` 的转换错误。绕过压缩之后，稀疏 GEMM 可单独运行。
- TileLang FP16 和 FP8 的生成 CUDA 都调用 warp 级 `mma_sp_sync`。使用同一工具链对 FP8
  生成代码编译并检查 SASS，观察到 `F2FP.F16.E4M3.UNPACK_B` 与 `HMMA.SP.16832.F32`，
  即 FP8 输入先转换为 FP16，再做 warp 级稀疏 MMA。CUTLASS 二进制中观察到
  `UTCQMMA.2CTA` 和 `UTCOMMA.2CTA.4X`。
- TileLang FP4 在 `T.gemm_sp` 的布局推导阶段报 `KeyError: "dtype('float4_e2m1fn')"`，
  因此没有 FP4 性能数据。TileLang FP8 的 MFU 以原生 B200 FP8 稀疏峰值 9 PFLOP/s 做归一化，
  表示该路径相对于目标硬件峰值的吞吐比例。FP16 使用 4.5 PFLOP/s。
- 两个项目均在计时前后逐元素与 BF16 参考结果比对。五轮 Graph 计时取中位数。
  TileLang FP8 在 K=16384 的两组因单次耗时较长，使用每 graph 2 次 GEMM、每轮 5 次重放，
  其余配置沿用 10×10。

### 补测结果

每格为耗时（ms） / 等效吞吐（PFLOP/s） / MFU。

| M×N×K | CUTLASS FP8 | CUTLASS FP4 | TileLang FP16 | TileLang FP8 |
| --- | ---: | ---: | ---: | ---: |
| 4096×4096×4096 | 0.03553 / 3.8687 / 42.99% | 0.02391 / 5.7480 / 31.93% | 0.19787 / 0.6946 / 15.44% | 7.39190 / 0.0186 / 0.21% |
| 8192×8192×8192 | 0.26786 / 4.1048 / 45.61% | 0.15004 / 7.3279 / 40.71% | 1.62910 / 0.6749 / 15.00% | 59.10388 / 0.0186 / 0.21% |
| 16384×16384×16384 | 3.32554 / 2.6450 / 29.39% | 1.64402 / 5.3504 / 29.72% | 13.48262 / 0.6524 / 14.50% | 470.64644 / 0.0187 / 0.21% |
| 5120×4096×16384 | 0.16174 / 4.2486 / 47.21% | 0.08681 / 7.9161 / 43.98% | 1.00086 / 0.6866 / 15.26% | 36.97439 / 0.0186 / 0.21% |

16 个计时配置均通过逐元素校验。TileLang FP8 在 4096³ 上还测试了五组较小的 tile。
64×64×64、64×128×64、128×64×64、64×64×128、32×64×64 分别为 6.742、6.086、6.327、
6.732、5.284 ms。最快配置达到 0.289% MFU。ptxas 对最快配置报告零寄存器溢出，
而 128×128×128 配置各有 1952 bytes spill stores 和 spill loads。
最快配置的 SASS 仍含 FP8 到 FP16 转换和 warp 级稀疏 MMA。

### 补测复现

```bash
git clone https://github.com/NVIDIA/cutlass.git /tmp/b200-cutlass
git -C /tmp/b200-cutlass checkout 3e81d0d41f8741918e7e4f83f37d219d0f3ea6dc
CUDA_VISIBLE_DEVICES=0 CUTLASS_ROOT=/tmp/b200-cutlass \
  CUSPARSELT_ROOT=/tmp/b200-cusparselt/nvidia/cu13 bash b200/run.sh /tmp/cutlass-repro.csv

CUDA_VISIBLE_DEVICES=1 /opt/sglang/bin/python b200/tilelang_sparse.py fp8 4096 4096 4096 \
  --source /tmp/tilelang-fp8.cu
```

[CUTLASS 逐轮数据](cutlass_results.csv) · [TileLang 逐轮数据](tilelang_results.csv)

### cuSPARSELt 的 SM100 指令核验

在 GPU 0 上用 cuSPARSELt 0.10.0 重跑 4096³。用 Nsight Systems 找到复测阶段的 GEMM
符号，再用 CUPTI 模块加载回调提取运行时 cubin，按相同符号反汇编。FP8 的复测算法 ID
为 47，FP4 为 53。本次重新搜索的 FP8 ID 与性能归档中的 69 不同。

| 精度 | GPU kernel 符号前缀 | 实际 SASS |
| --- | --- | --- |
| FP8 E4M3 | `cutlass3x_sm100_sptensorop_s256x256x64spgemm` | `UTCQMMA.2CTA`（例如 PC `0x3c00`），对应 `tcgen05.mma.sp` 的 `kind::f8f6f4` |
| FP4 E2M1、UE4M3 块缩放 | `cutlass3x_sm100_bssptensorop_s256x256x128spgemm_block_scaled` | `UTCOMMA.2CTA.4X`（例如 PC `0x4520`），对应 `tcgen05.mma.sp` 的 `kind::mxf4nvf4` 块缩放变体 |

这两条 cuSPARSELt 路径和本页直接实例化的 CUTLASS C++ kernel 使用同一代原生稀疏 MMA。
复测中的 cuSPARSELt GEMM 符号尺寸为 256×256×256，直接实例化的 CUTLASS 配置的 N tile 为 128。

## B200 的剪枝与压缩

在同型号 B200 上补测 60 个 FP8／FP4 计时项，复用原 benchmark 的四个 GEMM 尺寸。
预处理输入是 A，表格只显示 M×K。所有结果单位为 **µs**。

### 稀疏 GEMM 的原生输入格式

| A 的 M×K | 精度 | CUDA 剪枝 | cuSPARSELt 剪枝 | cuSPARSELt 压缩 | CUTLASS 压缩 | 剪枝→cuSPARSELt 压缩 | 剪枝→CUTLASS 压缩 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096×4096 | FP8 | 14.16 | 15.62 | 109.33 | 109.81 | 126.11 | 126.56 |
| 4096×4096 | FP4 | 15.19 | 16.40 | 67.24 | 67.29 | 84.37 | 84.64 |
| 8192×8192 | FP8 | 63.51 | 62.15 | 428.31 | 425.47 | 485.83 | 486.19 |
| 8192×8192 | FP4 | 56.40 | 53.07 | 232.35 | 230.14 | 289.28 | 287.79 |
| 16384×16384 | FP8 | 250.21 | 238.80 | 1641.27 | 1648.18 | 1879.42 | 1886.31 |
| 16384×16384 | FP4 | 249.75 | 213.54 | 959.73 | 959.00 | 1170.89 | 1170.21 |
| 5120×16384 | FP8 | 78.97 | 77.00 | 526.03 | 529.33 | 600.34 | 602.99 |
| 5120×16384 | FP4 | 71.59 | 67.88 | 296.42 | 293.89 | 371.35 | 370.52 |

- cuSPARSELt 0.10.0 的 STRIP 和自写 CUDA 都沿 K 维做幅度剪枝。FP8 E4M3 每 4 个值保留
  2 个。FP4 E2M1 每 4 对保留 2 对，比较每对两个值的绝对值之和。输入为已编码的有限非零值，
  FP4 缩放因子为 1。校验逐组穷举六种组合，检查原值保留、结构及最优幅度和，允许平局选择不同位置。
- cuSPARSELt 与 CUTLASS 压缩使用相同确定性生成的 cuSPARSELt STRIP 输出作为输入。两条
  双阶段路径分别实测连续执行 STRIP 和压缩。对压缩后的数据，使用各自的稀疏 GEMM 消费并
  逐元素检查 BF16 输出。两库在这些尺寸上的压缩产物均为输入字节数的 62.5%，含元数据，
  不含临时缓冲区或量化缩放因子。
- 在 GPU 0 测量，5 次预热后 CUDA Graph 每图 10 次操作、每轮重放 10 次、5 轮取中位数。
  分配、描述符建立、参考校验、GEMM 和量化不计时。

### 自然顺序打包

| A 的 M×K | 精度 | TileLang 打包 | PyTorch 打包 |
| --- | --- | ---: | ---: |
| 4096×4096 | FP8 | 26.47 | 251.32 |
| 4096×4096 | FP4 | 无数据 | 142.53 |
| 8192×8192 | FP8 | 92.66 | 1059.70 |
| 8192×8192 | FP4 | 无数据 | 508.35 |
| 16384×16384 | FP8 | 352.55 | 4239.84 |
| 16384×16384 | FP4 | 无数据 | 2157.09 |
| 5120×16384 | FP8 | 114.82 | 1358.74 |
| 5120×16384 | FP4 | 无数据 | 649.32 |

TileLang 0.1.12 和 PyTorch 在 GPU 2 上使用相同的独立随机稀疏输入。输出为自然顺序的保留值
及位置，逐元素校验值和元数据。每图 1 次、每轮 30 次、5 轮取中位数。TileLang 的公开
`compress` 对 PyTorch 的 `float8_e4m3fn` 在 dtype 映射处报错，使用相同实现的
`_compress_fn` 并显式传 `T.float8_e4m3` 可运行。FP4 仅测了 PyTorch 的参考打包，将每两个
FP4 值当一个原始字节处理。TileLang 的整字节视图试验在本机 CUDA 编译阶段失败。
自然顺序打包的接口与上表的 SM100 GEMM 输入布局不同，因此耗时仅用于比较打包工作。

### 指令和其他实现

- 在 4096³ 的运行时 cubin 中，cuSPARSELt 的 FP8／FP4 STRIP 两条路径都执行
  `FSETP.GT.AND`、`FSEL`、`PRMT` 等指令。压缩分别启动
  `cutlass3x_sm100_sparse_compression_4_2_e4m3_8bits_t` 和
  `cutlass3x_sm100_sparse_compression_8_4_pairwise_e2m1_4bits_t`，看到
  `ISETP`、`PRMT`、`LOP3` 以及 shared/global load 和 store。四个符号都未发现
  `SPARSIFY`。使用 Nsight Systems 定位 kernel，CUPTI 回调提取运行时 cubin，
  再用 cuobjdump 核验 SASS。
- PyTorch 的原生 4×4 greedy 路径可融合双向剪枝、打包与 mask，适合前后向都消费稀疏权重的
  场景。Apex ASP 也提供一维和二维幅度掩码。两者的二维策略额外约束列方向，和本次 STRIP
  的目标不同。 [PyTorch 训练实现](https://pytorch.org/blog/accelerating-neural-network-training/) ·
  [Apex 掩码源码](https://github.com/NVIDIA/apex/blob/master/apex/contrib/sparsity/sparse_masklib.py)
- 自写 CUDA 或 Triton 可以融合幅度选择、数值打包和元数据写出。若下游消费 SM100
  稀疏 GEMM 的原生布局，融合 kernel 还要实现对应的数据重排。 [CUTLASS SM100 稀疏压缩源码](https://github.com/NVIDIA/cutlass/blob/3e81d0d41f8741918e7e4f83f37d219d0f3ea6dc/include/cutlass/transform/kernel/sparse_gemm_compressor.hpp)
- NVIDIA 的 SASS 表列有 `SPARSIFY`。PTX 9.4 新增的 `spcompress` 和
  `tcgen05.ld.spcompress` 所列目标是 `sm_107a`，本机 B200 是 `sm_100a`。
  [SASS 表](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#blackwell-and-rubin-instruction-set) ·
  [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-spcompress)

### 预处理复现

```bash
CUDA_VISIBLE_DEVICES=0 CUTLASS_ROOT=/tmp/b200-cutlass \
  CUSPARSELT_ROOT=/tmp/b200-cusparselt/nvidia/cu13 \
  bash b200/run.sh /tmp/b200-preprocess.csv preprocess

CUDA_VISIBLE_DEVICES=2 /opt/sglang/bin/python b200/tilelang_preprocess.py fp8 4096 4096
```

[原生布局逐轮计时](preprocess_results.csv) · [自然顺序打包逐轮计时](tilelang_preprocess_results.csv) ·
[CUDA 剪枝源码](preprocess.cuh) · [TileLang／PyTorch 打包基准](tilelang_preprocess.py)

### 小 M 与宽矩阵补测

新增 6 组 A 的 M×K，消费端校验固定 N=4096。用同一版本、随机输入规则和计时方式补测。
72 项原生布局计时及 18 项自然顺序打包计时均完成各自的输出校验。单位 µs，每格为 FP8 / FP4，
TileLang 仅测 FP8。

| A 的 M×K | CUDA 剪枝 | cuSPARSELt 剪枝 | cuSPARSELt 压缩 | CUTLASS 压缩 | STRIP → cuSPARSELt 压缩 | STRIP → CUTLASS 压缩 | TileLang 打包 | PyTorch 打包 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128×4096 | 1.67 / 1.88 | 3.72 / 5.15 | 19.50 / 20.31 | 21.33 / 22.15 | 24.40 / 26.65 | 25.83 / 28.10 | 6.80 | 69.76 / 67.96 |
| 512×4096 | 2.90 / 3.10 | 3.73 / 5.18 | 19.88 / 20.51 | 21.53 / 22.31 | 25.01 / 27.06 | 26.45 / 28.70 | 8.31 | 77.96 / 71.82 |
| 1024×4096 | 4.54 / 4.94 | 5.76 / 5.35 | 32.95 / 20.50 | 33.23 / 22.18 | 39.76 / 27.27 | 39.95 / 28.70 | 10.33 | 92.26 / 77.96 |
| 2048×4096 | 7.62 / 8.42 | 9.45 / 8.84 | 62.98 / 34.23 | 63.19 / 34.64 | 73.24 / 43.83 | 73.32 / 44.01 | 16.49 | 142.66 / 92.26 |
| 4096×8192 | 27.07 / 28.89 | 29.55 / 27.47 | 219.40 / 132.04 | 216.99 / 121.07 | 251.78 / 160.49 | 254.49 / 160.25 | 47.24 | 509.56 / 251.22 |
| 4096×28672 | 110.35 / 109.15 | 106.09 / 97.24 | 757.51 / 447.34 | 759.19 / 450.06 | 862.28 / 546.95 | 862.70 / 549.01 | 162.27 | 1891.44 / 918.98 |

原生布局可通过在 `run.sh` 的输出文件和 `preprocess` 参数后附加带引号的 `'M N K'` 指定尺寸。

```bash
CUDA_VISIBLE_DEVICES=0 CUTLASS_ROOT=/tmp/b200-cutlass \
  CUSPARSELT_ROOT=/tmp/b200-cusparselt/nvidia/cu13 bash b200/run.sh /tmp/b200-extra.csv preprocess \
  '128 4096 4096' '512 4096 4096' '1024 4096 4096' '2048 4096 4096' \
  '4096 4096 8192' '4096 4096 28672'
```

[原生布局逐轮数据](preprocess_extra_shapes.csv) · [自然顺序打包逐轮数据](tilelang_preprocess_extra_shapes.csv)
