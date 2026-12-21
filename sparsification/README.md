# 从稠密矩阵生成 2:4 稀疏输入

这里研究的是 GEMM 前的**剪枝和压缩**，而非 `HGMMA.SP` 内部根据元数据选择操作数。
结论：H100 上可直接调用 cuSPARSELt 的 GPU 剪枝 API，再调用压缩 API；也可编写融合两步的
CUDA/Triton kernel。此前纯 GEMM 基准使用 CPU 随机掩码生成输入；下文新增的
2:4 预处理对比单独测量 GPU 幅度剪枝、压缩及两步合计。

## 两个独立步骤

1. **剪枝（prune）**：沿正确的分组方向，每四个位置保留两个，其余写零；输出仍是稠密布局。
2. **压缩（compress）**：打包保留值，生成位置元数据，并排列成消费 kernel 所要求的布局。

例如本次 GPU 探针使用的一个分组：

```text
原始数据       [-1,  4, -3,  2]
按绝对值保留二个 [ 0,  4, -3,  0]
压缩值         [ 4, -3]
位置           [ 1,  2]
```

按绝对值保留最大的两个，是一组内最大化保留值 L1 范数的策略。剪枝会改变输入矩阵，
因此数学正确性应与剪枝后的 A 做稠密 GEMM 比较；不能要求结果与剪枝前的任意稠密 A 一致。

## 现成方案：cuSPARSELt

FP16/BF16 可选择两种剪枝策略：

| 策略 | 规则 | 适用需求 |
| --- | --- | --- |
| `CUSPARSELT_PRUNE_SPMMA_STRIP` | 1×4 分组内保留绝对值最大的两个；分组方向取决于矩阵布局及 op | 当前单个方向的 2:4 GEMM |
| `CUSPARSELT_PRUNE_SPMMA_TILE` | 对 4×4 块选八个位置，要求每行、每列各保留两个，最大化保留值 L1 范数 | 同时需要两个方向的合法稀疏结构 |

TILE 不是四行各自独立做 top-2；额外的列约束可能改变所选位置。
规则来自[官方剪枝策略定义](https://docs.nvidia.com/cuda/cusparselt/types.html#cusparseltprunealg-t)。
当前基准的 A 是行主序、op=N，分组沿行的 K 维。

在描述符、plan 和缓冲区已建立后，调用顺序为：

```cpp
cusparseLtSpMMAPrune(&handle, &matmul, d_dense, d_pruned,
                    CUSPARSELT_PRUNE_SPMMA_STRIP, stream);

// 调试自定义剪枝时可调用 PruneCheck；库自带剪枝保证结构合法。
cusparseLtSpMMAPruneCheck(&handle, &matmul, d_pruned, d_valid, stream);

cusparseLtSpMMACompressedSize(&handle, &plan, &packed_bytes, &scratch_bytes);
// 根据返回的字节数分配 d_packed 和 d_scratch。
cusparseLtSpMMACompress(&handle, &plan, d_pruned, d_packed, d_scratch, stream);

// 随后将 d_packed 交给 cusparseLtMatmulSearch / cusparseLtMatmul。
```

这是 API 顺序示意，完整代码必须检查返回值。`Prune` 支持 stream 异步执行，不需要额外 scratch；
`Compress` 的输入必须已满足稀疏结构。`PruneCheck` 的验证值在设备端，0 为合法，检查后再决定
是否继续时须等待结果。[官方 API 文档](https://docs.nvidia.com/cuda/cusparselt/functions.html#cusparseltspmmaprune)

## H100 实测：稀疏化由哪些指令执行

新建独立探针 [`profile_cusparselt_preprocess.cu`](../../../scripts/profile_cusparselt_preprocess.cu)，
针对 M=K=4096、FP16，分别捕获一次 STRIP、TILE 和 Compress。探针先生成无零稠密矩阵，
各行循环移位 `[-1,4,-3,2]`。该构造的每行 top-2 同时满足列约束，因此两种剪枝策略有相同的
唯一 L1 最优结果。所有 16,777,216 个元素均在 CPU 对照检查，并通过库的 PruneCheck；
剪枝后非零元素为 8,388,608。

环境：H100 PCIe、CUDA 13.0、cuSPARSELt 0.8.1、Nsight Compute 2025.3.1。初始化、预热和
验证均在 `cudaProfilerStart/Stop` 范围外；每个 mode 捕获一次 API 调用。

| 阶段 | 实际 kernel | 观察到的主要 SASS |
| --- | --- | --- |
| STRIP 剪枝 | `pruning_kernel` | `FSETP.GT.AND`、`FSEL`、`SEL`、`FADD`、`PRMT`、`LOP3` |
| TILE 剪枝 | `pruning_kernel` | 同类比较、选择、加法和位运算，指令次数更多 |
| 压缩第一步 | `compressSparseTensor_4_2` | `ISETP`、`PRMT`、`LOP3`、`SHF`、`LD.E.U16`、`ST.E.U16` |
| 元数据重排 | `hopperSparseMetaDataReorder` | `LOP3`、`SHF`、`LDG.E.U16`、`STG.E.U16` 等 |

两种剪枝的 Tensor 管线计数都为零，均未执行 `HGMMA.SP`。例如 STRIP 中实际出现：

```text
FSETP.GT.AND P3, PT, R25, R20, PT
FSEL R24, R20, R25, !P3
SEL R6, R20, 0x5, !P3
```

不能把上面三行孤立理解成整个 top-2 算法；完整流程还有载入、分值计算、掩码更新和写回。
但它证实这条 H100 路径使用普通比较和选择来实现剪枝。

一个额外发现：压缩 kernel 中有 163,840 次 warp 级 `HFMA2.MMA`，恰好与其 Tensor 管线计数
一致，而没有 `HGMMA.SP`。所以**不能只凭 Tensor 管线计数非零，就把预处理识别为稀疏 GEMM**。
这与此前正式 GEMM 中实际观测到 `HGMMA.SP` 的情况不同。

此次库返回的压缩大小为 18,874,368 bytes（18 MiB），相对原始 FP16 矩阵 32 MiB 为 56.25%；
另需 2 MiB 压缩 scratch。压缩值约占原始数据的一半，还需要元数据，不能把总大小简单视为一半。
探针对压缩检查 API 成功并导出执行 kernel，没有在本探针中额外运行 GEMM 验证压缩内容；
此前共同输入基准已独立验证库的压缩加 GEMM 路径。

## 自写 CUDA：可以融合选择、打包和元数据生成

对每组四个有限输入值，在寄存器中完成如下逻辑；相同绝对值时定义固定的下标优先级：

```text
x = load_four_values()
(i, j) = indices_of_top2_abs(x)
(i, j) = sort_by_original_index(i, j)
packed = [x[i], x[j]]
metadata4 = i | (j << 2)
store(packed, metadata4)
```

这是逻辑编码示意。具体实现还需合并相邻组的元数据、处理对齐与尾部，并按目标 kernel 的
线程映射和 swizzle 写出。cuSPARSELt 的 buffer 是库格式，不能把上述朴素数组直接当成其输入。
如果消费端是自写 CUTLASS kernel，可围绕对应 SparseConfig 实现并验证兼容的布局。

融合的意义是避免先把整个剪枝后的稠密矩阵写回，再读回来压缩。若需要显式的剪枝矩阵用于
参考计算或其他运算，可以额外输出；若权重保持不变，可离线做一次，重复使用压缩结果。
若每次输入都变化，则每次的剪枝、压缩、重排成本都应计入端到端耗时。

## CUTLASS 和 PyTorch 中的现有实现

- 当前 CUTLASS 62 使用 `structure_sparse_zero_mask_fill` 在 **CPU 随机**生成 2:4 掩码，
  然后调用 GPU compressor；随机掩码不是幅度 top-2。源文件：
  `examples/62_hopper_sparse_gemm/62_hopper_sparse_gemm.cu`。
- `include/cutlass/transform/kernel/sm90_sparse_gemm_compressor.hpp` 是可读的 GPU 压缩实现：
  每组查找非零值、搬移到紧凑存储、记录原下标，并组合成元数据。它假定输入已经合法稀疏，
  不为任意稠密输入执行 top-2 剪枝。
- 本机 PyTorch 2.13 的 `torch/sparse/semi_structured.py` 有
  `prune_dense_static_sort`，调用私有 `_sparse_semi_structured_tile` 路径生成 packed 数据、
  转置版本及 bitmask。它采用 4×4 约束，并不等同于逐行 STRIP；属于版本相关接口。
  普通 `to_sparse_semi_structured` / `_cslt_compress` 应与数值剪枝区分开。

CUTLASS 源码按当前已用提交
[`57e3cfb`](https://github.com/NVIDIA/cutlass/blob/57e3cfb47a2d9e0d46eb6335c3dc411498efa198/include/cutlass/transform/kernel/sm90_sparse_gemm_compressor.hpp)
核对；PyTorch 结论来自本机安装源码。

## H100 与 Blackwell：有无专门指令

截至本次读取的公开文档（PTX ISA 9.5）：

- **H100**：本次 GPU 剪枝与压缩路径使用普通指令组合；Hopper 官方 SASS 指令表未列出
  `SPARSIFY`。`HGMMA.SP` 消费已经压缩好的输入，不负责把任意稠密矩阵剪成 2:4。
- **Blackwell**：官方 SASS 表列出了 `SPARSIFY`，说明为生成元数据并压缩向量。
  这证明有专门的压缩辅助指令，但该简短说明不足以推出它会自动做绝对值 top-2 剪枝。
  本机没有 Blackwell GPU，未对其行为做实测。
- 在本次读取的[公开 PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)中，
  未找到 `sparsify` 指令。SASS 助记符不能直接作为 inline PTX 使用。

上述硬件差异可对照[Hopper SASS 表](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#hopper-instruction-set)
和[Blackwell/Rubin SASS 表](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#blackwell-and-rubin-instruction-set)。
这里严格区分剪枝、压缩、消费稀疏数据三个功能。

## 2026-11-30：四个项目的 2:4 预处理补测

范围仅包含 cuSPARSELt、CUTLASS、TileLang 和 PyTorch 的 FP16 2:4 剪枝与压缩，
不包含 cuSPARSE、CSR、FP4 或成对 4:8。测试机器只有 H100 PCIe，**没有 B 系列实测**。

环境：CUDA 13.0 / nvcc 13.0.88、cuSPARSELt **0.10.0**（运行时查询 `1000`）、
CUTLASS **4.9.0dev**、TileLang **0.1.16**、PyTorch **2.13.0+cu130**。
依赖安装到新的 `outputs/sparse24_supplement_20261130T090532Z/` 下，没有升级原有环境。
PyTorch 的 cuSPARSELt 构建版本字段仍为 `801`，这是编译时值；通过 `LD_PRELOAD`
加载 0.10.0，运行时查询及 `/proc/self/maps` 均确认实际使用的新库。

计时使用 CUDA events 与 CUDA Graph，每个 graph 包含 5 次调用，预热后每轮重放 20 次，
5 轮取中位数；轮换各 case 的测量顺序。输入为相同随机 FP16 矩阵，种子 2026，
`randn * 0.125`；buffer 热缓存、频率未锁定。分配、JIT 编译、plan 初始化与校验均不计时。
全部纯压缩项接收**同一份 cuSPARSELt STRIP 剪枝后的矩阵**；不同实现的输出布局并不相同，
这些压缩结果应交给各自兼容的消费 kernel，不能直接互换。

### 只做剪枝

单位为 ms。STRIP 两项 PyTorch 实现均检查了四选二的幅度最优性，等幅值时允许不同选择。
TILE 另有列方向的结构约束，不与 STRIP 混作同一算法。

| 实现 | 4096×4096 | 8192×8192 | 16384×16384 | 5120×16384 |
| --- | ---: | ---: | ---: | ---: |
| cuSPARSELt STRIP | 0.040303 | 0.153545 | 0.591297 | 0.190288 |
| cuSPARSELt TILE | 0.040088 | 0.151456 | 0.596306 | 0.188755 |
| PyTorch topk STRIP | 5.972466 | 23.736423 | 95.622754 | 29.949092 |
| torch.compile 比较选择 STRIP | 0.070326 | 0.274932 | 1.101728 | 0.345827 |

CUTLASS 压缩器与此次使用的 TileLang 官方压缩示例不提供幅度剪枝，故没有把外接的
PyTorch 剪枝伪装成它们的原生剪枝项。

### 只做压缩：相同输入

| 实现 | 4096×4096 | 8192×8192 | 16384×16384 | 5120×16384 |
| --- | ---: | ---: | ---: | ---: |
| cuSPARSELt Compress | 0.486853 | 2.017705 | 9.301405 | 2.690787 |
| CUTLASS 原生 GPU compressor | 0.198402 | 0.718657 | 2.744382 | 0.877283 |
| TileLang 官方 GPU compress 示例 | **0.072381** | **0.261598** | **1.020039** | **0.324270** |
| PyTorch `_cslt_compress` | 0.496313 | 2.058590 | 9.367336 | 2.676746 |
| PyTorch Python CUTLASS 格式转换 | 0.752834 | 3.647647 | 14.523730 | 4.599668 |

TileLang 在本轮纯压缩比较中最快。这里补上了**原生 CUTLASS GPU compressor**，它与此前
测量的 Python CUTLASS 格式转换是不同实现，不能把后者的耗时归因于原生压缩器。
cuSPARSELt 和 CUTLASS 对四组输入返回的压缩值加元数据大小一致，为原始 FP16 输入的
56.25%；4096² 为 18 MiB。

### 剪枝加压缩

| 实现／任务 | 4096×4096 | 8192×8192 | 16384×16384 | 5120×16384 |
| --- | ---: | ---: | ---: | ---: |
| cuSPARSELt STRIP → Compress | 0.520160 | 2.164361 | 9.926791 | 2.859022 |
| cuSPARSELt TILE → Compress | 0.527344 | 2.169489 | 9.914904 | 2.861897 |
| torch.compile STRIP → `_cslt_compress` | 0.798382 | 2.604520 | 10.690278 | 3.289262 |
| PyTorch 原生 4×4 greedy，融合双向打包与 mask | 0.088644 | 0.335249 | 1.340294 | 0.420458 |

最后一行是不同的任务：每行、每列最多保留两个值的 4×4 greedy 策略，同时输出正向、
转置压缩表示和 mask，数值非零比例约 49%。它不保证与 STRIP 或库 TILE 得到相同的矩阵，
因此不能用这一行直接计算相同剪枝算法的融合加速比。

### 正确性和限制

- 四组尺寸共 **52 个计时项**均有相应的正确性检查通过。
- cuSPARSELt、CUTLASS 的压缩结果交给各自的稀疏 GEMM，与 `A_pruned.float() @ B.float()`
  比较；FP16 输出容差 `0.002 + 0.002 * abs(reference)`，拒绝 NaN/Inf。
  校验使用 N=256，plan 默认算法；GEMM 只用于校验，**没有计入上述计时**。
- TileLang 和 PyTorch Python 转换均逐元素解码回共同输入；PyTorch 原生融合路径分别验证
  正向和转置表示，并检查行、列结构约束。
- PyTorch 私有 `use_cutlass=False` 融合路径在四轮 128×128 探针中仍未通过 cuSPARSELt
  消费校验；对同一剪枝矩阵重新调用官方压缩后通过。该诊断明确记录为失败，未作为性能项。
- 新增 CPU 回归测试覆盖全部六种合法位置、带符号元数据、全零和单非零分组，以及错误和
  非有限输出的拒绝；`python -m pytest experiments/tests -q`：8 passed。

cuSPARSELt 0.10.0 在本轮依然主要耗时于压缩。不能仅通过与旧记录作差，把性能变化归因于
版本升级：新旧输入、计时顺序与热状态并非一次受控的版本 A/B 实验。

### 代码、结果与复现

- [`scripts/benchmark_sparse24_preprocess.py`](../../../scripts/benchmark_sparse24_preprocess.py)：
  统一输入、CUDA Graph 计时、解码和消费端正确性检查。
- [`scripts/sparse24_library_bridge.cu`](../../../scripts/sparse24_library_bridge.cu)：
  cuSPARSELt 剪枝／压缩与原生 CUTLASS 压缩的 C ABI；验证 GEMM 不计时。
- [`h100_sparse24_preprocess_v010_results.json`](h100_sparse24_preprocess_v010_results.json)：
  完整版本、加载库路径、构建命令、SHA256、逐轮耗时和验证结果。
- [`h100_sparse24_preprocess_v010_results.csv`](h100_sparse24_preprocess_v010_results.csv)：52 项汇总。
- 本机输出目录 `outputs/sparse24_supplement_20261130T090532Z/` 保存依赖、编译日志、实际
  执行源码快照及 `provenance.json`；此前 0.8.1 记录保留于 `outputs/torch_sparsification_benchmark/`。

准备 Python 3.12 / CUDA 13.0 环境，另准备完整 CUTLASS `v4.9.0dev` checkout，
以及未修改的 TileLang `v0.1.16/examples/gemm_sp/sparse_utils.py`。在新的目录中运行：

```bash
SPARSE24_RUN=outputs/sparse24_preprocess_repro
python -m pip install --no-deps --target "$SPARSE24_RUN/deps" \
  nvidia-cusparselt-cu13==0.10.0 tilelang==0.1.16

PYTHONPATH="$SPARSE24_RUN/deps" \
LD_PRELOAD="$PWD/$SPARSE24_RUN/deps/nvidia/cu13/lib/libcusparseLt.so.0" \
python scripts/benchmark_sparse24_preprocess.py \
  --output-dir "$SPARSE24_RUN/results" \
  --cutlass-root /path/to/cutlass-4.9.0dev \
  --cusparselt-root "$SPARSE24_RUN/deps/nvidia/cu13" \
  --tilelang-compressor /path/to/tilelang/examples/gemm_sp/sparse_utils.py \
  --shapes 4096x4096 8192x8192 16384x16384 5120x16384 \
  --iterations 20 --repeats 5 --graph-calls 5
```

`--skip-build` 仅用于复用与当前源码和依赖一致的二进制；新实验目录仍需保持独立。

## 4096³：剪枝、压缩、GEMM 和完整流程

为避免把此前不同版本与条件的预处理和 GEMM 数据直接相加，又在同一进程中补测了
`M=N=K=4096` 的四条完整流程。环境仍为 H100 PCIe、cuSPARSELt 0.10.0、
CUTLASS 4.9.0dev、TileLang 0.1.16、PyTorch 2.13.0+cu130；FP16 输入和输出，
FP32 累加。三条库路径接收相同的 STRIP 剪枝结果；PyTorch 的编译剪枝使用相同的
绝对值 top-2 规则，等幅值时允许不同位置选择，并对各自剪枝结果计算 FP32 参考。

下表全部耗时单位为 ms，来自这次新测量。完整流程是连续执行三步的独立计时，
**不是把各阶段中位数相加**；缓存与缓冲区复用会影响两种计时结果。

| 路径 | 完整流程 | 剪枝 | 压缩 | GEMM | 完整流程实测 |
| --- | --- | ---: | ---: | ---: | ---: |
| cuSPARSELt | `SpMMAPrune(STRIP)` → `SpMMACompress` → `Matmul` | 0.040971 | 0.503155 | 0.193410 | 0.811116 |
| CUTLASS | 外接 cuSPARSELt STRIP → 原生 GPU compressor → CUTLASS sparse GEMM | 0.040971 | 0.202072 | 0.281980 | 0.523733 |
| TileLang | 外接 cuSPARSELt STRIP → 官方 `compress` → `T.gemm_sp` | 0.040971 | 0.073500 | 0.285715 | 0.349429 |
| PyTorch | `torch.compile` top-2 → `_cslt_compress` → `_cslt_sparse_mm` | 0.072295 | 0.506835 | 0.218402 | 1.017317 |

CUTLASS 与 TileLang 的“剪枝”列表示本流程调用了外部 cuSPARSELt API，不表示它们提供了
独立的幅度剪枝 API。PyTorch 在这里执行单方向 STRIP 流程，之前原生 4×4 greedy 的
双向融合打包是不同任务，没有直接拿其耗时替代此表的剪枝与压缩。

这里比较的是默认／固定配置，没有做算法搜索或 tile 搜索，不能视为各项目的最快 GEMM。
CUTLASS tile 为 `128×128×128`、cluster 为 `1×2×1`；TileLang 使用官方示例的
`128×128×128` tile、3 stages、线程参数 128，仅把输出及输出 shared buffer 改为 FP16，
保持 FP32 accumulator。TileLang 预先准备行主序 B；两条原生库路径使用列主序 B，数值相同。
输入和 B 布局准备、plan 初始化、JIT 编译与 CUDA Graph 建立均在计时外。

各项使用 CUDA events 计时，每个 graph 包含 5 次调用，每轮 replay 20 次，5 轮取中位数，
每轮轮换方案顺序。四条完整路径在计时前后均通过
`abs(error) <= 0.002 + 0.002 * abs(FP32 reference)` 校验并拒绝 NaN/Inf。

- [`h100_sparse24_pipeline_4096.json`](h100_sparse24_pipeline_4096.json)：环境、配置、完整流程与阶段逐轮耗时、12 项数值校验。
- [`h100_sparse24_pipeline_4096.csv`](h100_sparse24_pipeline_4096.csv)：14 项计时汇总。
- [`benchmark_sparse24_pipeline.py`](../../../scripts/benchmark_sparse24_pipeline.py)：复用预处理补测的 C ABI，测量四条完整流程。
- 本机 `outputs/sparse24_supplement_20261130T090532Z/pipeline_4096/` 保留 TileLang FP16 输出变体、生成的 CUDA 源码和执行脚本快照。

在上文准备好的隔离依赖及 bridge 基础上，用新的输出目录复现：

```bash
PYTHONPATH="$SPARSE24_RUN/deps" \
LD_PRELOAD="$PWD/$SPARSE24_RUN/deps/nvidia/cu13/lib/libcusparseLt.so.0" \
python scripts/benchmark_sparse24_pipeline.py \
  --output-dir "$SPARSE24_RUN/pipeline_4096" \
  --library "$SPARSE24_RUN/results/sparse24_library_bridge.so" \
  --tilelang-compressor /path/to/tilelang/examples/gemm_sp/sparse_utils.py \
  --tilelang-gemm-example /path/to/tilelang/examples/gemm_sp/example_gemm_sp.py \
  --shape 4096x4096x4096 --iterations 20 --repeats 5
```

## 本轮 PTX 和实际 kernel 对照

本轮导出目录为 `outputs/sparse24_supplement_20261130T090532Z/ptx_093400/`，
[`ptx_summary.json`](ptx_summary.json) 保存文件哈希、入口名称、静态 opcode 汇总和来源。
PTX 的静态指令条数不等于动态执行次数；PTX 是虚拟指令，GPU 实际机器指令需看 SASS。

| 阶段／项目 | 本轮取得的内容 | 来源和限制 |
| --- | --- | --- |
| cuSPARSELt 剪枝 | `cusparselt_prune.ptx` | 从 0.10.0 库的 SM90 PTX 提取；包含本次 FP16 STRIP 对应模板 |
| cuSPARSELt 压缩 | `cusparselt_compress.ptx` | 库内 SM80 PTX 模块，包含本次 FP16 compressor；Hopper metadata reorder 对应入口仅含 `ret`，不能用于分析实际重排 |
| cuSPARSELt GEMM | `cusparselt_selected_gemm.sass` | 本次选中 kernel 未出现在库的 SM90 PTX 模块中，改为按函数名导出实际 SASS |
| CUTLASS 压缩和 GEMM | `cutlass_hopper.ptx` | 从完整流程实际使用的 bridge 二进制提取 SM90a PTX |
| TileLang 压缩 | `tilelang_compress.ptx` | 同一 4096 specialization，使用 `export_ptx` 从生成源码重新编译 |
| TileLang GEMM | `tilelang_gemm.ptx` | 同一 FP16 输出变体及 tile 配置，使用 `export_ptx` 重新编译 |
| PyTorch 编译剪枝 | `torch_prune_candidate0.ptx`、`torch_prune_candidate1.ptx` | 相同 4096² `compare_strip` 函数的 Triton 重编译候选；不据此认定此前计时选择了哪个候选 |
| CUTLASS Blackwell GEMM | `cutlass_blackwell_sm100a.ptx` | 官方示例 83 离线编译至 SM100a，**未在 B 系列 GPU 执行** |

CUTLASS 和 TileLang 的 Hopper GEMM 均包含：

```text
wgmma.mma_async.sp.sync.aligned.m64n128k32.f32.f16.f16
```

Blackwell 离线编译包含 `tcgen05.mma.sp.cta_group::2.kind::f16`。
cuSPARSELt 本次实际 GEMM 的 SASS 包含 `HGMMA.SP.REGOFFSET.64x256x32.F32`。
库中导出的剪枝和压缩 PTX 则以比较、选择、移位、位运算和数据搬运为主；它们的模块中
没有稀疏矩阵乘指令。

`cusparselt_executed_kernel_names.json` 保存单次 API 调用的 profiler kernel 名称，
对应 `pruning_kernel<64,8,...,0,false,__half>`、
`compressSparseTensor_4_2<__half,false,false,true>`、
`hopperSparseMetaDataReorder<2,false>` 及本次默认 GEMM。
相关 PTX 模板与运行时名称匹配，不代表 PTX 与实际执行 SASS 的每条指令一一对应。

从已有二进制提取 PTX 可使用以下命令；应在新的导出目录中执行：

```bash
cuobjdump --list-ptx /path/to/sparse24_library_bridge.so
cuobjdump --extract-ptx all /path/to/sparse24_library_bridge.so
cuobjdump --list-ptx /path/to/libcusparseLt.so.0
cuobjdump --extract-ptx .sm_90.ptx /path/to/libcusparseLt.so.0
cuobjdump --extract-ptx .sm_80.ptx /path/to/libcusparseLt.so.0
```

上述目录还保留了导出 TileLang／PyTorch 的脚本、Blackwell 编译命令和日志。
PyTorch 流程里的 `_cslt_compress`、`_cslt_sparse_mm` 仍调用 cuSPARSELt，不是另一套独立 PTX。

## 相同操作的 PTX 实现差异

本节只比较执行逻辑。完整记录见 [`ptx_comparison.json`](ptx_comparison.json)，
逐 kernel 的节选位于上述 PTX 导出目录的 `comparison/` 下；这些节选用于阅读，
可能依赖原模块里的声明，不能直接视为独立可编译文件。

### STRIP 剪枝：目标相同，选择算法不同

cuSPARSELt 本轮 FP16 STRIP 入口的 PTX 先取四个值的绝对值、转换到 FP32，再计算
`s0+s1、s0+s2、s0+s3、s1+s2、s1+s3、s2+s3` 六个组合分数，以比较／选择链找出最大组合。
选择链同时维护 `3、5、9、6、10、12` 六种临时保留掩码，最后按掩码保留原值、其余写零。
这些四位保留掩码不是压缩 GEMM 最终使用的位置元数据编码。

PyTorch 的编译实现对每个元素做两两幅度比较，累计其排名，保留排名达到前二的元素。
PTX 中可以看到 `setp`、`selp` 和成对累计比较结果的 `add.s16x2`；部分绝对值处理使用
`abs.f16x2`。两者对有限输入实现相同的 top-2 幅度目标，但等幅值时可能保留不同位置。

以 `[-1,4,-3,2]` 为例：库实现计算六个组合的分数为 `[5,4,3,7,6,5]`，选中位置 1、2；
编译实现得到排名 `[0,3,2,1]`，保留排名至少为 2 的位置，最终都输出 `[0,4,-3,0]`。

数据搬运也不同：该 cuSPARSELt 入口有向量 global load、shared 暂存与向量写回；
当前 PyTorch 候选采用带谓词的 FP16 加载，并在寄存器中做成对处理和选择。

### 压缩：共同任务相同，布局组织不同

| 实现 | 从本轮 PTX 观察到的路径 |
| --- | --- |
| cuSPARSELt | 根据运行时参数计算地址，判断非零，移位／位运算更新元数据并写出；随后独立启动元数据重排 kernel |
| CUTLASS | global 数据进入 shared，逐组查非零并生成元数据，再按目标布局整理并写回 global |
| TileLang | 向量加载后按固定局部分组处理，计数非零、补齐不足两个值的编码，通过移位和 OR 组合位置字段，写出数值与自然行主序元数据 |

共同逻辑均为“已剪枝输入 → 找保留位置 → 打包值和元数据”；元数据布局、线程分工及
global/shared/local 的组织不同，不能要求输出 buffer 逐字节相同，也不能直接跨实现消费。

需要限定此前的导出结论：cuSPARSELt 的 `hopperSparseMetaDataReorder<2,false>` 虽然
存在于导出的 PTX，但函数体只有 `ret`，是空壳。**不能用它分析实际 Hopper 重排逻辑**。

### GEMM：矩阵指令相同，搬运和流水不同

本轮 CUTLASS 和 TileLang 都包含
`wgmma.mma_async.sp.sync.aligned.m64n128k32.f32.f16.f16`。
CUTLASS 路径含 3D TMA 与 cluster multicast；TileLang 路径含 2D TMA、CTA shared
缓冲和 `ld.shared.u16` 元数据读取。矩阵乘原语相同，周围的 tile 映射、元数据搬运、
循环展开和同步组织不同。cuSPARSELt 本轮 Hopper GEMM 缺少可比较的对应 PTX。

此外，导出文件的 PTX 版本和目标架构并不一致：cuSPARSELt 剪枝为 9.2 / SM90，
压缩为 9.4 / SM80；CUTLASS、TileLang 为 9.0 / SM90a；PyTorch 为 8.7 / SM90a。
所以不能把文本层面的全部差异都归因于算法本身。

## SASS 数据与复现

[`preprocess_summary.json`](preprocess_summary.json) 保存所有采集命令、验证结果、kernel 名称和
逐 opcode 计数；旁边的 `strip_*.sass.csv`、`tile_*.sass.csv`、`compress_*.sass.csv` 保存逐 PC SASS。
完整 report 在本机 `outputs/sparsification_research/*.ncu-rep`。

从仓库根目录编译：

```bash
mkdir -p outputs/sparsification_repro
nvcc -O3 -std=c++17 -arch=sm_90a -lineinfo \
  -I/opt/sglang/lib/python3.12/site-packages/nvidia/cusparselt/include \
  scripts/profile_cusparselt_preprocess.cu \
  -L/opt/sglang/lib/python3.12/site-packages/nvidia/cusparselt/lib \
  -l:libcusparseLt.so.0 -Xlinker -rpath \
  -Xlinker /opt/sglang/lib/python3.12/site-packages/nvidia/cusparselt/lib \
  -o outputs/sparsification_repro/profile_cusparselt_preprocess
```

按下列命令分别用 `strip`、`tile`、`compress` 运行，并给各自的新 report 路径：

```bash
ncu --profile-from-start off --clock-control none --cache-control none \
  --section LaunchStats --section InstructionStats \
  --metrics sass__inst_executed_per_opcode_with_modifier_all,thread_inst_executed_true,sm__inst_executed_pipe_tensor.sum \
  --export outputs/sparsification_repro/strip \
  outputs/sparsification_repro/profile_cusparselt_preprocess \
  --m=4096 --k=4096 --mode=strip
```

采集 report 后，可通过 `scripts/profile_cusparselt_sass.py` 中的 `export_report` 辅助函数导出逐 PC 数据。
这里没有将插桩后的执行时间作为预处理性能结论。
