# SparseGEMM

B200/SM100 上的结构化稀疏 GEMM、Qwen3.8-27B MLP 激活与权重稀疏、以及 FA4 Attention 稀疏实验归档。
仓库同时保存 kernel 源码、数值校验、SASS 摘录、CUDA Graph benchmark 和 SGLang 集成记录。

## 实验报告

**[Qwen3.8-27B 稀疏推理实验总表](eval38/qwen38_xhigh_results.md)** 对照官方分数与本地 Dense，分列 Attention 激活、MLP 激活、gate/up/down 联合权重和仅 down 权重四组实验的六项 xhigh 得分与 SGLang 效率。

- [down_proj 权重稀疏与 MLP 激活稀疏对比](eval38/mlp_down_comparison.md)汇总 BF16、FP8、NVFP4 相对 Dense 的六项 xhigh 分数与 SGLang 端到端吞吐。
- [down_proj 权重稀疏调优](weight_sparse/down_dispatch_results.md)记录 4K 至 32K 的吞吐、延迟、算子计时和稀疏 GEMM 调用校验。
- [联合权重稀疏与 Attention 实验](eval38/qwen38_xhigh_sparse_comparison.md)涵盖同时剪枝 gate/up 和 down 的结果及两种 Attention 稀疏实现。

## 项目索引

| 目录 | 内容 | 主要入口 |
| --- | --- | --- |
| `b200/` | cuSPARSELt、CUTLASS、TileLang 的 B200 稀疏 GEMM 对比与 SASS 分析 | `b200/README.md` |
| `mlp_sparse/` | Qwen MLP 激活稀疏，支持 BF16、FP8、NVFP4 | `mlp_sparse/fused.cu`、`mlp_sparse/README.md` |
| `weight_sparse/` | gate/up/down 权重稀疏、SparseGPT、Split-K kernel | `weight_sparse/wgemm*.cu`、`weight_sparse/README.md` |
| `fa4_sparse/` | FA4 Attention 在线 2:4 稀疏、分页 KV、BF16/FP8 | `fa4_sparse/native.py`、`fa4_sparse/paged.py` |
| `compare_sparse/` | FA4、TritonM、Dense Attention 的单层和整图对照 | `compare_sparse/README.md` |
| `eval38/` | Qwen3.8-27B xhigh benchmark、服务日志和汇总报告 | [稀疏推理实验总表](eval38/qwen38_xhigh_results.md) |

## 当前 MLP kernel

`mlp_sparse/fused.cu` 将 SwiGLU、稳定 Top-2 选择、激活量化、2:4 元数据生成和稀疏 `down_proj` 放入一次 cooperative CUDA launch。

- BF16 使用单 SM 和多种双 SM cluster 分块。
- FP8 使用 MXFP8 稀疏 MMA。
- NVFP4 使用块缩放 NVFP4 稀疏 MMA。
- `MLP_SPARSE_SPLIT_K=2` 为低精度小 batch 提供 K 维分段归约。
- 小 batch 使用 `split_grid`，减少无效 CTA 参与同步。

常用校验和 benchmark：

```bash
CUDA_VISIBLE_DEVICES=5 python -m mlp_sparse.check
CUDA_VISIBLE_DEVICES=5 python -m mlp_sparse.bench_tuned
CUDA_VISIBLE_DEVICES=5 python -m mlp_sparse.bench_v3
CUDA_VISIBLE_DEVICES=5 python -m mlp_sparse.bench_v4
```

## 当前 FA4 Attention kernel

`fa4_sparse/native.py` 在寄存器中执行 2:4 选择和元数据编码，使用 `tcgen05.mma.sp` 执行稀疏 PV。
`fa4_sparse/paged.py` 和 `fa4_sparse/balanced.py` 支持分页 KV、PackGQA、变长 decode 和大 batch 负载均衡。
`fa4_sparse/lookahead.py` 提供 FP8 decode 的 QK/PV 分块流水线。

常用校验和 benchmark：

```bash
CUDA_VISIBLE_DEVICES=5 python -m fa4_sparse.test_online
CUDA_VISIBLE_DEVICES=5 python -m fa4_sparse.test_paged
CUDA_VISIBLE_DEVICES=5 python -m fa4_sparse.bench_paged
CUDA_VISIBLE_DEVICES=5 python -m compare_sparse.check_scheduled
```

## 运行环境

- NVIDIA B200，SM100
- CUDA 13.0
- Python 环境通常为 `/opt/sglang/bin/python`
- 依赖 SGLang、FlashInfer、flash-attn-4、nvidia-cutlass-dsl 和 Triton
- MLP/FA4 的完整模型路径依赖本机 Qwen3.8-27B 权重，不随仓库提交

## Git 同步

```bash
git remote add origin https://github.com/L-hongbin/SparseGEMM.git
git add -A
git commit -m "archive sparse GEMM kernels and benchmarks"
git push -u origin main
```

评测日志可能包含本机路径、端口和运行环境信息。公开仓库同步前请检查这些文件。

## 历史 H100 结果

这份记录归档同一轮测试中各尺寸最快的稠密、稀疏方案。四组尺寸的稀疏赢家均为
**经过算法搜索的 cuSPARSELt**。“最快”仅指本轮已测试方案，不代表所有可能实现的全局最优。

## 实验文档索引

本页保存 cuSPARSELt 0.8.1 的纯 GEMM 基准。后续 cuSPARSELt 0.10.0、CUTLASS、
TileLang 和 PyTorch 的预处理、完整流程和指令分析分别列在下表中。

| 内容 | 文档 | 数据与说明 |
| --- | --- | --- |
| H100 稠密与 2:4 稀疏 GEMM 对比 | 本页 | 四组尺寸、算法搜索、正确性、复现命令 |
| B200 FP8 / FP4 稠密与稀疏 GEMM | [B200 实测](b200/README.md) | 四组尺寸、吞吐、MFU 与可复现代码 |
| 剪枝和压缩对比 | [预处理实验](sparsification/README.md) | 四组尺寸、四个项目、52 个计时项 |
| 剪枝 → 压缩 → GEMM 完整流程 | [完整流程实验](sparsification/README.md#4096³剪枝压缩gemm-和完整流程) | 同轮 4096³ 分阶段与完整流程实测 |
| 相同操作的 PTX 实现差异 | [PTX 执行逻辑对比](sparsification/README.md#相同操作的-ptx-实现差异) | 组合选择与排名剪枝、压缩布局、GEMM 搬运和同步 |
| GEMM 的实际机器指令 | [SASS 分析](sass/README.md) | HGMMA.SP、元数据读取、计算及输出流程 |
| PTX 文件和来源 | [PTX 索引](sparsification/ptx_summary.json) | 文件哈希、kernel 名称、重编译与提取来源 |

本页 FP16 性能及正确性结果来自 H100 PCIe。B200 的 FP8 / FP4 性能及正确性结果见上表。
历史实验的完整 PTX/SASS 和二进制原存于各文档注明的 `outputs/` 目录。

## 测试条件

- GPU：NVIDIA H100 PCIe，功率上限 350 W；未锁定频率。
- CUDA：13.0，nvcc 13.0.88；cuBLAS 版本字段 `130101`；cuSPARSELt 0.8.1（`801`）。
- CUTLASS：提交 `57e3cfb47a2d9e0d46eb6335c3dc411498efa198`。
- 运算：`D = A × B`，batch=1，alpha=1，beta=0；FP16 输入和输出、FP32 累加。
- 布局：A 为 M×K 行主序，B 为 K×N 列主序，C/D 为 M×N 列主序。
- 输入：使用示例 62 的初始化及 2:4 稀疏化；所有实现接收相同的 A/B。稠密路径也使用这个
  含零的 A，但不利用稀疏结构跳过计算。
- 计时：CUDA events；每个方案预热 20 次，每轮连续运行 30 次，5 轮取中位数；各轮轮换方案顺序。
  只测计划初始化完成后的 GEMM 调用，排除数据生成、剪枝、压缩、内存分配和算法搜索。
- 正确性：所有方案在正式计时前后，对照 FP32 输出参考结果检查，容差为
  `abs(error) <= 0.002 + 0.002 * abs(reference)`，拒绝 NaN/Inf；全部通过。

## 最快结果

稠密赢家取本轮已测稠密方案的最小中位耗时；稀疏赢家取已测稀疏方案的最小中位耗时。
吞吐均按 `2MNK / time` 计算，稀疏吞吐是稠密等效吞吐。

| M×N×K | 最快稠密实现 | 稠密 ms | 稠密 TFLOPS / MFU | 最快 2:4 稀疏 ms | 稀疏等效 TFLOPS / MFU | 稀疏加速比 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4096×4096×4096 | cuBLASLt 搜索 | 0.235183 | 584.39 / 77.3% | 0.190407 | 721.81 / 47.7% | 1.24× |
| 8192×8192×8192 | cuBLASLt 搜索 | 2.045597 | 537.50 / 71.1% | 1.190398 | 923.65 / 61.0% | 1.72× |
| 16384×16384×16384 | cuBLASLt 首选候选 | 16.763342 | 524.72 / 69.4% | 11.119733 | 791.03 / 52.3% | 1.51× |
| 5120×4096×16384 | 默认 cuBLAS | 1.304156 | 526.93 / 69.7% | 0.746997 | 919.94 / 60.8% | 1.75× |

这里的 MFU 是 GEMM 吞吐相对峰值的利用率：稠密分母为 756 TFLOPS，稀疏分母为
1513 等效 TFLOPS；不代表完整模型训练的 MFU。两列分母不同，不能直接用 MFU 判断谁耗时更短。

## 实现与调用路径

代码入口：

- [`scripts/test_cusparselt_cutlass62.py`](../../scripts/test_cusparselt_cutlass62.py)：
  查找依赖、生成示例 62 的 FP16 输出变体、调用 nvcc 编译、运行各尺寸并导出 JSON/CSV。
- [`scripts/compare_cusparselt_cutlass62.cu`](../../scripts/compare_cusparselt_cutlass62.cu)：
  CUDA C++ 基准；`DenseLtPlan` 实现稠密候选搜索，`LtPlan` 实现 cuSPARSELt 压缩、搜索和执行，
  `main` 负责共同输入、FP32 参考校验及统一计时。

| 结果中的 case | 实现 |
| --- | --- |
| `cublas_dense` | `cublasGemmEx`，`CUBLAS_COMPUTE_32F`，`CUBLAS_GEMM_DEFAULT_TENSOR_OP`；通过转置标志解释行主序 A |
| `cublaslt_heuristic` | `cublasLtMatmulAlgoGetHeuristic` 返回的首个通过校验的候选，调用 `cublasLtMatmul` |
| `cublaslt_search` | 对返回的可用候选逐个校验、预热，以 3 轮×5 次计时的中位数选出候选，再独立复测 |
| `cusparselt_default` | 2:4 A 压缩后使用默认 cuSPARSELt plan，调用 `cusparseLtMatmul` |
| `cusparselt_search` | 2:4 A 压缩后调用 `cusparseLtMatmulSearch`，随后复用搜索后的 plan 执行 `cusparseLtMatmul` |
| `cutlass62_dense_fp16_output` / `cutlass62_sparse_fp16_output` | 官方示例 62 的固定配置，仅将输出类型改成 FP16，plan 初始化一次后复用 |

cuSPARSELt 路径先用 `cusparseLtSpMMAPruneCheck` 验证 A，再调用
`cusparseLtSpMMACompressedSize`、`cusparseLtSpMMACompress`，不会重新剪枝改变共同输入。
自有代码负责组织库调用；赢家的 GPU kernel 由 NVIDIA 库提供。

关于如何把任意稠密输入变为合法 2:4 数据，见[剪枝与压缩调研及 H100 SASS 实测](sparsification/README.md)。

CUTLASS 比较项保留官方稀疏 tile `128×128×128`、稠密 tile `128×128×64` 和 cluster `1×2×1`，
没有对这些参数做搜索。原始示例输出为 FP32；为与当前 cuSPARSELt 路径统一精度，生成副本只修改
`ElementC=float` 为 `cutlass::half_t`，不改外部 CUTLASS checkout。本表不混入原始 FP32 输出示例的计时。

## 搜索范围与已保存配置

cuBLASLt 请求最多 64 个候选，每组实际返回 8 个，8 个均通过校验并参与计时。
这是对启发式返回候选的有限搜索，没有穷举所有算法和参数组合。

| M×N×K | 最快稠密候选 index | algo_id | tile_id | stages_id | split_k | 候选 workspace（bytes） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4096×4096×4096 | 3 | 66 | 20 | 35 | 1 | 4 |
| 8192×8192×8192 | 0 | 66 | 23 | 35 | 1 | 4 |
| 16384×16384×16384 | 0（首选） | 66 | 209 | 35 | 1 | 4 |
| 5120×4096×16384 | 默认 cuBLAS，不适用 | — | — | — | — | — |

这些 ID 是当前库版本的枚举值，不是 tile 尺寸或 kernel 名称。cuBLASLt 分配的 workspace
上限为 256 MiB，表中是候选报告的实际需求。cuSPARSELt 搜索后的 workspace 也检查不超过
256 MiB，但没有对其内部搜索空间施加同一套 cuBLASLt preference。

本轮性能归档只保存了 cuSPARSELt 的搜索耗时、最终性能及 workspace，没有保存具体算法 ID。
后续的[独立 SASS profiling](sass/README.md)已记录新一轮搜索的算法 ID、kernel 名称、SASS 和动态计数，
但不能证明它与此前计划完全一致。
重新搜索可能选择不同配置；16384³ 的搜索选中项在最终复测中略慢于首选项，最后一组则是默认
cuBLAS 更快。GPU 频率及测量波动也会影响排名。

## 复现

需要 Hopper GPU、CUDA 开发工具、完整 CUTLASS checkout，以及含头文件和动态库的 cuSPARSELt。
在本次测试机器上从仓库根目录执行，使用新的输出目录：

```bash
/opt/sglang/bin/python scripts/test_cusparselt_cutlass62.py \
  --cutlass-root /data/lihongbin/whls/sgl-kernel-vendor/repo-cutlass \
  --cusparselt-root /opt/sglang/lib/python3.12/site-packages/nvidia/cusparselt \
  --output-dir outputs/dense_sparse_autotune_repro \
  --skip-native \
  --shapes 4096x4096x4096 8192x8192x8192 16384x16384x16384 5120x4096x16384 \
  --iterations 30 --warmup 20 --repeats 5 \
  --dense-candidates 64 --dense-search-rounds 3 --dense-search-iters 5 \
  --workspace-mib 256 --dense-peak 756 --sparse-peak 1513
```

脚本以 `-O3 -std=c++17 --expt-relaxed-constexpr -arch=sm_90a -lineinfo` 编译，
链接 cuBLAS、cuBLASLt、cuSPARSELt。`--skip-native` 仅跳过原始 FP32 输出示例；仍运行全部七个
共同 FP16 输出比较项。省略该选项可额外运行原始示例。迁移机器时修改依赖路径，并使用同一
CUTLASS 提交复现本轮条件。

## 数据归档

- [`h100_pcie_fp16_best.csv`](h100_pcie_fp16_best.csv)：四组尺寸的赢家、性能、加速比和已记录的配置。
- [`h100_pcie_fp16_results.json`](h100_pcie_fp16_results.json)：本轮原始汇总的完整副本，
  包含七种实现的五轮数据、全部稠密候选、搜索/压缩成本、workspace、构建命令、源码 SHA256 和环境信息。
- 本机运行目录为 `outputs/dense_sparse_autotune/`，保留二进制、生成的 CUTLASS 副本和日志；
  `outputs/` 受 Git 忽略规则管理，此处的数据副本用于独立归档本轮结果。
