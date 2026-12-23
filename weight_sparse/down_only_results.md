# down_proj-only 权重稀疏实验

最新的 [BF16 cuSPARSELt 调优与低精度 Split-K=3 测速](down_dispatch_results.md)使用相同 checkpoint。下文的 xhigh 评分及历史计时保留各自的实现版本。

## 实验范围

实验对象是 Qwen3.8-27B 的 MLP `down_proj`。`gate_proj` 和 `up_proj` 保持 dense。BF16 的 `down_proj` 使用 SparseGPT 生成 2:4 权重，并由 cuSPARSELt 执行。BF16 checkpoint 位于 `../model/Qwen3.8-27B-BF16-MLP-Down-SparseGPT-2of4`。

BF16 六项 xhigh 精度 benchmark 使用 GPU 0–3。FP8、NVFP4 的 down-only checkpoint 也已生成，路径分别为 `../model/Qwen3.8-27B-FP8-MLP-Down-SparseGPT-2of4` 和 `../model/Qwen3.8-27B-NVFP4-MLP-Down-SparseGPT-pair4of8`。低精度 checkpoint 的六项任务评分见下表。

## BF16 六项 xhigh 精度 benchmark

| 任务 | Dense | down-only | 差值 |
|---|---:|---:|---:|
| ifbench | 80.667 | 75.333 | -5.334 |
| gpqa | 88.384 | 78.788 | -9.596 |
| realworldqa | 83.268 | 82.614 | -0.654 |
| erqa | 65.250 | 62.500 | -2.750 |
| lcb | 89.953 | 84.550 | -5.403 |
| omni | 89.994 | 88.919 | -1.075 |
| 平均 | **82.919** | **78.784** | **-4.135** |

共 4,073 条样本，六项均完成生成和评分。完整结果见 `eval38/summary_weight24_down_only.json`，服务和样本审计见 `eval38/audit_weight24_down_only.json`。

## FP8 和 NVFP4 单独稀疏 down_proj 的六项 xhigh 任务精度

Qwen3.8-27B 每种精度完成 4,073 条样本，使用同精度 Dense 的既有 xhigh 结果。64 层只对 `down_proj` 做 SparseGPT 权重稀疏，FP8 使用 2:4，NVFP4 使用成对 4:8。两者均采用 CUTLASS 稀疏 GEMM，1–64 行使用 `split2_acc`，超过 64 行用原稀疏实现。两组的 `gate_up_proj` 均走稠密 GEMM，稀疏 checkpoint 重新量化过 gate/up，差值反映整个 checkpoint 的变化。

| 任务 | 样本数 | FP8 Dense | FP8 稀疏 | 差值 (pp) | NVFP4 Dense | NVFP4 稀疏 | 差值 (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| IFBench Strict | 300 | 79.333 | 73.333 | -6.000 | 80.000 | 58.333 | -21.667 |
| GPQA Diamond | 198 | 88.384 | 76.768 | -11.616 | 86.364 | 58.586 | -27.778 |
| RealWorldQA | 765 | 83.399 | 82.222 | -1.177 | 82.876 | 80.261 | -2.615 |
| ERQA | 400 | 64.000 | 62.750 | -1.250 | 64.250 | 58.000 | -6.250 |
| LiveCodeBench v6 | 1,055 | 91.469 | 84.550 | -6.919 | 89.668 | 50.427 | -39.241 |
| OmniDocBench 1.5 | 1,355 | 91.167 | 89.119 | -2.048 | 88.081 | 87.876 | -0.205 |
| **六项等权平均** | 4,073 | 82.959 | 78.124 | -4.835 | 81.873 | 65.581 | -16.293 |

分数以 100 为满分，差值为稀疏减 Dense，单位为百分点。IFBench 采用 Strict。OmniDocBench 使用文本、表格和公式三项的综合分。六项平均按上表各项分数等权计算，先求差再四舍五入。

### 生成长度与空答

| 任务 | FP8 Dense 触顶 | FP8 稀疏触顶 | FP8 稀疏空答 | NVFP4 Dense 触顶 | NVFP4 稀疏触顶 | NVFP4 稀疏空答 |
|---|---:|---:|---:|---:|---:|---:|
| IFBench Strict | 2 | 3 | 2 | 0 | 9 | 9 |
| GPQA Diamond | 8 | 8 | 8 | 10 | 21 | 21 |
| RealWorldQA | 0 | 0 | 0 | 0 | 0 | 0 |
| ERQA | 0 | 0 | 0 | 0 | 0 | 0 |
| LiveCodeBench v6 | 7 | 21 | 21 | 9 | 133 | 133 |
| OmniDocBench 1.5 | 0 | 2 | 2 | 1 | 0 | 1 |

触顶与空答可能重叠。所有样本均保留并按原规则评分。LiveCodeBench 的生成上限为 131,072 tokens，其他任务为 65,536。每题采样一次，温度 1.0、top-p 0.95、top-k 20。两种精度均使用 FP8 Attention 和 FP8 KV 缓存。逐题核验样本 ID、目标答案、采样参数和 Attention 配置，逐个推理实例核验模型路径、稀疏投影及 64 层调用记录。

### NVFP4 输出检查

NVFP4 的 LiveCodeBench 有 133/1,055 条生成达到上限，均为空答，Dense 有 9 条触顶。即使假设 133 条空答全部通过，也无法弥补与 Dense 的通过数差距。IFBench 上缺少 `</think>` 标记的输出从 Dense 的 3/300 增至 82/300，其中稀疏版仍有 21 条通过 Strict。缺少标记不等同于空答，也不能单独据此判断降分原因。

- FP8 的[分数](../eval38/summary_weight24_fp8_down_only.json)和[审计](../eval38/audit_weight24_fp8_down_only.json)。
- NVFP4 的[分数](../eval38/summary_weight24_nvfp4_down_only.json)和[审计](../eval38/audit_weight24_nvfp4_down_only.json)。

## BF16 Kernel 和模型精度校验

64 层的 64 个 `down_proj` 均已修改，每个 K 方向 4 元组有 2 个非零值，128 个 `gate/up_proj` 保持字节级不变。此前记录的 WikiText PPL 6.6305 来自联合剪枝，本轮未测 down-only 的 PPL。

在 B200 上，dense 和 sparse GEMM 使用相同的已剪枝 BF16 权重和输入。每张 CUDA Graph 依次执行第 0–7 层的 down GEMM，避免反复访问同一份压缩权重。预热后交替测量两条路径，各取 40 次的中位数除以 8。权重压缩和 gate/up 计算均在计时之外。加速比为 dense 耗时除以 sparse 耗时，相对 L2 误差在第 0 层计算。

| 输入行数 | Dense (µs) | Sparse (µs) | 加速比 | 相对 L2 误差 |
|---:|---:|---:|---:|---:|
| 1 | 31.872 | 33.928 | 0.939× | 4.85e-5 |
| 64 | 36.396 | 31.544 | 1.154× | 6.79e-5 |
| 257 | 53.762 | 65.226 | 0.824× | 3.87e-4 |

原先单层重复测量的 batch 64 加速约 16%，轮换权重后仍有 15.38%。batch 1 原先的 2.18% 提升没有复现。详见 [kernel 结果](check_down_only.json)和[联合剪枝模型验证](validation/summary.json)。

## 低精度 down_proj 优化后的 SGLang 效率

单卡 B200、TP=1。SGLang `one_batch_server` 一次提交 64 个请求，每请求输入 9,006 个随机 token，固定输出长度，忽略 EOS。各组均无提前停止，实测解码批次均为 63+1。按精度与长度逐组核对上下文和 KV 容量，复用先前 Dense 与优化前的数据，优化后各测一次。表内 tok/s 为全部输入与输出 token 数除以整批耗时，平均值为四个长度的变化率算术平均。

| 精度 | 输出长度 | Dense | 优化前 | 优化后 | 相对 Dense | 相对优化前 |
|---|---:|---:|---:|---:|---:|---:|
| FP8 | 4,096 | 7,803.05 | 7,379.76 | 7,899.08 | +1.23% | +7.04% |
| FP8 | 8,192 | 5,433.23 | 5,135.65 | 5,487.54 | +1.00% | +6.85% |
| FP8 | 16,384 | 3,974.29 | 3,738.76 | 4,011.53 | +0.94% | +7.30% |
| FP8 | 32,768 | 3,019.21 | 2,879.05 | 3,075.71 | +1.87% | +6.83% |
| NVFP4 | 4,096 | 9,448.68 | 9,162.86 | 9,667.18 | +2.31% | +5.50% |
| NVFP4 | 8,192 | 6,503.09 | 6,326.58 | 6,668.00 | +2.54% | +5.40% |
| NVFP4 | 16,384 | 4,703.84 | 4,559.26 | 4,771.08 | +1.43% | +4.65% |
| NVFP4 | 32,768 | 3,526.44 | 3,438.94 | 3,582.76 | +1.60% | +4.18% |

- FP8 整体吞吐相对 Dense 平均 **+1.26%**，相对原稀疏实现平均 **+7.00%**。32K 时整批耗时从 928.62 s 降至 869.24 s，其中最后一个请求收到首 token 后的耗时从 261.28 s 降至 226.52 s。
- NVFP4 整体吞吐相对 Dense 平均 **+1.97%**，相对原稀疏实现平均 **+4.93%**。32K 时整批耗时从 777.43 s 降至 746.22 s，其中最后一个请求收到首 token 后的耗时从 191.84 s 降至 173.48 s。

### 优化后的延迟和输出吞吐

输出吞吐为全部输出 token 数除以整批耗时。末段耗时为整批耗时减去最后请求 TTFT，包含最后一个请求单独解码的时间。

| 精度 | 输出长度 | 输出 tok/s | 整批耗时 (s) | 最后请求 TTFT (s) | 末段耗时 (s) | KV 容量 |
|---|---:|---:|---:|---:|---:|---:|
| FP8 | 4,096 | 2,469.44 | 106.16 | 77.31 | 28.84 | 871,296 |
| FP8 | 8,192 | 2,613.91 | 200.58 | 143.13 | 57.45 | 1,133,440 |
| FP8 | 16,384 | 2,588.61 | 405.07 | 292.47 | 112.61 | 1,657,728 |
| FP8 | 32,768 | 2,412.62 | 869.24 | 642.72 | 226.52 | 2,706,304 |
| NVFP4 | 4,096 | 3,022.19 | 86.74 | 65.25 | 21.49 | 871,296 |
| NVFP4 | 8,192 | 3,176.20 | 165.07 | 122.30 | 42.76 | 1,133,440 |
| NVFP4 | 16,384 | 3,078.75 | 340.59 | 254.59 | 85.99 | 1,657,728 |
| NVFP4 | 32,768 | 2,810.36 | 746.22 | 572.74 | 173.48 | 2,706,304 |

### 实现及校验

输入 1–64 行时，融合 SwiGLU 与输入量化，激活按 16 行对齐。沿 K 把 17,408 个通道等分成两段，使用一次 CUTLASS 批量稀疏 GEMM，并以 FP32 归约后输出 BF16。超过 64 行沿用原稀疏实现。额外保留分段压缩布局。

微测轮换第 28–35 层的真实稀疏权重，使用随机 BF16 gate/up 输出。对 1、8、16、17、32、63、64 行输入分别比较原版、仅融合、Split-K=2 和 Split-K=4，CUDA Graph 预热后取 30 轮中位数。两种精度均以 Split-K=2 最快。另用全部 64 层校验 1、17、64 行输入。

- FP8 的 SwiGLU、量化和稀疏 down 合计耗时为 1 行 41.25 → 22.78 µs、64 行 41.88 → 24.27 µs。64 层相对原稀疏实现的最大相对 L2 误差为 2.64e-04。32K 服务捕获 CUDA Graph 后可用显存减少 2.74 GB。
- NVFP4 的 SwiGLU、量化和稀疏 down 合计耗时为 1 行 27.58 → 15.57 µs、64 行 28.52 → 17.19 µs。64 层相对原稀疏实现的最大相对 L2 误差为 6.55e-05。32K 服务捕获 CUDA Graph 后可用显存减少 1.45 GB。

两种精度的独立 SGLang GPU trace 均确认预填充和每张解码图有 64 次 down 稀疏 GEMM，每张解码图还各有 64 次融合输入处理及 FP32 归约。计时期间关闭 profiler。稀疏 checkpoint 的 gate/up 已重新量化，和原 Dense 权重可能有差异。算子误差仅描述优化前后的数值差异。六项 xhigh 任务评分见上文低精度任务精度表。

- FP8 的 [SGLang 结果](../eval38/perf_sglang_lengths/fp8_down_only_split2_acc.json)、[微测](bench_down_fp8.json)、[64 层校验](checks_tuned_fp8_down_only.json)和 [GPU trace](inference_trace_fp8_down_only_split2_acc.json)。
- NVFP4 的 [SGLang 结果](../eval38/perf_sglang_lengths/nvfp4_down_only_split2_acc.json)、[微测](bench_down_nvfp4.json)、[64 层校验](checks_tuned_nvfp4_down_only.json)和 [GPU trace](inference_trace_nvfp4_down_only_split2_acc.json)。

## BF16 与低精度优化前的 SGLang 效率

32k 输出时，单独稀疏 `down_proj` 相对同精度 Dense 的整体吞吐变化为 BF16 **+1.66%**、FP8 **−4.64%**、NVFP4 **−2.48%**。BF16 的两组解码批次均为 35+29，FP8 和 NVFP4 均为 63+1。32k 的 Dense 和 down-only 分别使用 GPU 2 和 3（BF16）、4 和 5（FP8）、6 和 7（NVFP4）。

单卡 B200，TP=1。SGLang `one_batch_server` 一次提交 64 个请求，每请求输入 9,006 个随机 token，忽略 EOS。每组均完成规定的输出长度，无提前停止。只有同精度、同长度的两次运行具有相同的 KV 容量和解码批次时才计算差值。

### 端到端吞吐

吞吐单位为 tok/s。端到端输出吞吐用全部输出 token 除以整批耗时，整体吞吐还计入输入 token。两者的变化率均按 Dense 耗时除以 down-only 耗时再减 1 计算。正值表示 down-only 更快。

| 精度 | 输出长度 | 解码批次 | Dense 输出 | down-only 输出 | Dense 整体 | down-only 整体 | 变化 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 4,096 | 63+1 | 1,684.94 | 1,685.36 | 5,389.67 | 5,391.02 | +0.03% |
| BF16 | 8,192 | 63+1 | 1,767.78 | 1,768.41 | 3,711.21 | 3,712.55 | +0.04% |
| BF16 | 16,384 | 57+7 | 1,669.24 | 1,696.64 | 2,586.79 | 2,629.25 | +1.64% |
| BF16 | 32,768 | 35+29 | 1,521.31 | 1,546.56 | 1,939.43 | 1,971.61 | +1.66% |
| FP8 | 4,096 | 63+1 | 2,439.42 | 2,307.09 | 7,803.05 | 7,379.76 | -5.42% |
| FP8 | 8,192 | 63+1 | 2,588.03 | 2,446.29 | 5,433.23 | 5,135.65 | -5.48% |
| FP8 | 16,384 | 63+1 | 2,564.58 | 2,412.60 | 3,974.29 | 3,738.76 | -5.93% |
| FP8 | 32,768 | 63+1 | 2,368.30 | 2,258.36 | 3,019.21 | 2,879.05 | -4.64% |
| NVFP4 | 4,096 | 63+1 | 2,953.88 | 2,864.53 | 9,448.68 | 9,162.86 | -3.03% |
| NVFP4 | 8,192 | 63+1 | 3,097.64 | 3,013.57 | 6,503.09 | 6,326.58 | -2.71% |
| NVFP4 | 16,384 | 63+1 | 3,035.35 | 2,942.06 | 4,703.84 | 4,559.26 | -3.07% |
| NVFP4 | 32,768 | 63+1 | 2,766.18 | 2,697.54 | 3,526.44 | 3,438.94 | -2.48% |

### 延迟与 KV 容量

延迟为整批耗时，TTFT 为最后一个请求得到首个 token 所需的时间，均以秒计。

| 精度 | 输出长度 | KV 容量 (tokens) | Dense 延迟 | down-only 延迟 | Dense TTFT | down-only TTFT |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 4,096 | 871,296 | 155.58 | 155.54 | 113.76 | 113.39 |
| BF16 | 8,192 | 1,133,440 | 296.58 | 296.47 | 213.04 | 212.28 |
| BF16 | 16,384 | 1,473,728 | 628.18 | 618.03 | 410.66 | 403.62 |
| BF16 | 32,768 | 1,473,728 | 1,378.51 | 1,356.01 | 730.04 | 717.66 |
| FP8 | 4,096 | 871,296 | 107.46 | 113.63 | 78.49 | 80.84 |
| FP8 | 8,192 | 1,133,440 | 202.58 | 214.32 | 144.98 | 149.02 |
| FP8 | 16,384 | 1,657,728 | 408.87 | 434.63 | 293.78 | 304.85 |
| FP8 | 32,768 | 2,706,304 | 885.51 | 928.62 | 659.59 | 667.34 |
| NVFP4 | 4,096 | 871,296 | 88.75 | 91.51 | 66.85 | 67.37 |
| NVFP4 | 8,192 | 1,133,440 | 169.25 | 173.98 | 125.72 | 125.87 |
| NVFP4 | 16,384 | 1,657,728 | 345.45 | 356.41 | 257.98 | 259.94 |
| NVFP4 | 32,768 | 2,706,304 | 758.14 | 777.43 | 585.75 | 585.59 |

### 测试说明

- 64 层 `gate_up_proj` 使用稠密 GEMM。BF16 的 `down_proj` 用 cuSPARSELt 2:4，FP8 和 NVFP4 用 CUTLASS baseline，分别为 2:4 和成对 4:8。两种低精度配置均使用 FP8 Attention 和 KV 缓存。低精度稀疏模型重新量化了稠密 gate/up，本表仅评估效率。
- 32k 为每请求生成 32,768 个 token，服务上下文为 43,008。每个配置共输出 2,097,152 个 token。其他长度的服务上下文为 40,960。
- BF16 的 4k、8k 和复测后的 16k 沿用已校验的结果。FP8、NVFP4 的 4k、8k、16k 复用已核对的同精度 Dense 基线。三种精度的 32k 均重新测量 Dense 和 down-only。每组取一次有效测量，小幅变化可能受运行波动影响。
- SGLang 原始 `output_throughput` 从最后一个请求获得首个 token 时才开始计时，分批时会高估端到端速率。上表采用 `end_to_end_output_throughput`，CSV 和 JSON 同时保留原始字段。

### 原 16k 结果为何作废

- 原 down-only 运行在加载权重前只有 88.58 GB 可用显存，dense 有 177.61 GB。两者加载权重都用了 51.05 GB。SGLang 将前者的 KV 容量下调至 219,328 tokens，每次只跑 8 个请求。此前的 920.10 tok/s 和 −63.72% 来自这个不匹配的对照。
- 原脚本在新测完成后误读了全 MLP 权重稀疏的 `bf16_weight_16384.jsonl`。旧汇总中的 2,788.11 tok/s 也不属于 down-only。
- 本次 SGLang 的 `output_throughput` 分子包含全部输出，分母从最后一个请求拿到首 token 时才开始计时。分批时，前面批次的输出被计入，耗时却被排除。表格改用 `end_to_end_output_throughput`，原始字段保留供审计。

配对结果和日志文件名见 [BF16](../eval38/perf_sglang_lengths/bf16_down_only.json)、[FP8](../eval38/perf_sglang_lengths/fp8_down_only.json) 和 [NVFP4](../eval38/perf_sglang_lengths/nvfp4_down_only.json)。另见 [BF16 推理 trace](inference_trace_down_only.json)。

## 实验命令记录

以下命令使用测试时的本地评测脚本和模型。低精度 down-only 需要对应的调度和 kernel 改动，本次结果归档只包含文档与数据。

```bash
Q38_DOWN_ONLY=1 CUDA_VISIBLE_DEVICES=5 python weight_sparse/prune.py
Q38_DOWN_ONLY=1 CUDA_VISIBLE_DEVICES=0 python weight_sparse/check_down_only.py
Q38_DOWN_ONLY=1 Q38_WEIGHT_KIND=bf16 Q38_GPUS=0,1,2,3 \
  python eval38/queue_weight24.py
# 低精度六项 xhigh 评测、判题和审计。以下为固定 GPU 分组示例。
Q38_DOWN_ONLY=1 Q38_WEIGHT_IMPL=split2_acc Q38_GPUS=2,4,6 \
  bash eval38/schedule_weight_low.sh fp8 &
fp8_job=$!
Q38_DOWN_ONLY=1 Q38_WEIGHT_IMPL=split2_acc Q38_GPUS=3,5,7 \
  bash eval38/schedule_weight_low.sh nvfp4
wait "$fp8_job"
# 在空闲卡上依次复测原版。去掉 Q38_BENCH_FRESH=1 可复用通过校验的结果。
for kind in bf16 fp8 nvfp4; do
  Q38_WEIGHT_IMPL=baseline Q38_DOWN_ONLY=1 Q38_WEIGHT_KIND="$kind" Q38_BENCH_GPU=5 Q38_BENCH_FRESH=1 \
    /opt/sglang/bin/python eval38/perf_sglang_lengths.py "$kind"
done

# 使用同一份稀疏权重和 Dense 对照，单独运行优化版，按实现区分结果文件。
(
  export Q38_DOWN_ONLY=1 Q38_WEIGHT_IMPL=split2_acc CUDA_VISIBLE_DEVICES=5
  /opt/sglang/bin/python -m weight_sparse.check_tuned
  for kind in fp8 nvfp4; do
    export Q38_WEIGHT_KIND="$kind"
    /opt/sglang/bin/python -m weight_sparse.bench_down_low "$kind"
    Q38_BENCH_GPU=5 Q38_ONLY_VARIANT=weight Q38_BENCH_FRESH=1 \
      /opt/sglang/bin/python eval38/perf_sglang_lengths.py "$kind"
    Q38_GPU=5 /opt/sglang/bin/python eval38/perf_weight24.py --trace-only
  done
)
```
