# down_proj-only 权重稀疏实验

## 实验范围

实验对象是 Qwen3.8-27B 的 MLP `down_proj`。`gate_proj` 和 `up_proj` 保持 dense，`down_proj` 使用 SparseGPT 生成 2:4 权重，并由 cuSPARSELt 执行。BF16 checkpoint 位于 `../model/Qwen3.8-27B-BF16-MLP-Down-SparseGPT-2of4`。

本轮六项 xhigh 精度 benchmark 使用 BF16 checkpoint 和 GPU 0–3。FP8、NVFP4 的 down-only checkpoint 也已生成，路径分别为 `../model/Qwen3.8-27B-FP8-MLP-Down-SparseGPT-2of4` 和 `../model/Qwen3.8-27B-NVFP4-MLP-Down-SparseGPT-pair4of8`。低精度 checkpoint 尚未运行六项任务评分。

## 六项 xhigh 精度 benchmark

| 任务 | 得分 |
|---|---:|
| ifbench | 75.333 |
| gpqa | 78.788 |
| realworldqa | 82.614 |
| erqa | 62.500 |
| lcb | 84.550 |
| omni | 88.919 |
| 平均 | **78.784** |

共 4,073 条样本，六项均完成生成和评分。完整结果见 `eval38/summary_weight24_down_only.json`，服务和样本审计见 `eval38/audit_weight24_down_only.json`。

## Kernel 和模型精度校验

- 64 层的 64 个 `down_proj` 被修改，128 个 `gate/up_proj` 保持字节级不变
- 每个 K 方向 4 元组均为 2 个非零值
- batch 64 的 dense down GEMM 为 42.672 us，sparse down GEMM 为 36.800 us，提升 15.96%
- batch 1 的提升为 2.18%，batch 257 当前计划慢 23.09%
- sparse down GEMM 相对 dense down GEMM 的 relative L2 误差为 `4.85e-5`、`6.79e-5`、`3.87e-4`
- Wikitext validation 的 PPL 由原始 dense 的 5.9078 变为 down-only 稀疏模型的 6.6305

详细 kernel 结果见 `weight_sparse/check_down_only.json`，模型验证结果见 `weight_sparse/validation_down_only/summary.json`。

## SGLang 效率

测试使用 `sglang.benchmark.one_batch_server`。配置为单卡 TP=1、64 路并发、每路输入 9,006 tokens，关闭 EOS。

| 生成长度 | 输出 tok/s | 整体 tok/s | 最后 TTFT |
|---:|---:|---:|---:|
| 4,096 | 6,219.02 | 5,391.02 | 113.39 s |
| 8,192 | 6,226.86 | 3,712.55 | 212.28 s |
| 16,384 | 4,809.34 | 920.10 | 1,548.05 s |

BF16 dense 对照的输出吞吐分别为 6,268.49、6,276.10、4,771.41 tok/s。16k 档 down-only 模型的 dense gate/up 权重增加了显存占用，SGLang 将请求拆成较小的并发批次，整体吞吐明显下降。这个结果体现了服务容量约束，单个 down GEMM 的 kernel 加速不能直接等价为端到端加速。

完整 SGLang 结构化结果见 `eval38/perf_sglang_lengths/bf16_down_only.json`。推理 trace 见 `weight_sparse/inference_trace_down_only.json`。

## 复现实验

```bash
Q38_DOWN_ONLY=1 CUDA_VISIBLE_DEVICES=5 python weight_sparse/prune.py
Q38_DOWN_ONLY=1 CUDA_VISIBLE_DEVICES=0 python weight_sparse/check_down_only.py
Q38_DOWN_ONLY=1 Q38_WEIGHT_KIND=bf16 Q38_GPUS=0,1,2,3 \
  python eval38/queue_weight24.py
Q38_DOWN_ONLY=1 Q38_WEIGHT_KIND=bf16 Q38_ONLY_VARIANT=weight \
  python eval38/perf_sglang_lengths.py bf16
```
