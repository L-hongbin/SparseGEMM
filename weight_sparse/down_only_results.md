# down_proj-only 权重稀疏实验

实验对象是 Qwen3.8-27B 的 MLP `down_proj`。`gate_proj` 和 `up_proj` 保持 dense，`down_proj` 使用 SparseGPT 生成 BF16 2:4 权重，并由 cuSPARSELt 执行。BF16 checkpoint 位于 `../model/Qwen3.8-27B-BF16-MLP-Down-SparseGPT-2of4`。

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

样本数为 4,073，使用 GPU 0–3。完整结果见 `eval38/summary_weight24_down_only.json`，审计见 `eval38/audit_weight24_down_only.json`。

## SGLang 效率

配置为单卡 TP=1、64 路并发、每路输入 9,006 tokens，关闭 EOS，使用 `sglang.benchmark.one_batch_server`。

| 生成长度 | 输出 tok/s | 整体 tok/s | 最后 TTFT(s) |
|---:|---:|---:|---:|
| 4,096 | 6,219.02 | 5,391.02 | 113.39 |
| 8,192 | 6,226.86 | 3,712.55 | 212.28 |
| 16,384 | 4,809.34 | 920.10 | 1,548.05 |

16k 档 down-only 模型的 dense gate/up 权重增加了显存占用，SGLang 将请求拆成较小的并发批次，整体吞吐显著下降。该现象来自服务侧容量约束，不能只用单个 down GEMM 的 kernel 时间推断端到端速度。原始结构校验中，down GEMM 的 batch 64 kernel 相对 dense down GEMM 提升约 15.96%，相对 L2 误差为 `6.8e-5`。
