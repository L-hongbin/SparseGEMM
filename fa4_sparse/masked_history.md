> 历史记录。以下实现和计时对应仅剪枝、仍使用稠密 PV 的版本。当前调用需显式指定 native=False 才使用此路径。

# B200 上的 FlashAttention 4 在线 2:4 剪枝

在本项目根目录使用。测试环境为 B200 SM100、flash-attn-4 4.0.0b19 和 nvidia-cutlass-dsl 4.6.2。

```python
from fa4_sparse import attention

# q, k, v 布局为 [batch, sequence, heads, head_dim]
out, lse = attention(q, k, v, causal=True, return_lse=True)
dense, _ = attention(q, k, v, causal=True, sparse=False)
```

## 剪枝对象

每个查询行按连续四个 key 分组。先排除越界和因果遮挡的位置，再保留组内最大的两个有效 logit，相等时优先较小的 key 下标。尾组不足两个有效位置时全部保留。保留项在整行上重新归一化，全遮挡行输出零。由于 exp 单调，按有符号 logit 选出的就是原始 softmax 概率最大的项。对 logit 取绝对值会错误保留负值很大的位置。

该实现借用了 [B200 STRIP 剪枝](../b200/preprocess.cuh) 的分组和稳定排名做法。剪枝在 FA4 的寄存器内完成，无需写回整张注意力矩阵。每组先拆成左右两对。如果一对的最小值优于另一对的最大值，就保留这一对，否则各取一个最大值。并列时左侧优先。dispatch.py 从已安装的 FA4 源码生成局部变体，在原生掩码之后、行最大值归约之前插入选择函数。普通 SM100 和 256 维双 CTA 内核使用同一选择逻辑。编译缓存与原生 FA4 分开，安装目录不会被修改。

本实现支持 BF16、FP16、FP8 E4M3FN 和 E5M2 推理、固定长度批次、普通或右下对齐的因果注意力，支持 GQA。未接入模型服务、分页 KV、反向传播或线性注意力。升级 FA4 后应重新验证寄存器排列和注入位置。

## 与硬件压缩的区别

[本地记录](../b200/kernel_comparison.md) 列出的 spcompress 与 tcgen05.ld.spcompress 目标为 sm_107a。当前 B200 用 CuTe DSL 做在线选择，P 中被删元素变为零，QK 和 PV 都使用原来的稠密 MMA。没有打包元数据，也没有验证 Rubin 原生指令。剪枝本身会改变模型输出。

## 验证

```bash
CUDA_VISIBLE_DEVICES=5 python -m fa4_sparse.test_online
CUDA_VISIBLE_DEVICES=5 python -m fa4_sparse.bench
```

[测试记录](checks.csv) 对照独立的 FP32 稳定排序和 softmax，包含非整块长度、并列值、全遮挡行、跨块归约、单 token、GQA 及稠密缓存隔离检查。11 组输出最大绝对误差 0.007972，有限 LSE 最大绝对误差 2.29e-5。测试中的误差参考是同规则的剪枝结果。

## GPU 5 独立微基准

`CUDA_VISIBLE_DEVICES=5 python -m fa4_sparse.efficiency` 在空闲 B200 上预热、捕获 CUDA Graph 并交替测量两种内核。时间取 12 轮平均延迟的中位数。使用随机 BF16 输入、batch 1、24 个 Q 头、4 个 KV 头、因果注意力。两条路径都固定 pack_gqa=False，num_splits=1。decode 为 Q 长度 1 的连续 KV 运算，未使用分页 KV。每轮重放次数、变异系数及相对 L2 差异见原始数据。

| 头维度 | 阶段 | KV 长度 | 稠密 µs | 初版剪枝 µs | 优化后 µs | 优化后相对稠密耗时增加 |
|---|---|---:|---:|---:|---:|---:|
| 256 | prefill | 1024 | 36.9 | 55.366 | 44.919 | 21.73% |
| 256 | prefill | 2048 | 74.306 | 128.136 | 95.068 | 27.94% |
| 256 | prefill | 4096 | 192.208 | 362.49 | 252.286 | 31.26% |
| 256 | prefill | 8192 | 620.816 | 1167.712 | 809.392 | 30.38% |
| 256 | prefill | 16384 | 2276.603 | 4498.72 | 3312.624 | 45.51% |
| 256 | decode | 4096 | 45.144 | 106.653 | 63.69 | 41.08% |
| 256 | decode | 16384 | 154.042 | 398.12 | 229.346 | 48.88% |
| 256 | decode | 65536 | 597.024 | 1559.944 | 890.02 | 49.08% |
| 128 | prefill | 1024 | 18.516 | 69.907 | 30.81 | 66.39% |
| 128 | prefill | 2048 | 31.092 | 129.796 | 51.76 | 66.47% |
| 128 | prefill | 4096 | 97.956 | 444.016 | 176.534 | 80.22% |
| 128 | prefill | 8192 | 294.955 | 1258.656 | 501.851 | 70.15% |
| 128 | prefill | 16384 | 1128.101 | 4781.984 | 2070.149 | 83.51% |
| 128 | decode | 4096 | 43.079 | 129.186 | 65.676 | 52.45% |
| 128 | decode | 16384 | 153.734 | 499.907 | 247.69 | 61.12% |
| 128 | decode | 65536 | 599.02 | 1982.924 | 972.06 | 62.28% |

[初版逐元素排名](gpu5.csv)、[成对比较](gpu5_pair.csv)、[最终版](gpu5_optimized.csv) 分别计时，表中稠密基线来自最终版同轮测试。128 维最终版直接在 FA4 内核的掩码后剪枝，省去 score_mod 前的重复边界处理。256 维从一开始就在掩码后操作。全部 16 组优化后仍慢于稠密 FA4。随机输入的相对 L2 差异无法直接换算成模型精度损失。

早期 bench.csv 和 efficiency.csv 分别在 GPU 0 共卡和暂停同卡推理时测得，仅供追溯。

## FP8 前向推理

```python
import torch
from fa4_sparse import attention

# q8、k8、v8 已量化为 torch.float8_e4m3fn 或 torch.float8_e5m2
# sq、sk、sv 为同卡的 FP32 张量，形状均为 [batch, kv_heads]
out, lse = attention(q8, k8, v8, causal=True, q_descale=sq,
                     k_descale=sk, v_descale=sv, return_lse=True)
```

Q、K、V 使用同一格式。在反量化约定下，原始值近似等于 FP8 值乘以对应的 descale。各因子均应为有限正数，省略时为 1。GQA 的一组 Q 头共用其 KV 头的缩放因子。返回 BF16 输出，按需返回 FP32 LSE。接口接受已经量化的 Q/K/V，不会自动转换模型权重。

FP8 使用 FA4 通用 SM100 内核。256 维专用路径不接受 descale，因此这里改用单 CTA、一个 Q stage，使两个 128 列分数缓冲区和一个 256 列输出缓冲区恰好占用 512 列 TMEM。计算保留 FP8 操作数，不先把整个输入转成 BF16。因 P 转换时使用 8 位指数偏移，若延迟重缩放允许最大值再增大 4 位，P 可能达到 4096，超出 E4M3FN 的 448 上限。这里每次行最大值增大都更新缩放。FP8 稠密对照采用相同的内核配置及缩放策略，只关闭剪枝。

```bash
CUDA_VISIBLE_DEVICES=5 python -m fa4_sparse.test_fp8
CUDA_VISIBLE_DEVICES=5 python -m fa4_sparse.efficiency --dtype e4m3
CUDA_VISIBLE_DEVICES=5 python -m fa4_sparse.efficiency --dtype e5m2
```

[20 组验证](fp8_checks.csv) 包含稠密对照和稀疏路径，使用同一 FP8 输入反量化后的 FP32 参考。稀疏版 E4M3FN 和 E5M2 的最大相对 L2 误差分别为 2.51% 和 4.87%。[E4M3FN 计时](gpu5_e4m3.csv) 和 [E5M2 计时](gpu5_e5m2.csv) 沿用上述 CUDA Graph 方法，不含输入量化时间。256 维、4096 长度的 E4M3FN prefill 为 234.0 µs，稠密对照为 150.6 µs。计时表的 relative_l2 表示相对于稠密结果的剪枝差异，与数值验证表的参考不同。
