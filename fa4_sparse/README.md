# FA4 在线 2:4 剪枝和硬件稀疏 PV

B200 SM100，flash-attn-4 4.0.0b19，nvidia-cutlass-dsl 4.6.2。实现仅影响本包的调用，不修改已安装的 FA4 或正在运行的模型服务。

```python
from fa4_sparse import attention

# Q/K/V 的维度顺序是 batch, sequence, heads, head_dim
out, lse = attention(q, k, v, causal=True, return_lse=True)
masked, _ = attention(q, k, v, causal=True, native=False)
dense, _ = attention(q, k, v, causal=True, sparse=False)
```

| 参数 | P | PV |
|---|---|---|
| 默认 sparse=True, native=True | 在线 2:4 选择并压缩 | tcgen05.mma.sp |
| sparse=True, native=False | 相同选择规则，未保留位置置零 | 稠密 MMA |
| sparse=False | 完整 softmax | 稠密 MMA |

QK 始终稠密。支持 BF16、FP16、FP8 E4M3FN 和 E5M2，同类型 Q/K/V，头维度 64、128、256，固定长度批次、GQA、普通或右下对齐的因果注意力。仅推理，尚未集成分页 KV、反向传播或线性注意力。

## 实现

[dispatch.py](dispatch.py) 从安装版本生成局部内核，独立编译缓存。在 FA4 完成掩码后，每行按连续四个 key 选择两个最大 logit。由于指数函数单调，保留位置与对正概率 P 进行 top-2 相同。分数相同时先选下标小的元素。无效位置不能挤掉有效值。尾组不足两个有效值时补零权重。保留项在整行上重新归一化，全遮挡行输出零。

[native.py](native.py) 在寄存器里把每个 128 列块压成 64 个值和 32 个四位位置码。每组的两个下标按升序编码为 i | (j << 2)。只对压缩后的值做在线 softmax。16 位路径通过 XOR 8 的 warp shuffle 按 SM100 布局合并两行的半字。8 位路径每行直接写四个元数据字。压缩值和元数据共用原有 P 的 TMEM 空间，全部写入后一次性通知 MMA warp，无需写回全局 P。

PV 的指令描述符第 2 位设为 1。每个 128 列块发出 4 条 kind::f16 或 2 条 kind::f8f6f4 稀疏 MMA，V 描述符按双倍 K 步长推进。参见 [NVIDIA PTX 稀疏元数据布局](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-sparse-matrices-sparsity-selector)。B200 上软件完成选择与压缩，硬件执行稀疏乘法。[本地分析](../b200/kernel_comparison.md) 所述 sm_107a 压缩指令未使用。

256 维稀疏路径使用通用 SM100 内核、单 CTA 和单 Q stage，两个 S 槽加一个 O 槽共用 512 列 TMEM。16 位输入复用 Q 与 O 的共享内存，稠密 FA4 的 256 维专用双 CTA 路径仍作为 BF16/FP16 基线。因此测量反映端到端算子差异，含调度和剪枝成本。

## FP8

```python
out, lse = attention(q8, k8, v8, causal=True, return_lse=True,
                     q_descale=sq, k_descale=sk, v_descale=sv)
```

输入为已量化的 torch.float8_e4m3fn 或 torch.float8_e5m2。三组可选 descale 都是同卡 FP32 [batch, KV heads] 有限正数，省略时为 1。反量化值约为输入乘 descale。GQA 同一组 Q 头共用 KV 头对应的因子。输出 BF16，LSE 为 FP32。为防止 P 的指数偏移与延迟重缩放共同造成 E4M3 饱和，FP8 稠密及稀疏路径都在行最大值增大时立即重缩放。

## 验证与复现

从项目根目录执行以下命令。升级 FA4 后请重新验证源码插入位置、寄存器布局和反汇编。

```bash
export CUDA_VISIBLE_DEVICES=5
export CUTE_DSL_KEEP_CUBIN=1
export CUTE_DSL_DUMP_DIR=$(mktemp -d)
python -m fa4_sparse.test_online
python -m fa4_sparse.test_fp8
python -m fa4_sparse.test_paths
python fa4_sparse/verify_sass.py "$CUTE_DSL_DUMP_DIR"
for dtype in bf16 e4m3 e5m2; do
    python -m fa4_sparse.efficiency --dtype "$dtype"
done
```

[BF16 和 FP16 验证](optimized_checks.csv) 覆盖 11 组形状，另检查 256 种四元素组合、并列处理和缓存隔离。[FP8 验证](optimized_fp8_checks.csv) 覆盖 20 组。参考值在 FP32 中执行同规则剪枝并归一化。[反汇编摘录](optimized_sass.txt) 记录 UTCHMMA 和 UTCQMMA 的指令描述符，检查 bit 2。微基准的 relative_l2 对比未剪枝结果，包含剪枝对输出的影响。

## 剪枝和压缩优化

[cuSPARSELt SASS 分析](../b200/稀疏计算算子sass分析.md) 记录了候选选择、掩码组合和压缩写回。本包直接从分数生成有序值对和四位位置码，省去先置零再扫描非零位置的中间步骤。

1. 2:4 剪枝一定保留每组最大值，因此可在原始分数上先归约行最大值，通知修正 warp 后再压缩。后续指数、行和及 PV 只处理保留项。
2. 把位置码的位移量作为编译期常量，根据比较结果选择预移位常量，直接合并到目标字。16 位路径对 XOR 8 交换的元数据用 PRMT 进行字节重排。
3. 同样的 256 维 BF16 长序列内核，cuobjdump 静态计数中 IMAD.SHL.U32 从 82 条变为 6 条，PRMT 从 0 变为 12 条，LDL.LU 和 STL 各从 1 变为 3 条。静态计数不能直接折算为耗时。

[10 组调优实验](tuning.csv) 比较原版、预移位加 PRMT、另一种谓词选择、先发布最大值、成对最大值复用和调整寄存器分配的组合。最终采用 early_max_pre_shift。仅预移位在 128 维 BF16 的部分用例中明显回退，扩大寄存器配额也未带来一致收益。

## B200 GPU 5 测量

随机输入，batch 1，24 个 Q 头和 4 个 KV 头，因果注意力，pack_gqa=False，num_splits=1。CUDA Graph 预热后交替测量稠密和稀疏，取 12 轮平均延迟的中位数。decode 用单个查询和连续 KV。耗时包含整个注意力内核，不含量化、分页和服务调度。优化前后的硬件稀疏数据来自同卡分次测量，稠密列来自优化后同轮对照。

| 格式 | 阶段 | KV 长度 | 稠密 µs | 稀疏优化前 µs | 稀疏优化后 µs | 相对优化前降幅 | 稠密 / 优化后 |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | prefill | 1024 | 36.926 | 26.178 | 22.781 | 13.0% | 1.6209 |
| bf16 | prefill | 2048 | 74.306 | 78.278 | 66.76 | 14.7% | 1.113 |
| bf16 | prefill | 4096 | 191.64 | 220.54 | 188.006 | 14.8% | 1.0193 |
| bf16 | prefill | 8192 | 625.947 | 790.971 | 702.875 | 11.1% | 0.8906 |
| bf16 | prefill | 16384 | 2215.429 | 3368.891 | 2897.419 | 14.0% | 0.7646 |
| bf16 | decode | 4096 | 45.504 | 73.839 | 61.503 | 16.7% | 0.7399 |
| bf16 | decode | 16384 | 154.269 | 276.874 | 223.886 | 19.1% | 0.6891 |
| bf16 | decode | 65536 | 597.357 | 1086.318 | 874.972 | 19.5% | 0.6827 |
| e4m3 | prefill | 1024 | 18.502 | 20.571 | 20.557 | 0.1% | 0.9 |
| e4m3 | prefill | 2048 | 49.52 | 57.184 | 55.694 | 2.6% | 0.8891 |
| e4m3 | prefill | 4096 | 150.298 | 176.254 | 172.404 | 2.2% | 0.8718 |
| e4m3 | prefill | 8192 | 528.304 | 623.419 | 609.589 | 2.2% | 0.8667 |
| e4m3 | prefill | 16384 | 1954.779 | 2339.029 | 2264.779 | 3.2% | 0.8631 |
| e4m3 | decode | 4096 | 45.126 | 55.332 | 49.22 | 11.0% | 0.9168 |
| e4m3 | decode | 16384 | 161.796 | 198.604 | 172.111 | 13.3% | 0.9401 |
| e4m3 | decode | 65536 | 625.007 | 770.478 | 661.804 | 14.1% | 0.9444 |
| e5m2 | prefill | 1024 | 18.498 | 20.574 | 20.577 | -0.0% | 0.899 |
| e5m2 | prefill | 2048 | 49.458 | 57.206 | 55.62 | 2.8% | 0.8892 |
| e5m2 | prefill | 4096 | 150.268 | 176.064 | 172.382 | 2.1% | 0.8717 |
| e5m2 | prefill | 8192 | 528.405 | 623.365 | 608.987 | 2.3% | 0.8677 |
| e5m2 | prefill | 16384 | 1955.003 | 2338.347 | 2264.304 | 3.2% | 0.8634 |
| e5m2 | decode | 4096 | 45.125 | 54.786 | 49.22 | 10.2% | 0.9168 |
| e5m2 | decode | 16384 | 161.796 | 198.596 | 172.088 | 13.3% | 0.9402 |
| e5m2 | decode | 65536 | 625.009 | 770.476 | 661.705 | 14.1% | 0.9445 |

表中头维为 256。完整 48 组结果见 [BF16](optimized_bf16.csv)、[E4M3FN](optimized_e4m3.csv)、[E5M2](optimized_e5m2.csv)。优化后有 3 组比稠密基线快，全部为 256 维 BF16 prefill。4K 的 1.9% 优势接近波动范围。16K 和单 token 解码仍慢于稠密实现。[长序列交叉验证](optimized_paths.csv) 含 65535 长度 KV。早期[仅剪枝记录](masked_history.md)和 native_*.csv 是此前基线。

## 相同剪枝下的硬件收益

在效率测试命令中加入 `--masked-baseline` 可以在同一进程交替测量两条剪枝路径，输入完全相同。48 组测量的硬件稀疏版耗时均低于仅剪枝版，中位降幅为 28.2%。256 维 BF16 的 64K decode 仅降低 1.65%。该对照包含 softmax 压缩、执行调度和 PV 指令的综合差异。分组结果见 [BF16](ab_bf16.csv)、[FP8 E4M3](ab_e4m3.csv)、[FP8 E5M2](ab_e5m2.csv)。masked_vs_native.csv 保存早期分次测量的结果。

对 256 维 E4M3 prefill 的两个编译产物统计，稠密版有 386 条 MUFU.EX2，硬件稀疏版有 194 条。这里是静态计数。每个完整分块的行最大值仍归约 128 个分数，指数和行和只处理 64 个保留项。

## 未修改的 FA4 与模型 FP8 配置

使用 `--stock` 对比未改动的 flash_attn_func，Q/K/V 预先量化，两个分支都不传外部缩放张量。这个基线适合回答原版 FA4 与硬件稀疏版的差距。前面的 optimized_*.csv 使用本包的 dense 配置，FP8 的行重缩放与稀疏版保持一致。256 维 FP8 的两种 dense 配置还使用不同的 CTA 调度。

- [原版 256 维探针](stock_256.txt) 在不传 descale 时两种 FP8 均可执行，传入全 1 descale 时明确拒绝。原版 128 维[探针](stock_128.txt)的两种调用均能执行，E4M3FN 此样例相对 FP32 的 L2 误差为 21.7%。不要将计时差异直接解释成同精度下的算法收益。
- GPU 5 的 [E4M3FN](stock_e4m3.csv) 和 [E5M2](stock_e5m2.csv) 同进程交替对照中，256 维 E4M3FN 在 1K 和 2K prefill 的稠密与稀疏耗时比分别为 1.60 和 1.18。4K 稀疏版慢 4.4%，8K 慢 24.5%。
- 本机的 Qwen3.8-27B-FP8 权重采用 E4M3、128×128 分块和动态激活量化。SGLang 日志显示 FP8 投影可用 F8F8BF16，文本注意力后端为 Triton，KV 缓存为 BF16。模型基线测试与独立的 FA4 算子测试分开运行。

```bash
export CUDA_VISIBLE_DEVICES=5
python fa4_sparse/check_stock.py 128
python fa4_sparse/check_stock.py 256
python -m fa4_sparse.efficiency --dtype e4m3 --stock
python -m fa4_sparse.efficiency --dtype e5m2 --stock
```

## 旧版逐请求适配层

使用 bash fa4_sparse/smoke_eager.sh 可复现旧版。GPU 6 上的两条短请求和五条中文检索请求均答对，最长输入 2574 token。详见 [模型回答](model_probe.txt)、[检索结果](model_check.jsonl) 和 [分发日志](model_server.txt)。

[适配层](sglang_adapter.py) 通过 SGLang 的 Triton 后端接口调度自定义 FA4 稀疏前向。配置里保留 triton，针对 Qwen 完整注意力的常规 prefill、decode 转入 fa4_sparse。K/V 按逻辑索引逐请求聚集，当前块按层缩放转 E4M3，Q 转 E4M3。此检查点缺少 KV scale，服务默认 1.0。线性注意力和视觉编码器保持原样。该原型会同步读取长度，并分配中间张量，因此关闭 CUDA Graph。它绕开了 [原版 FA4 的分页长度限制](sglang_check/evidence.txt)，仍有额外开销。小样例仅验证链路，不能代表评测分数。

## B200 同输入对照

在仓库根目录运行 `CUDA_VISIBLE_DEVICES=5 python -m fa4_sparse.compare_tritonm`。[本次 CSV](gpu5_vs_tritonm.csv) 记录每层注意力延迟，单位 µs。Q 头 24、KV 头 4、维度 256、因果掩码、E4M3 缓存、缩放为 1。固定随机种子 14。每组交替运行 14 轮，去掉前两轮后取中位数。

- stock_fa4_us 和 fa4_sparse_us 直接接收连续 FP8 Q/K/V，均关闭 pack_gqa 并固定一个 split。原版调用 pip FA4 接口。这是离线算子对照，原版 SGLang 的分页限制仍存在。
- dense_triton_us 和 tritonm_us 走 SGLang 的输入格式，Q 和新 K/V 为 BF16，历史 KV 为 FP8。原版 Triton 的空前缀 prefill 可使用 BF16，新版 tritonm 会在内核内转换。decode 的 splits 列只适用于两种 Triton 路径，已计入归并。
- fa4_sparse_with_prep_us 从同样的 BF16 输入和随机打乱的物理 KV 槽开始，计入量化和批量聚集。gather_us 单独计量两次 index_select，使用预先准备好的 int64 索引。prefill 空前缀无需聚集。以上计时使用 CUDA Graph 和 CUDA Event，4K 以上 prefill 每轮回放 3 次，其余 12 次。
- eager_tritonm_us 和 eager_fa4_adapter_us 使用同步墙钟时间，包含 Python、实际适配器的数据整理和内核调用。后者逐请求整理 KV 并同步长度。它与批量聚集的图回放开销有明显差异。两者都没有计入模型其他层、网络或服务排队。
- rel_l2 是 tritonm 相对 fa4_sparse 的输出差异。两种稀疏实现的分块、在线缩放和舍入不同。adapter_rel_l2 是 FA4 适配层相对直接调用的差异。对照不衡量模型质量。

## 原生分页和变长批处理

在仓库根目录执行以下命令。依赖本机 SGLang 0.5.21、flash-attn-4 4.0.0b19、SM100。只在此启动器进程内替换 FA4 分发，未修改已安装的库。

```bash
bash fa4_sparse/smoke.sh
# 在另一个终端测试
python fa4_sparse/probe.py
python fa4_sparse/model_check.py
python fa4_sparse/stress.py
```

[sg_paged.py](sg_paged.py) 复用 SGLang 自己的 KV 写入、INT32 页表和 GPU 上的序列长度。使用 128-token 页和 BF16 或 FP8 E4M3 缓存。保留 Qwen 的 GDN 路径。针对 24 个 Q 头、4 个 KV 头、256 维、普通因果注意力，[paged.py](paged.py) 选择支持变长的通用 SM100 内核，绕开上游 HD256 专用分支。按页 TMA 加载 K/V，批量处理不同请求。FP8 模式才将 Q 转为 FP8。存在预分配输出时直接写回。单 token 查询批量达到 8 时启用 Pack GQA，让共享 KV 的六个 Q 头一起计算。单位反量化因子直接省略。

BF16 模式要求 Q、K、V 为 BF16 且不传 descale。分页 prefill、decode、PackGQA 和可选 split 均复用原生 BF16 2:4 PV，仅在 128-token 页上走本适配器。BF16 和 E4M3 分别缓存独立编译结果。[数值与 CUDA Graph 检查](bf16_paged_checks.txt)包含跨页、变长、分段、重映射和原 FP8 路径。[反汇编](bf16_paged_sass.txt)确认了 0x8410494 和 UTCHMMA。另见 [BF16 模型日志](bf16_server.txt)、[中文检索](bf16_model.jsonl)和[复现说明](../compare_sparse/README.md)。

可选 `FA4_SPARSE_SPLIT_KV=1 bash fa4_sparse/smoke.sh`。当 batch 不超过 4、每个请求一个查询、页表宽度至少 8 页、单位缩放和连续输出时，[split.py](split.py) 在 GPU 上切分小型页表，分段运行同一稀疏前向并按 log-sum-exp 合并。分界对齐 128-token 页，保留 2:4 分组。选择依据是静态页表容量，图回放不会重新根据实际长度决定段数。单请求页表至少 128 页时用 16 段，其余用 4 段。短请求可能变慢。局部缩放和 BF16 中间结果引入额外舍入，故默认关闭。

```bash
export CUDA_VISIBLE_DEVICES=5
python -m fa4_sparse.test_paged
python -m fa4_sparse.test_split
python -m fa4_sparse.bench_paged
```

[数值检查](paged_checks.txt) 覆盖不等长输入、外部缩放、跨页、GPU 图回放时修改页表和长度。[分段测试](split_checks.txt) 对照不同段数。[计时](paged.csv) 包含旧版 eager、新版 eager、CUDA Graph 回放，单位微秒。输入为 BF16 Q，SGLang 已完成 KV 写入。各路径共享同一批随机页、相同逻辑 KV。旧版按请求收集缓存或重新量化当前块，新版直接读页表。同步墙钟比较两种 eager，图回放用 CUDA Event，各交替测量 14 轮，舍弃前两轮取中位数。没有计入 KV 写入、模型其他层、调度、网络时间。64 请求 4K 是算子测试，示例服务上限为 8 请求和 8192 token。

模型验证使用 GPU 6、Qwen3.8-27B-FP8 和 E4M3 KV。因 TorchDynamo 的 tc_piecewise 编译无法跟踪 SGLang 的 Contribution 对象，启动脚本采用 breakable prefill 和 full decode。默认配置的 [日志](paged_server.txt)、[短回答](paged_probe.txt)、[中文检索](paged_model.jsonl) 和 [并发检查](paged_stress.jsonl) 已保存。两条短回答和五条检索均命中预期答案。[分段模式日志](paged_split_server.txt) 与 [分段检索](paged_split_model.jsonl) 对应开启可选分段的服务。8 并发压力用例仅用于观察图回放与请求串扰，默认配置各输出均为对应数字，但 8 条都未严格满足重复 48 次。未设置稠密模型准确率对照，不能据此归因于剪枝。

## 分页 Decode 的自动分段实验

`FA4_SPARSE_SPLIT_KV=auto` 在单 token、batch 1 到 16、单位 KV 缩放、页表至少 8 页且输出连续时启用分段和 PackGQA。分段数取 32 除以向上取整到 2 的幂的 batch，并限制在页表宽度内。页表分段和合并都在 GPU 执行。其余形状仍走原分页稀疏路径。默认关闭，`=1` 沿用旧分段策略。见 [CUDA Graph 回放测试](../compare_sparse/replay_decode.csv) 和 [长上下文寻址测试](../compare_sparse/large_cache.csv)。

## 32 到 64 路单 token Decode

启动时设置 `Q38_BALANCED_DECODE=1`。在 128-token 页、页表宽度至少 32、单位缩放、24 个 Q 头、4 个 KV 头、头维度 256 下，[balanced.py](balanced.py) 每次在 GPU 上按实际页数分配工作。设 B 为图的 batch，每段页数取总页数除以 4B 和最长页数除以 32 两者的较大值，向上取整，最小为 1。向上取整后各请求段数之和不超过 5B，每条最多 32 段。只复制查询和页号，KV 直接从缓存读取。稀疏 PV 前只让拥有有效行的 warp 剪枝和压缩，其他 warp 写合法的占位元数据并参与同步。最后按各段 LSE 用 FP32 归并。

支持 FP8 和 BF16。与小批次开关 `FA4_SPARSE_SPLIT_KV=auto` 可同时使用。分段改变局部量化和归约顺序，等长 BF16 可能变慢，默认关闭。见[数值、反汇编和性能测试](../compare_sparse/README.md#大批次分页-decode)。

## FP8 分块流水线与变长请求调度

通过 `Q38_FA4_LOOKAHEAD=1` 启用，在 SGLang 中同时启用上述 32 到 64 路分段路径。开关默认关闭。沿用原来的页边界、分段数、2:4 分组和 FP32 归并顺序。Prefill、小批次和非单位缩放的处理保持不变。

- [balanced.py](balanced.py) 让每个 warp 直接从请求长度计算分段和前缀和，合并规划、页表构造和查询转换。完整分段排在前面，各请求的末段按页数排序，相邻两轮任务反向分配。归并时通过索引还原请求内的原有顺序。分段页表的最后一列保留给实际分段总数。
- [lookahead.py](lookahead.py) 在 FP8 单查询内核中交替使用两块 128 列 TMEM。当 softmax warp 正在剪枝、压缩当前块时，MMA warp 可先计算下一块 QK。当前块的稀疏 PV 提交后，才能通知下一块的 softmax，确保对 O 的缩放不会抢先发生。持久化调度器只处理有用的分段。BF16 的共享内存只能放两级 KV，沿用原 MMA 顺序，跳过空槽位。
- [验证与性能数据](../compare_sparse/README.md#fa4_sparse-分块流水线)覆盖数值、反汇编、变长回放和服务验证。新开关与上一版动态分段比较，上一版本身与未分段稀疏内核仍存在舍入差异。
