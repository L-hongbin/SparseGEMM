# 在 B200 上验证 Qwen3.8-27B 的 MLP 在线激活稀疏

[NVIDIA Rubin 架构说明的图 5](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/)将结构化压缩放在 MLP 的激活环节，供 FC2 消费。这里针对本机 SwiGLU 选择绝对值最大的两个通道，保留符号和原位置顺序，同分取靠前的位置。这是一种自行选定的剪枝策略，图中没有规定 Qwen 的具体剪枝规则。

## BF16 单层原型复现

在 sparse_gemm 工作区执行。实测为单张共享 B200，PyTorch 2.13.0+cu130，cuSPARSELt 0.8.1，TP=1。只依赖本地权重，未修改 SGLang。第二条命令可另传本地 BF16 checkpoint 目录。

```bash
CUDA_VISIBLE_DEVICES=5 python -m mlp_sparse.probe
CUDA_VISIBLE_DEVICES=5 python -m mlp_sparse.layer ../model/Qwen3.8-27B
```

- [probe.py](probe.py) 用随机 gate、up、down 权重测试 SwiGLU 到 down_proj 输出。Triton 在寄存器中计算激活并选择 2:4，可写出带零的稠密矩阵，也可直接写 BF16 压缩值和元数据。`torch._cslt_sparse_mm` 消费压缩激活与稠密转置权重，使用默认算法。检查稳定的 Top-2 选择、负数、同分以及与独立 cuSPARSELt 压缩路径的矩阵乘输出逐元素一致性。
- [fused.csv](fused.csv) 每个计时项独立捕获 CUDA Graph，每轮交替顺序回放，各重复 4 次。舍弃前 3 轮取余下 21 轮的中位数。各列独立测量，不能直接相加。dense_total 为 SwiGLU 和稠密 down_proj，sparse_total 加入剪枝后独立压缩，fused_total 直接从激活生成压缩数据再调用稀疏矩阵乘。[bf16.csv](bf16.csv) 是加入融合路径之前的第一轮记录。
- [layer.py](layer.py) 使用 checkpoint 中 language_model.layers.32.mlp 的三组 BF16 权重和随机正态输入。将 gate 和 up 堆叠成一次矩阵乘，计入两条路径。每轮交替采用 ABBA 和 BAAB，前 3 轮预热，后 24 轮取每条路径的轮内均值再取中位数。[layer.csv](layer.csv) 中 reduction_pct 为正表示节省时间。测试不含归一化、残差、Attention 和通信。
- 输入形状为 [M,5120]，激活形状为 [M,17408]。M 是单次前向里的 token 行数。每行输出 8704 个 BF16 和 2176 字节索引，元数据行数向上补齐到 128 的倍数。pack 仅测试 M=64 或 128 的整倍数中的表列形状。使用 PyTorch 私有 API 和当前环境实测的压缩布局，跨版本或设备必须重新验证布局。未在生产服务中启用。
- 模拟输入的单层输出与相同剪枝的稠密乘法相比相对 L2 约 0.02%，与未剪枝的稠密输出相比约 16.6%。后者是剪枝扰动，不能据此换算任务分数。完整推理前需采样真实隐状态、逐层测试敏感度、检查最终 logits 和任务分数。

## 初版设计

SGLang 0.5.21 的 qwen3_5.py 使用 qwen2_moe.py 的 Qwen2MoeMLP。先对 TP=1 的指定语言层启用可选路径，保留 gate_up_proj，在 act_fn 和 down_proj 处联合分发。对小批量或未验证形状保留原实现，确保批次变化时评估数值一致性。可先将同一掩码交给稠密 GEMM 验证模型精度。多卡需保留 RowParallelLinear 的归并语义。

FP8 checkpoint 的 down 权重按 128×128 分块，缩放表为 40×136。每个 K128 段的缩放需在不同段累加前正确应用，不能只用全局 alpha。建议将动态量化、剪枝和布局转换合并，稀疏主循环显式处理分块缩放。原生 NVFP4 的 B200 SM100a 路径需要按相邻两元素一对做 4:8，并验证缩放布局，参见 [NVIDIA PTX ISA 的 tcgen05.mma.sp 章节](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)。低精度实现见下文。

## SGLang 0.5.21 接入

本目录通过 `python -m mlp_sparse.launch` 启动，独立进程中替换 Qwen2MoeMLP.forward。模型范围为本地 Qwen3.8-27B 的 64 个语言 MLP，单卡 TP=1、SM100、BF16 隐状态、5120→17408→5120。复用原有 gate_up_proj 和加载流程，替换 SwiGLU 及 down_proj。标准 SGLang 入口不加载这一改动。只为静态权重的离线测试设计，不支持 LoRA、热更新、分布式、torch.compile 或其他张量布局。修改权重后需重启服务。

- `MLP_SPARSE_MIN_TOKENS` 默认 2048，按本次前向或 CUDA Graph 捕获的行数判断，更小批次走原 MLP。阈值会改变相同请求在不同批次下的数值。此次评测设为 1，所有非空批次都启用。支持最多 16384 行。启用前用实际目标形状预热，再捕获 CUDA Graph。
- `MLP_SPARSE_REQUIRE` 可指定 bf16、fp8 或 nvfp4，匹配目标层时检查硬件、精度、输入和形状。评测另从服务日志验证全部 64 层在大、小批次均进入稀疏路径。
- `MLP_CHECK_DENSE_FP8_ATTN=1` 复用已有 FP8 稠密 Attention 的入口检查，限于配套的 TRTLLM MHA 服务。未设置时不修改 Attention。
- `python -m mlp_sparse.native` 可事先编译两个 SM100a CUTLASS 稀疏 GEMM。默认使用 FlashInfer 自带的 CUTLASS 头文件和 nvcc，也可指定 CUTLASS_PATH 和 NVCC。共享库缓存于用户缓存目录的 q38_mlp_sparse。运行时 workspace 和输出由 PyTorch 分配，传入当前 CUDA stream。

### 三种精度

1. BF16 使用 probe.pack 和 cuSPARSELt。小于 64 行时补到 64，其余非对齐批次补到 128 的倍数。调用完成后裁切输出。
2. FP8 保留 DeepGEMM 加载后的 E4M3 权重。将其 int32 UE8M0 缩放解包到每行每 128 个 K 一个缩放，再复制给两个 K64 分组并按 CUTLASS 格式排列，不再量化权重。Triton 按绝对值做稳定 2:4、每 K128 动态量化、生成压缩值和元数据，CUTLASS 执行 MXFP8 稀疏投影。
3. NVFP4 要求 FlashInfer CuTe DSL W4A4。沿 K 方向将相邻两个数配对，每 4 对按平方和保留 2 对。激活按 K32 量化，用原有输入全局缩放和投影 alpha。原始 down_proj 权重的 K16 E4M3 缩放在稀疏 MMA 中不兼容，首次使用时每两个相邻组取较大缩放并重新编码，独立保存 K32 副本。原始权重保留，64 层额外占用约 2.82 GiB。该转换也会改变输出，不能把相对 Dense 的所有分数变化归因于剪枝。
4. FP8 和 NVFP4 均由 pack.py 在一次 Triton kernel 内生成权重乘法所需的 A、E、SFA。down.cu 使用 CUTLASS 的 OpClassBlockScaledSparseTensorOp，输出 BF16。GEMM 中没有解压为稠密激活的步骤。小批量补到 128 行，可能降低 decode 吞吐。

### 测试

```bash
CUDA_VISIBLE_DEVICES=5 python -m mlp_sparse.check
CUDA_VISIBLE_DEVICES=5 python -m mlp_sparse.replay
CUDA_VISIBLE_DEVICES=5 python -m mlp_sparse.nvfp4_error
```

[量化和元数据检查](quant_checks.txt)逐项对照 PyTorch 的稳定剪枝、元数据和缩放，稠密参考矩阵乘选取前 128 个输出通道。FP8 与 NVFP4 各 4 种批量，最大相对 L2 小于 0.17%。[图回放](replay_checks.txt)在 3 种精度、4 种批量下更换输入，核对重放与即时执行结果一致。[NVFP4 误差拆分](nvfp4_error.json)使用第 32 层真实权重和随机 gate/up 输入，分别计算转换、剪枝和量化相对于各自上一步的输出相对 L2，不能直接相加。

### xhigh MLP 单独消融

在工作区根目录执行 `python eval38/queue_mlp.py`，从已完成题目恢复。测试三组，每组 1663 题，xhigh，最大输出 65536，temperature 1.0，top-p 0.95，top-k 20。GPU 0 使用 BF16、GPU 1 使用 FP8、GPU 2 使用 NVFP4。服务端使用上一轮同权重稠密 Attention 和 KV 配置，不启动 tritonm 或 FA4_sparse。比较基线来自 eval38/summary_xhigh.json。评分用原有 /tmp/ve38 和本地 /tmp/q38、/tmp/if38 数据。

执行 `python eval38/report_mlp.py` 查询进度，完整任务才给分。eval38/comparison_mlp.csv 比较同权重的稠密与稀疏 MLP，eval38/throughput_mlp.csv 在每组完成后更新有效吞吐。原始结果分组保存在 eval38/results/*_mlp_xhigh 中。每组只采样一次。

## B200 单次 CUDA 启动

使用 `MLP_SPARSE_IMPL=fused MLP_SPARSE_MIN_TOKENS=1 python -m mlp_sparse.launch ...` 可在支持的 1–16384 行上强制使用 [fused.cu](fused.cu)。BF16、FP8、NVFP4 和各自调度方式分别从同一源文件编译。输入是原有 gate_up_proj 的 BF16 输出。每个线程处理 8 个元素，执行 SwiGLU、稳定剪枝、按需量化，写入压缩值、索引和缩放。一次 cooperative grid 同步后由 CUTLASS 的静态调度器执行稀疏 down_proj。保留全局显存暂存区，多个 N 方向的计算块可复用同一份压缩数据。gate_up_proj 和加载时的权重准备独立执行。首次使用需要 nvcc、SM100a CUTLASS 和支持 cooperative launch 的 GPU。

`MLP_SPARSE_IMPL` 默认值为 `legacy`，保留原来的 Triton 和稀疏矩阵乘路径。`auto` 按 B200 测量结果选择，优先使用下述双 SM 或显式开启的 Split-K 版本。在其余批量下，BF16 在 M≤128、FP8 在 M≤64、NVFP4 在全部支持的行数使用单 SM 融合路径，其他形状使用原稀疏路径。`MLP_SPARSE_MIN_TOKENS` 在这些选择之前生效，默认 2048，测 decode 时设为 1。仅在启动新服务时切换。

在项目根目录运行以下命令复现测试。

```bash
CUDA_VISIBLE_DEVICES=5 python -m mlp_sparse.bench_fused --profile
CUDA_VISIBLE_DEVICES=5 python -m mlp_sparse.bench_fused
```

[单次启动和指令检查](fused_checks.txt)记录预热后 64 行的一次投影。第一版[单 SM 延迟表](bench_fused.csv)使用随机 BF16 gate/up 输出，六份独立随机权重轮换，比较原稀疏实现与单次启动实现。两边各捕获 CUDA Graph，在原输入和更换输入后验证逐元素相等。ABBA、BAAB 交替，每组预热 3 轮后取 20 轮单次投影耗时的中位数，正数代表耗时下降。只计 SwiGLU 至 down_proj，未测完整模型吞吐。批量较大时固定每个 SM 一个 block 会限制打包并行度，BF16 和 FP8 在部分形状上会变慢。

### 大批量双 SM 和小批量 Split-K

B200 每卡有 148 个 SM。单 SM 版本在 FP8 和 NVFP4 的 M≤128 时只有 40 个输出块。双 SM 版本将两个 SM 组成一个 cluster，默认共同处理一个 256×256 输出块。V4 在部分 BF16 形状下调窄了分块，详见下文。启动时根据 CUDA 返回的可驻留 cluster 数量确定 grid 大小。BF16 在打包阶段每个 block 用 1024 个线程，矩阵乘阶段只保留 CUTLASS 所需的 warp。FP8、NVFP4 的双 SM 版本在 V2 中用 512 个线程，V3 中用 640 个线程。调度仅改变分块，保持 K 维归约顺序。

在 `fused` 和 `auto` 中，BF16 在 M>128 时使用双 SM 版本，FP8 和 NVFP4 在 M>384 时优先选择双 SM 版本。FP8 和 NVFP4 的 769–896 行处于分块边界，保留原选择。只要满足 `MLP_SPARSE_MIN_TOKENS` 的设置，`fused` 每次投影都只启动一个 CUDA kernel。

如允许累加顺序变化，可以在新服务上启用以下配置。

```bash
export MLP_SPARSE_IMPL=fused
export MLP_SPARSE_MIN_TOKENS=1
export MLP_SPARSE_SPLIT_K=2
```

Split-K 默认关闭。开启后 FP8 的 M≤128 以及 NVFP4 的 M≤64 用两个 K=8704 的分区，分 80 个输出块并行计算，每个分区写 FP32 中间值。第二次 grid 同步后在同一 kernel 中求和并转 BF16。两个分区共用原权重，初始化时为每层增加一份按分区重排的缩放表，64 层 FP8 约增加 85 MiB，NVFP4 约增加 170 MiB。每次调用额外暂存 2×M×5120 个 FP32 元素。即使相对 L2 很小，逐元素和生成序列仍可能发生变化。要求与原路径精确匹配时保留 `MLP_SPARSE_SPLIT_K=1`。

在项目根目录执行下列命令。首次编译可在加载服务前完成，确保在 CUDA Graph 捕获前预热。

```bash
CUDA_VISIBLE_DEVICES=5 python -m mlp_sparse.bench_tuned
CUDA_VISIBLE_DEVICES=5 python -m mlp_sparse.bench_tuned --checkpoint
CUDA_VISIBLE_DEVICES=5 python -m mlp_sparse.bench_tuned --profile
```

[候选版本的配对测量](bench_tuned.csv)以相同输入和轮换权重对比单 SM 融合实现与指定候选版本。表内包含为选择切换点而强制执行的形状。分别捕获图，按 ABBA 和 BAAB 交替回放，舍弃 3 轮预热后取 20 轮中位数。每组使用 3 份输入检查最后一层的输出，验证换输入后的重放与即时执行一致。表中相对 L2 取三次最大值。[权重和启动检查](tuned_checks.txt)包含第 32 层的 checkpoint 测试，FP8 分块缩放向上取整到 2 的幂后相应调整权重，NVFP4 沿用原来的 K32 转换。输入均为合成的 gate/up 输出。

### V3 打包优化

每四个分数先分为左右两对。若左侧最小值大于等于右侧最大值就保留左侧，若右侧最小值严格大于左侧最大值就保留右侧，其余情况各保留较大的一个，平分时优先原位置靠前的元素。NVFP4 的每个分数仍按相邻两个元素计算。SwiGLU 中的指数结果如果小到 FP32 次正规数的范围，与 1 相加后会舍入到 1，因此使用 `ex2.approx.ftz.f32`。FP8、NVFP4 在计算当前一组时提前读取下一组 gate 和 up。BF16 保留直接加载。压缩和稀疏 GEMM 之间仍有一次全网格同步。

[与 V2 配对的逐项数据](bench_v3.csv)来自 GPU 5 上的 B200，K=17408，N=5120。两版在同一进程内使用相同模式、相同输入和六套轮换权重，CUDA Graph 回放按 ABBA 和 BAAB 交替。预热 3 轮后取 20 轮中位数，延迟单位为微秒。计时范围从 gate_up_proj 输出到 down_proj 输出。

| 行数 | BF16 V2 → V3 | FP8 V2 → V3 | NVFP4 V2 → V3 |
|---:|---:|---:|---:|
| 64，关闭 Split-K | 42.60 → 42.14 | 41.25 → 40.61 | 25.22 → 24.87 |
| 1024 | 143.58 → 138.59 | 116.67 → 101.54 | 83.00 → 70.30 |
| 4096 | 490.30 → 458.13 | 387.15 → 321.12 | 246.35 → 197.98 |
| 16384 | 1985.24 → 1791.18 | 1485.23 → 1203.50 | 962.47 → 759.36 |

72 组里 67 组中位数降低，另 5 组均在 16 行以内，最大回退 0.62%。每组使用三份输入，对最后一层输出和图回放进行逐元素验证。所有受测模式均与 V2 同模式完全一致。Split-K 与非 Split-K 之间仍存在原有的舍入差异。

[模型权重和启动次数检查](v3_checks.txt)使用 Qwen3.8-27B 三种精度的第 32 层 down_proj 权重和合成 gate/up 输入，覆盖 26 个组合。Profiler 在 8 种编译配置下均记录到单次 CUDA 启动。运行以下命令可与另一个目录中已解压的 V2 代码对比。模型目录位于项目根目录的上一级。

```bash
CUDA_VISIBLE_DEVICES=5 python -m mlp_sparse.bench_v3 /path/to/v2
CUDA_VISIBLE_DEVICES=5 python -m mlp_sparse.bench_v3 /path/to/v2 --check
```

另在 GPU 5 上用 FP8 SGLang 服务验证了两次请求，输入分别为 25 和 604 个 token。日志确认 64 层均使用了 Split-K 和双 SM 路径。该检查只验证执行路径和回答，未测服务吞吐。压缩包内的 `v2` 目录可直接作为上述命令的 V2 参数。

### V4 BF16 的分块选择

用 `MLP_SPARSE_IMPL=fused MLP_SPARSE_MIN_TOKENS=1` 启动新服务即可覆盖 Decode 和 Prefill。默认值仍为 `legacy`，FP8 和 NVFP4 的调度不变。BF16 沿用原有 2:4 规则、权重格式和 K 维累加顺序。每次只启动一个融合 kernel，gate_up_proj 独立执行。首次使用某种宽度需要编译，服务会在 CUDA Graph 捕获前预热。

| 输入行数 M | 每块输出形状 | 调度 |
|---|---|---|
| 1–128 | 128×48 | single |
| 129–256 | 256×96 | cluster96 |
| 257–512，769–1024 | 256×160 | cluster160 |
| 1025–1280，1793–2048 | 256×192 | cluster192 |
| 其他支持的行数，最多 16384 | 256×256 | cluster |

单 SM 版本使用 16 列的输出写回块。5120 列按 48 列向上取整得到 107 块，最后一块只有 32 列有效。按每个 SM 负责的打包工作量决定线程数，向上对齐到完整的 warp，并至少保留 CUTLASS 主循环需要的线程数。对于 256 行，V3 的 128×64 分块产生 160 个线程块。V4 的 256×96 分块产生 54 个双 SM 组，可在 B200 上一次驻留。切换点针对当前 B200、K=17408、N=5120 调优。

[投影测试](bench_v4_projection.csv)使用六份轮换权重，交替回放两版 CUDA Graph，取 20 轮中位数。[完整 MLP 测试](bench_v4_layer.csv)使用 BF16 模型第 32 层 gate、up、down 权重与随机隐藏状态，每轮轮换四种实现的起始顺序，再逆序回放，预热 4 轮，取 24 轮中位数。时间单位为微秒。正百分比表示 V4 耗时更低，wins 列表示 V4 获胜轮数。稠密输出与剪枝输出存在算法差异，逐元素相等检查只比较稀疏路径。

V4 在 256 行的完整 MLP 测试中耗时 126.44 微秒，V3 为 153.85，稠密为 128.98。16–64 行仍比稠密慢 0.56%–2.92%。513 和 1792 行沿用原来的双 SM 分块，完整 MLP 测试分别比 V3 慢 1.18% 和 1.55%。结果只代表本次单层测试，不能推算为端到端吞吐提升。

以下命令使用压缩包中 `v3` 目录下的旧版源码。项目目录中运行时，可以传入 V3 压缩包的解压目录。完整 MLP 测试默认从 `../model/Qwen3.8-27B` 加载权重，也可用 `--model` 指定模型目录。

```bash
CUDA_VISIBLE_DEVICES=5 python -m mlp_sparse.bench_v4 v3 --test projection
CUDA_VISIBLE_DEVICES=5 python -m mlp_sparse.bench_v4 v3 --test layer
CUDA_VISIBLE_DEVICES=5 python -m mlp_sparse.bench_v4 v3 --test profile
```

运行 `CUDA_VISIBLE_DEVICES=5 python -m mlp_sparse.bench_v4 v3 --test edges` 可验证动态线程数和分块边界。[V4 检查记录](v4_checks.txt)包含 277 种行数的逐元素对比、CUDA Profiler 计数、三种精度的权重检查和 BF16 SGLang 实际请求验证。5 条请求覆盖了 5 种调度方式，日志中每种方式都出现了全部 64 层。服务只做功能检查，未进行端到端吞吐对比。
