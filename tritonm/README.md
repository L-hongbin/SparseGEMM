# tritonm — SGLang 的 2:4 GQA Attention

在本机 B200、Triton 3.7.1 Gluon、SGLang 0.5.21 上验证。目标模型 Qwen3.8-27B 和 Qwen3.8-27B-FP8 的完整注意力使用 24 个 Q 头、4 个 KV 头、头维度 256。只修改通过 tritonm.launch 启动的进程里的 Triton 分发，保留 GDN、视觉层、其他进程和已安装的 SGLang 源码。实验性近似推理，默认关闭。

## 原生 BF16 与 E4M3 分发

在 SM100、头维度 256 的 native 分支，Q 和 KV 均为 BF16、K/V 缩放均为 1 时，直接以 BF16 计算 QK 和 2:4 稀疏 PV，FP32 计算最大值、指数、分母和输出累加。prefill 新 KV 保留 BF16，decode 直接读取 BF16 槽位。KV 为 E4M3 时仍使用 FP8 计算。旧的 TRITONM_IMPL=warp 分支只支持 FP8 稀疏。其他不满足适配条件的组合回退至 SGLang 的原实现。

每 64 个键，BF16 的 32 个保留概率用 16 个 TMEM 列，位置元数据再用四列。每行与相隔 8 个 lane 的同伴交换半字，匹配 BF16 元数据布局。编译时校验四条 K16，再合并为两条 K32 的 tcgen05.mma.sp。PTX 的 kind::f16 同时用于 BF16 和 FP16，BF16 稀疏描述符为 0x8410494。该版本使用了 Triton 私有编译接口，升级后需重新验证。

[数值和机器指令检查](bf16_checks.txt)验证所有 2:4 选择、尾块、变长前缀和分段。BF16 decode 检查样例每线程 255 个寄存器，报告 4 个 spill。另有[未对齐缓冲区检查](storage_checks.txt)、[FP8 回归](fp8_regression.csv)、[整模型服务日志](bf16_server.txt)和[中文检索](bf16_model.jsonl)。启动方式及单层测试见 [BF16 对比](../compare_sparse/README.md)。

## E4M3 路径的性能与验证

默认 native 路径保留稳定 2:4 选择、FP32 在线归一化、E4M3 和原生稀疏 PV。SGLang 的缓存仍按物理槽位访问。新 K/V 在一次 Triton 调用中完成缩放和饱和量化，各查询头和查询块复用结果。每个新 token 临时占用 2048 字节（4 个 KV 头 × 256 维 × K/V），4K 请求每层约 8 MiB。历史 KV 无须复制。

每次对齐加载先提交 K、V 两个 cp.async 组。QK 完成后复用 K 缓冲区，稀疏 PV 完成后复用 V 缓冲区。下一块的读取与本块的计算重叠。地址或行跨度未对齐到 16 字节时使用同步加载，剪枝和 PV 保持一致。两个保留的概率用一条 E4M3x2 转换打包。每行八个压缩字和两个元数据字分开写入 TMEM，省去填零和拼接。因果 prefill 先调度较长的查询块，减少最后几批只剩少数 SM 工作的时间。

[GPU 5 同进程对比](optimized.csv)使用同一组输入和随机排列的 128-token 页，交替回放优化前后的 CUDA Graph，每轮调用 5 次，共 10 轮，舍弃前 2 轮取中位数。prefill 计入新 KV 量化，decode 计入 split-KV 归并。13 组 BF16 输出逐元素相等。用 [before.patch](before.patch) 在临时目录还原前一版，运行 python -m tritonm.compare 可复测。该补丁仅用于复测本次版本。

| 单层场景 | 之前 µs | 当前 µs | 加速倍数 |
|---|---:|---:|---:|
| Prefill B1 1024 | 115.64 | 42.72 | 2.71 |
| Prefill B1 4096 | 1052.78 | 396.28 | 2.66 |
| Prefill B1 8192 | 3727.26 | 1441.17 | 2.59 |
| Decode B1 4096 | 22.32 | 19.76 | 1.13 |
| Decode B1 65536 | 183.81 | 122.43 | 1.50 |
| Decode B8 4096 | 58.28 | 41.83 | 1.39 |
| Decode B64 4096 | 446.28 | 241.35 | 1.85 |

[数值和反汇编检查](optimized_checks.txt)覆盖 16 组 decode、5 组单请求 prefill、两批包含不同前缀的变长请求、六种 2:4 位置、未对齐缓冲区和 E4M3 饱和转换。相对同样剪枝的 FP32 softmax 和 PV，最大相对 L2 分别为 decode 2.62%、prefill 2.36%。被检查的 decode 内核每线程 246 个寄存器、零溢出。分数近似来自剪枝与量化，未重测六项模型质量基准。

[稠密 Triton 对比](optimized_dense.csv)和 [FA4_sparse 对比](../compare_sparse/layer_optimized.csv)分别使用各自脚本的输入、缩放和分段数。单层 4K prefill 约为稠密 Triton 的 3.21 倍，仍需 FA4_sparse 约 1.89 倍的时间。B1、16K decode 慢于稠密 Triton。模型级结果见 [SGLang 复测](../compare_sparse/README.md)。

## 运行

在 sparse_gemm 根目录执行。smoke.sh 使用 GPU 5、端口 31205、上下文 8192 和 E4M3 KV。服务就绪后在另一终端运行 probe.py。普通 SGLang 服务使用原始启动命令即可恢复稠密计算。

```bash
bash tritonm/smoke.sh
python tritonm/probe.py
```

单独验证和计时前停止临时服务。

```bash
export CUDA_VISIBLE_DEVICES=5
python -m tritonm.test
python -m tritonm.test_bf16
python -m tritonm.metadata
python -m tritonm.prefill
python -m tritonm.storage_test
python -m tritonm.compare
python -m tritonm.bench
```

## 数据流

- [backend.py](backend.py) 接管常规因果 extend 和 split-KV decode。SM100、BF16 或 E4M3 KV、256 维和常规 GQA 以外的配置请检查分发条件。自定义 mask、窗口、sinks 等不符合条件时调用原实现。其他独立后端和 unified extend 不受影响。日志中的 tritonm sparse 表示命中，CUDA Graph 回放不会重复打印。
- [native.py](native.py) 以 64 个逻辑 KV token 为一块，按索引读取前缀。原生版 Prefill 同时处理 128 个查询，FP8 路径将当前块 K/V 按标量缩放转为 E4M3。Decode 按 SGLang 的 32 对齐规则分段，复用原生第二阶段，最后乘回 V 的比例。FP8 路径的 Q 直接转 E4M3，K 的反量化因子并入 softmax_scale。
- QK 稠密计算。先做因果和尾部掩码，再按连续四项选最大的两项，同分优先较小索引，按原位置顺序打包。有穷 logits 上排序等价于在 P 上选前二。每四项只计算两个指数，保留项重新归一化。分母、在线最大值和累加用 FP32。FP8 路径的未归一化概率乘 256 后转 E4M3，PV 后补偿。不会在显存中物化完整 P。
- Triton 3.7.1 Gluon 暂无稀疏 TCGen05 接口。本目录的 [lowering.py](lowering.py) 为单个 Gluon JIT 对象创建私有编译器，校验 FP8 128×256×64 的两个 K32 PV 指令、地址和描述符，将它们合成一条 K64 的 tcgen05.mma.sp.cta_group::1.kind::f8f6f4。编译缓存键包含此文件的哈希。PTX 模式变化会显式报错，换 Triton 版本时应重新验证。QK 使用稠密 tcgen05.mma。Q、K、V 经过共享内存。FP8 模式下每行压缩 P 占 TMEM 的八列，位置编码占接下来两列。QK、PV 分别用 mbarrier 两个相位确认完成。输出累加器采用与 TMEM 加载一致的寄存器分布，在该布局中直接完成归一化与输出。参考 [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-sparse-matrices-sparsity-selector)。
- 运行 tritonm.launch 默认使用原生版。设 TRITONM_IMPL=warp 可复现 [旧版](kernel.py)。旧版的 PTX mma.sp 被编译成 HMMA.SP，新版在 [测试记录](native_checks.txt) 中检查同一个描述符寄存器的 0x8410014 及 UTCQMMA tmem，并排除 HMMA.SP。

## 历史记录（本轮优化前）

[Decode](native_checks.txt) 覆盖 16 组长度、变长分段、乱序索引、同分和非单位比例，最长 65535。[Prefill](native_checks.txt) 覆盖五种长度与前缀组合。相对于同样剪枝的 FP32 softmax 和 PV，最大相对 L2 分别为 2.62% 和 2.23%。metadata.py 用单位阵 V 核对所有六种位置组合。[旧版服务日志](server.txt) 和 [旧版模型输出](probe.txt) 只验证链路可用。尚未评测剪枝造成的模型分数变化。模型未提供 KV 缩放参数，本机默认 1.0。

[GPU 5 同进程计时](comparison.csv) 包含默认稠密 Triton、旧版 warp 稀疏和新版 TCGen05 稀疏。单层 Attention 包含 decode 分段归并。每组 CUDA Graph 连续执行 10 次，交替测量 14 轮，舍弃前两轮后取中位数。前缀为空的 prefill 默认实现可直接计算 BF16 当前块，两个稀疏版本均包含转 FP8 的开销。4K prefill 比旧版快 7.80 倍，比稠密快 1.21 倍。decode 时每个 KV 头只有 6 个有效查询，其余行填充到 128。单请求 4K 比旧版慢，所有实测 decode 仍慢于稠密。比例仅代表算子延迟。

## 历史模型验证

GPU 5 的 [服务日志](native_server.txt) 验证 Qwen3.8-27B-FP8 启用了 E4M3 KV、稀疏 prefill 和 decode，decode 使用 CUDA Graph，prefill 关闭图捕获。先运行 bash tritonm/smoke.sh，待服务就绪后运行 python tritonm/probe.py 和 Q38_PORT=31205 python fa4_sparse/model_check.py。[两条短请求](native_probe.txt) 和 [五条中文检索](native_model.jsonl) 均符合预期，最长输入 2574 token。测试使用贪心解码、关闭思考、上限 32 token，仅用于验证推理链路。

## 小批量 Decode 的并行归并实验

`TRITONM_TUNE_DECODE=1` 适用于 native 的 BF16 和 FP8 GQA，24 个 Q 头、4 个 KV 头、头维 256。单条请求切成 32 段，batch 2 到 16 切成 16 段，每段按 64 个 key 对齐，归并时屏蔽空段并行计算加权和。可复用的暂存空间优先使用 SGLang 原分配。更大 batch 仍走原稀疏计算和 SGLang 归并。该开关默认关闭。详见 [变长图回放](../compare_sparse/replay_decode.csv) 和 [长上下文寻址测试](../compare_sparse/large_cache.csv)。

## 32 到 64 路单 token Decode

启动时设置 `Q38_BALANCED_DECODE=1`。在 native 路径、24 个 Q 头、4 个 KV 头、头维度 256 下，每个分段只对末尾不完整的 KV 块掩码。两个 warp 各自维护一半的分母，遍历完 KV 后合并一次，沿用原来的 2:4 剪枝和压缩、稀疏 PV、分段数与归并。FP8 和 BF16 均可用，分母累加顺序变化会产生舍入差异。与小批次开关 `TRITONM_TUNE_DECODE=1` 可同时使用。默认关闭。见[单层与整模型测试](../compare_sparse/README.md#大批次分页-decode)。

## 128 个 key 的 Decode 块

启动 SGLang 前设置 `TRITONM_WIDE_DECODE=1`，通过 `python -m tritonm.launch` 使用。默认关闭。此开关已包括上述 `Q38_BALANCED_DECODE` 的分母归并优化，并沿用相同的 32 到 64 路分发条件。CUDA Graph 按捕获时的批大小选择内核。小批量开关可以独立开启。Prefill 沿用原实现。

每个 CTA 用 16 个 warp 处理 128 个 key，分四组计算在线 softmax 分母，最大值归约与每四个元素保留两个的比较独立执行。保留原生分页的物理槽位索引和 SGLang 分段边界，无需重排 KV。第一块覆盖 TMEM 的 FP32 输出，后续块先按新的行最大值重缩放，再直接执行累加式稀疏 PV。每块 E4M3 用两条 K64 指令，BF16 用四条 K32 指令。QK 仍做稠密计算。PTX 转换在编译时检查指令数量、描述符、累加谓词和偏移，遇到未知布局会报错。

[数值与指令检查](wide_checks.txt)覆盖 1 到 65535 个 key、1 到 8 个分段、相同分数、非单位 FP8 缩放、乱序槽位和全部六种位置组合。对同样执行 2:4 剪枝的 FP32 参考，68 个样例各跑两种精度，最大输出相对 L2 为 FP8 2.6723% 和 BF16 0.2275%。检查还覆盖每段的 logsumexp。块宽变化会改变概率量化前的局部最大值和浮点累加顺序，新旧输出存在差异。参见[计时和复现方式](../compare_sparse/README.md#tritonm-128-个-key-的-decode-块)。
