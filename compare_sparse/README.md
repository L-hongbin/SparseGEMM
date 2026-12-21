# Qwen3.8-27B-FP8 稀疏后端对比

## tritonm 优化后复测

[完整耗时](final_summary.csv)使用优化前的 tritonm.jsonl 和最终版本的 [28 轮请求](optimized_final.jsonl)。两次服务分别启动，配置与输入种子相同。表中 TTFT 单位为毫秒，吞吐单位为输出 tokens/s，均包含 prefill。小幅差异可能来自运行波动。

| 并发 × 输入长度 | 旧 TTFT | 新 TTFT | 旧吞吐 | 新吞吐 | 吞吐变化 |
|---|---:|---:|---:|---:|---:|
| 1 × 1024 | 56.16 | 55.98 | 126.07 | 127.44 | +1.09% |
| 1 × 4096 | 150.41 | 138.01 | 101.73 | 106.17 | +4.36% |
| 8 × 1024 | 264.49 | 262.27 | 648.11 | 655.48 | +1.14% |
| 8 × 4096 | 971.70 | 901.64 | 301.96 | 323.62 | +7.18% |

[与此前 FA4_sparse 的对比](final_vs_fa4.csv)中，8 × 4096 的 tritonm 首 token 比 FA4_sparse 晚约 21 ms，后续每 token 平均间隔约少 0.46 ms，整批吞吐差 0.31%。[单层对比](layer_optimized.csv)另行测量。优化前的单层记录保留在 [layer.csv](layer.csv)。首次优化后的复测 [optimized_summary.csv](optimized_summary.csv) 与最终复测趋势一致，最终版增加未对齐加载支持。

[服务日志](../tritonm/optimized_server.txt)显示稀疏 prefill 和 decode 均已启用。另有[短请求](../tritonm/optimized_probe.txt)和[中文检索](../tritonm/optimized_model.jsonl)用于验证模型输出。六项基线测评继续使用原后端。

## 实测口径

- GPU 6 单卡 B200，两个服务依次运行。权重文件、SGLang 版本、E4M3 KV 缓存、128-token 页、最大并发 8、上下文 8192、breakable prefill 和 full decode 图配置相同。使用 tritonm 原生 TCGen05 版与默认 fa4_sparse，关闭可选的 FA4 分段。两个内核均使用 2:4 压缩和 tcgen05.mma.sp，均直接读取分页 KV。Triton 用 SGLang 的逻辑 token 到物理槽位索引，FA4 用页表和 TMA。两条路径共用模型原有的线性注意力。使用独立的本地启动器，未修改环境内的 SGLang。
- 整模型使用 localhost 的 /generate 流式接口，发送相同种子的随机 token ID。每个场景 2 轮预热，5 轮计时取中位数，无提示词缓存命中。贪心解码并忽略 EOS，每条固定生成 64 个 token。该测试衡量性能，未验证回答质量。
- TTFT 为发出 HTTP 请求至收到第一个生成 token 的毫秒数。TPOT 为首末 token 时间差除以 63，含调度和流式开销。批量时先取该批各请求的中位数。吞吐为整批输出数除以发出请求至最后一个输出的秒数，包含 prefill。8×4096 输入超过预设图大小，按 SGLang 调度分为两次 16384-token prefill，期间可影响首批请求的 TPOT。
- GPU 5 单层实验让两个实现轮流访问同一份随机页、同一 Q 和相同逻辑 KV。计时从已写入 KV 开始，包含当前后端所需的 Q 量化，Triton 的空前缀 prefill 从 BF16 当前块输入，FA4 读取已量化的页。未计入模型其他层和元数据构造。CUDA Graph 采用 CUDA Event，Eager 为同步墙钟时间。14 轮中丢弃开头 2 轮。decode 的 splits_triton 列为显式分段数，整模型由 SGLang 自行调度。不同实现的在线缩放和分段舍入会影响输出，rel_l2 为相对 FA4 的输出差异。

## 复现

在仓库根目录运行单层计时。

```bash
CUDA_VISIBLE_DEVICES=5 python -m compare_sparse.layer > compare_sparse/layer_repeat.csv
```

GPU 6 先运行 bash compare_sparse/serve.sh tritonm，待服务就绪后在另一终端执行以下命令。完成后停止该服务。第二行和第三行分别使用已留存的 tritonm 基线和 FA4_sparse 结果。

```bash
python compare_sparse/service.py tritonm compare_sparse/repeat.jsonl
python compare_sparse/report.py tritonm repeat
python compare_sparse/report.py fa4_sparse repeat
```

## 单层分段数扫描

[分段数据](tuning.csv)来自 GPU 5 的 [tuning.py](tuning.py)。每个场景在同一进程使用相同随机页、长度、Q、K 和 V。页宽 128，Q 头 24，KV 头 4，头维度 256。计时覆盖 BF16 Q 转换、注意力和必要的分段归并。tritonm 当前块 prefill 还包括从 BF16 转 FP8 的 KV 量化。统一用 CUDA Graph 和 CUDA Event，轮换各实现的测量顺序，14 轮舍弃前两轮，取中位数。稠密参照为 FlashInfer TRTLLM-GEN FP8。这里比较算子延迟，未使用六项模型评测的请求。

FA4 的 unpacked 和 packed 表示不分段时关闭和开启 PackGQA。sN 为仅分 N 段，pN 同时启用 PackGQA，将同一 KV 头对应的六个 Q 头一起处理。tritonm 的数字为分段数。表中给出实测示例，单位为 µs，tritonm 对照分段数沿用 layer.py。

| decode 场景 | FA4 原配置 | FA4 实验 | tritonm 原配置 | tritonm 实验 | TRTLLM FP8 稠密 |
|---|---:|---:|---:|---:|---:|
| B1 4096 | 55.32 | p32 19.04 | 32 段 21.56 | 16 段 21.13 | 11.10 |
| B1 16384 | 184.34 | p32 24.71 | 64 段 45.63 | 32 段 33.41 | 17.19 |
| B1 65536 | 693.75 | p32 45.79 | 128 段 125.48 | 32 段 79.58 | 36.85 |
| B8 4096 | 61.70 | p4 29.72 | 8 段 44.15 | 4 段 39.97 | 15.49 |
| B16 4096 | 63.24 | p2 45.44 | 8 段 82.86 | 2 段 70.03 | 31.15 |

rel_l2_vs_default 只在同一稀疏实现内部比较，参考为上述原配置。[回放检查](tuning_checks.csv)同时改变页表、长度和 Q，含混合长度和空分段。同一分段数下 PackGQA 开关的输出逐元素一致。改变分段位置会改变 FP8 概率缩放和中间结果的舍入，不能把时延收益等同于模型质量不变。B64 4K 时 FA4 不分段已比 p2 快。服务端的图回放还需要根据实际长度和批量选取合适的分段数。此实验保持两个后端默认设置不变。

```bash
CUDA_VISIBLE_DEVICES=5 python -m compare_sparse.tuning
CUDA_VISIBLE_DEVICES=5 python -m compare_sparse.check_pack
```

## 原生 BF16 分页稀疏 Attention

GPU 6 实测 Qwen3.8-27B BF16 权重、BF16 KV、128-token 页，使用相同的 prefill 和 decode 图配置。两种后端各通过两条算术和五条检索请求。完整 Attention 层中 QK 和 PV 的输入均为 BF16，PV 采用 2:4 硬件稀疏。模型质量仍需基准评测。这组实验与 eval38 的 FP8 稠密补测分开。

在仓库根目录执行。需先停止占用同一端口的本实验服务。启动后在另一终端执行探针，测完停止服务，两条命令的后端名同时换为 fa4_sparse 即可验证另一条路径。

```bash
bash compare_sparse/serve_bf16.sh tritonm
bash compare_sparse/probe_bf16.sh tritonm
```

[GPU 5 单层计时](layer_bf16.csv)用 CUDA_VISIBLE_DEVICES=5 python -m compare_sparse.layer --bf16 生成。4K prefill 的图回放为 tritonm 547.96 µs、FA4_sparse 203.79 µs。单请求 4K decode 为 23.30 µs、64.32 µs。后者沿用 FA4_sparse 默认的非分段策略。13 个形状中两个实现输出间的最大相对 L2 差异为 0.305%。

## Decode 分段与并行归并

在 GPU 5 上运行 `CUDA_VISIBLE_DEVICES=5 python -m compare_sparse.replay_decode`。每种形状分别捕获两个后端默认和优化路径的 CUDA Graph，改变实际长度、页号和 Q 后回放，逐请求检查输出，再交替计时。下表为 [44 组回放](replay_decode.csv)中的单层延迟，单位为微秒。列中的默认值来自各自原有的稀疏路径。tritonm 对照组的分段数为表中 S，FA4_sparse 对照组不分段。混合长度按 `max(1, capacity // (i+1) - 13*i)` 构造。

| 精度 | batch | 容量 | 实际长度 | S | tritonm 默认 | 并行归并 | FA4_sparse 默认 | 分段并 PackGQA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP8 | 1 | 65536 | 128 | 128 | 14.63 | 10.53 | 10.80 | 16.91 |
| FP8 | 1 | 8192 | 4096 | 8 | 24.89 | 14.60 | 53.83 | 18.37 |
| FP8 | 1 | 65536 | 65536 | 128 | 123.60 | 72.23 | 693.08 | 49.16 |
| FP8 | 8 | 8192 | 4096 | 8 | 43.55 | 49.50 | 64.62 | 31.10 |
| FP8 | 16 | 8192 | 混合 | 8 | 64.30 | 59.73 | 117.31 | 70.87 |
| BF16 | 1 | 65536 | 65536 | 128 | 153.92 | 92.93 | 885.50 | 54.51 |

[第一轮](replay_first.csv)的 tritonm 在 batch 16 时每条只用两段，混合长度下最长请求拖慢了整个批次。[不同分段数的对照](split_trials.csv)支持增加并行度。最终选择单请求 32 段，其余小批次 16 段。长上下文和混合长度有收益，整批较短时可能较慢。FA4_sparse 的小批次采用 32 除以向上取整到 2 的幂的 batch，短请求有分段准备及合并开销。两个开关都保留默认关闭，评测队列显式启用。

分段会改变在线 softmax 的局部缩放和浮点舍入。相对自身默认稀疏输出，tritonm 与 FA4_sparse 的最大逐请求相对 L2 在 FP8 下分别为 2.60% 和 3.40%，BF16 下分别为 0.253% 和 0.361%。[保持相同分段的测试](tuning_checks.csv)中 PackGQA 开关下的 8 次回放逐位一致。此处耗时和数值差异不能推算模型吞吐或准确率。

运行 `CUDA_VISIBLE_DEVICES=5 Q38_REQUIRE_SPARSE_FP8=1 python -m compare_sparse.large_cache` 复现[大缓存检查](large_cache.csv)。将相同物理页移至偏移 2 GiB 以上后复用原 CUDA Graph，检查各自前后输出是否逐位一致。覆盖 262143-token decode、带长前缀的 129-token prefill、16384-token prefill 和 8、64 并发变长 decode。

## 大批次分页 Decode

设置 `Q38_BALANCED_DECODE=1`，在单 token、32 到 64 路的 Qwen 分页解码中启用新内核。该设置独立于之前的小批次优化。默认关闭，当前 xhigh 评测队列沿用旧配置。模型和算子测试均在 B200 上执行。

[单层](batch_decode.csv)和[长上下文](batch_long.csv)在 GPU 5 上使用相同的随机分页 KV、相同的请求长度和预先构造的索引。按轮次交替回放 CUDA Graph，每组 10 轮，每轮 4 次，舍弃前两轮后取单次耗时中位数，单位为微秒。包括新路径的工作分配、页号复制和结果归并。未计入服务调度、KV 写入和其余模型层。BF16 未测 TRTLLM 对照。[固定分段](batch_sweep.csv)和[动态分段预算](budget_sweep.csv)对照支持选用每批 5B 个槽位。BF16 等长 4K 从 168.57 增至 199.00 微秒，建议这类负载保留原路径。

[边界与重放检查](balanced_checks.csv)覆盖 batch 32、47、64，最大 262143 token。[单层输出检查](batch_errors.csv)和边界测试相对同后端优化前输出的逐请求最大相对 L2，FP8 下 tritonm 为 0.020%，FA4_sparse 为 3.44%，BF16 下分别为 0.018% 和 0.376%。FA4 分段会改变局部缩放、量化和归约顺序。保持分段一致时，仅跳过无效 warp 的压缩和指数计算，输出和 LSE 逐位一致。[反汇编](balanced_sass.txt)确认两种精度的稀疏 PV。输出误差不能直接换算成评测准确率。

[整模型吞吐](model_decode.csv)在 GPU 6 上分别启动 Qwen3.8-27B-FP8 服务。均为 E4M3 KV 和 FP8 Attention，稠密 TRTLLM 页大小为 64，稀疏后端为 128。64 路输入使用同一组随机 token。先预热前缀，各配置重复三次，取吞吐中位数。每轮从全部请求收到第 16 个 token 起，计时到全部收到第 144 个为止，共计 8192 个输出 token。不含首 token 等待时间，不能代表四项评测的完成速度。tail4k 组中 4 路输入为 32769 token，另 60 路最多 4537 token。小幅差异可能来自服务运行波动。

在仓库根目录执行以下命令。整模型脚本要求 GPU 6 空闲，依次运行各服务，原始数据写入同目录下对应的 JSONL。

```bash
CUDA_VISIBLE_DEVICES=5 python -m compare_sparse.check_balanced
CUDA_VISIBLE_DEVICES=5 python -m compare_sparse.check_instructions
CUDA_VISIBLE_DEVICES=5 python -m compare_sparse.batch_decode
CUDA_VISIBLE_DEVICES=5 python -m compare_sparse.batch_decode --long
CUDA_VISIBLE_DEVICES=5 python -m compare_sparse.batch_decode --budgets
CUDA_VISIBLE_DEVICES=5 python -m compare_sparse.batch_decode --sweep
for backend in tritonm fa4_sparse
do
    CUDA_VISIBLE_DEVICES=6 python -m compare_sparse.model_decode "$backend" base
    CUDA_VISIBLE_DEVICES=6 python -m compare_sparse.model_decode "$backend" balanced
done
CUDA_VISIBLE_DEVICES=6 python -m compare_sparse.model_decode dense base
python -m compare_sparse.report_decode
```

## FA4_sparse 分块流水线

对照组为 `Q38_BALANCED_DECODE=1` 的上一版，实验组为 `Q38_FA4_LOOKAHEAD=1`。均使用原生分页、相同的 FP8 或 BF16 KV 和 2:4 稀疏 PV。xhigh 评测服务沿用启动时配置，不加载这一轮优化。

[检查记录](scheduled_checks.txt)来自 GPU 5。对两种精度分别覆盖 batch 32、47、64，交替更新 Q、非连续页表和实际长度后用相同 CUDA Graph 回放，含全零填充、长度边界、最大 262144 token 和超过 2 GiB 的物理页偏移。66 组 BF16 输出按 16 位整数比较均逐位相同。新 FP8 和 BF16 二进制的 PV 描述符均设置了稀疏位。

[单层实测](scheduled.csv)在共享 B200 上使用固定 64 路并发、128-token 页。随机物理页映射和 QKV 对所有后端相同。每个场景交替计时 18 轮，每轮两次回放，去掉前三轮后取中位数。包括分段、注意力和归并。Dense 对照通过 FlashInfer 调用 TRTLLM 的 FP8 Decode，并对部分行用独立 FP32 稠密实现核实输出。表中最后一列取新版耗时除以 Dense 耗时再减一，负值表示新版耗时更低。

[IFBench 序列长度](scheduled_ifbench_lengths.json)来自 FP8 FA4_sparse xhigh 的 300 个输入长度及模型实际输出长度。模拟 64 路每步各进一个 token，完成即补下一题，隔 2048 步采样直至并发降到 64 以下。保留 16 组长度，用随机张量重建 KV。忽略实际调度、前缀命中、首 token 等待和模型其他层。16 组耗时中位数之和分别为上一版 3694.79、新版 2949.10、Dense 3161.04 微秒。共享卡上绝对数值有波动。

在仓库根目录执行以下命令。前两项仅在 GPU 5 上测试算子。第三项为 GPU 5 限制缓存的服务验证，第四项用于空闲的 GPU 6 上复现之前的大缓存场景。请逐项运行，避免并行占用同一张卡。

```bash
CUDA_VISIBLE_DEVICES=5 python -m compare_sparse.check_scheduled
CUDA_VISIBLE_DEVICES=5 python -m compare_sparse.bench_scheduled
CUDA_VISIBLE_DEVICES=5 python -m compare_sparse.model_scheduled
CUDA_VISIBLE_DEVICES=6 python -m compare_sparse.model_decode fa4_sparse lookahead
```

### 服务与整图验证

[分时启动的结果](scheduled_model.csv)使用同一张共享 GPU 5 和 Qwen3.8-27B-FP8 权重。KV 池上限 327680 tokens，80 个 Mamba 状态槽位，关闭前缀缓存。分别生成 64 路固定输入，每路贪心生成 256 个 token。记录最后一个请求达到 32 token 到第一个请求达到 224 token 期间的输出总数及时间，每组重复三次，报告中位数与范围。稀疏后端页大小 128，Dense TRTLLM 页大小 64。各服务分时启动，共享负载不同，不能用这组数值单独判断内核加速比。分时原始数据在 [scheduled_model.jsonl](scheduled_model.jsonl)，输出只保存 SHA-256 摘要。

[交替测试启动器](alternate_graphs.py)仅供测量，在独立 SGLang 测试进程内为同一批次大小保存两份完整的 Decode CUDA Graph，共用权重和实际分页 KV。每一步只回放一次，按 A、B、B、A 的顺序每四步切换，A 使用原分段内核，B 使用新分段内核。CUDA Event 在同一流上计时，异步读取已完成的记录。排除前 32 步和 224 步之后的尾部，只统计完全落入窗口的 16 步周期，减少时间漂移。此计时不包含 Prefill、采样和网络。独立测试工具不修改 SGLang 安装或评测进程。

[同服务交替回放](scheduled_graphs.csv)每个场景 3 次、36 个完整周期，每版共 288 步。等长 4K 整图平均耗时从 16.7022 降至 16.2557 ms，减少 2.67%，含 4 路 32K 长请求时从 17.5490 降至 16.5851 ms，减少 5.49%。两个场景各自 9 次生成的整批文本摘要一致，覆盖分时的新旧服务及交替运行。分时服务的吞吐分别下降 5.63% 和 3.83%，当时同卡另有任务且显存占用变化。判断内核对整图的影响优先看同服务交替结果，独占卡端到端吞吐仍需另测。

[BF16 复测](scheduled_bf16_recheck.csv)每轮回放一次，共 39 轮，舍弃前三轮。初测 tail32k 有一次明显回退，复测时由 1226 降至 1184 微秒，未能复现。BF16 的 mix4k 和 mix8k 两次测量均有约 1% 到 2% 的回退。BF16 混合负载建议保留原路径。

以下命令汇总已经保存的服务和交替回放数据。重新测量时可将 `model_scheduled`、`model_scheduled alternate` 的标准输出分别存入新的工作目录，保留原始测量。交替测量的 CUDA Event 记录在 `/tmp/q38_smoke5_alternate.log`。默认汇总使用存档 [scheduled_events.txt](scheduled_events.txt)，也可在命令行给出指定日志路径。

```bash
python -m compare_sparse.report_scheduled
python -m compare_sparse.report_alternate
CUDA_VISIBLE_DEVICES=5 python -m compare_sparse.bench_scheduled --bf16-recheck
CUDA_VISIBLE_DEVICES=5 python -m compare_sparse.model_scheduled alternate
```

## tritonm 128 个 key 的 Decode 块

[单层数据](tritonm_wide.csv)来自共享 B200 的 GPU 5，64 路，24 个 Q 头、4 个 KV 头、头维度 256。每行耗时单位为微秒，含分段归并。每轮轮换回放次序，共 18 轮，舍弃前三轮后取中位数。计时前准备随机 KV、分页索引和分段数。tritonm 使用 128-token 页，沿用 SGLang 的分段数计算，上限为 8。`default` 是未启用批量优化的 native 版本，`balanced` 是上轮 64-key 块优化，`wide` 是本次 128-key 块优化，`fa4_scheduled` 为启用调度优化的 FA4_sparse，`dense` 为 TRTLLM FP8。最后一列是每个批次相对 balanced 的逐请求最大输出相对 L2。

10 组合成长短请求中，FP8 的单层延迟相对 balanced 降低 6.58% 到 22.64%，BF16 降低 5.54% 到 25.87%。另从 IFBench 的 300 条请求统计重建 16 组 [64 路长度](scheduled_ifbench_lengths.json)，只回放长度，输入张量随机生成。将每组的延迟中位数等权平均，FP8 的 default、balanced、wide 分别为 488.35、423.45、349.16 微秒。wide 比 balanced 低 17.55%，同条件 FA4_sparse 和 Dense FP8 分别为 186.71 和 201.10 微秒。单层延迟不能直接换算成服务吞吐或测评成绩。

```bash
CUDA_VISIBLE_DEVICES=5 python -m tritonm.test_wide
CUDA_VISIBLE_DEVICES=5 python -m compare_sparse.check_balanced --wide
CUDA_VISIBLE_DEVICES=5 python -m compare_sparse.batch_decode --wide
CUDA_VISIBLE_DEVICES=5 python -m compare_sparse.model_scheduled tritonm_alternate
python -m compare_sparse.report_alternate --tritonm
```

[大缓存图回放](tritonm_wide_checks.csv)覆盖 32、47、64 路，两种精度共 18 组。图捕获后替换 Q、页表和有效长度，使用 2 GiB 及以上的缓存偏移，最长单请求 262143 个 token。与 balanced 相比，逐请求最大输出相对 L2 为 FP8 1.553% 和 BF16 0.190%。

[同服务交替回放](tritonm_graphs.csv)使用 Qwen3.8-27B-FP8、E4M3 KV，关闭前缀缓存。两个版本共用模型权重与实时 KV，按上面的 ABBA 方式各测 288 个完整 decode 前向步。64 路等长 4097-token 输入的整图平均耗时从 19.3602 降至 17.9669 ms，减少 7.20%。64 路中含 4 条 32769-token 输入时，从 21.0681 降至 20.0021 ms，减少 5.06%。同卡负载有波动，三个重复轮次中两组的耗时下降范围分别是 7.13% 到 7.27% 和 4.48% 到 5.68%。只测模型前向，未计入 prefill、采样和网络。

[三轮请求记录](tritonm_alternate.jsonl)中的吞吐和摘要都来自混合回放，无法单独推断两个版本各自的服务吞吐、生成文本一致性或准确率。汇总命令默认读取存档的 [CUDA Event](tritonm_events.txt)。重新测量时将 `model_scheduled tritonm_alternate` 的标准输出保存到 `compare_sparse/tritonm_alternate.jsonl`，再将日志路径 `/tmp/q38_smoke5_tritonm_alternate.log` 传给 `report_alternate --tritonm`。
