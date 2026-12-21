# Qwen3.8-27B 本地测评

在本目录执行 `python report.py` 查看成绩。分数只在该项全量评分后展示，分数以外的分数线表示生成进度。`summary.json` 每约 90 秒更新，`bash status.sh` 查看每张卡的日志。每道题的最终回答、用量、结束原因和请求配置在 results/模型/任务/题号.json。原始思考文本不保存。

- GPU 0、3 分担 BF16 偶数和奇数题，GPU 1 跑 Qwen FP8，GPU 2 跑 NVIDIA NVFP4。单卡 SGLang，统一 Qwen 原版模板，medium，开启思考，温度 1，top_p 0.95，top_k 20。每题 1 次采样。LiveCodeBench 最大输出 131070 tokens，其他 65535，包含思考部分。
- IFBench 使用 AllenAI 测试集和官方 strict prompt accuracy。GPQA Diamond 使用作者 GitHub 数据，固定种子 42 打乱选项。RealWorldQA 和 ERQA 用原题，按最终答案规范化匹配，ERQA 按 visual_indices 插图。
- LiveCodeBench code_generation_lite release_v6 包含 test 到 test6，使用官方通用 Python 提示和 testing_util，公私测试全部通过计为正确。代码在无网络的独立 PID 命名空间内以非特权用户在只读 chroot 执行。每个测试用例限时 6 秒，判题进程的 CPU 时间上限为 90 秒，外层单题等待上限为 100 秒。若 unshare 无法转发退出信号，补测脚本会在相同隔离与限额下用 `isolate.sh --monitor-cpu` 重试。仅在收到 SIGKILL 且 CPU 时间达到 90 秒时将该信号判为超时，其他异常保留待重试。
- OmniDocBench 1.5 使用 1355 页、Markdown 转录提示、官方 v1_5 quick_match，综合分取文本 1−Edit、表格 TEDS 和公式 CDM 的平均值乘 100。
- 开放式生成采用单次随机采样，结果用于模型之间的本地对比。提示、抽取和采样方式与模型卡可能有差异。
- 服务由 serve.sh 启动，run.py 按 GPU 编号派发请求并跳过已经落盘的题。score.py 负责汇总，score.py lcb 负责程序执行。数据和评分运行环境在本机 /tmp，下次重启机器前需保留。不要同时重复启动相同任务。

## 补测 FP8 KV、FP8 Prefill 和 FP8 Decode

使用原 FP8 和 NVFP4 权重，结果标记为 fp8_attn8 和 nvfp4_attn8。旧的仅 KV 补测在启动前取消。两组新评测沿用原来的六个题集、采样参数、评分器和长度上限。GPU 0、3 先分别执行两组任务。GPU 1、2 等各自基线生成进程退出且全部结果文件齐备后，才切换至对应模型的同配置副本。每道题在生成期间持有独占文件锁。长短题交错排队，复跑跳过已写入的题目。

serve_fp8attn.sh 选择 B200 的 trtllm_mha、fp8_e4m3、页大小 64、Mamba extra_buffer。fp8_attention.py 在 FlashInfer 启动 TRTLLM-GEN 的两个入口检查 Q、K、V 都是 E4M3 且头维度为 256，输出为 BF16。检查覆盖语言模型的完整注意力，另外的 GDN 层和图像编码沿用各自原有实现。未启用 2:4 剪枝。verify_attn8.py 还核对服务信息、日志和一条算术探针，保存 *.config.json。在 GPU 1 和 2 上的副本使用 .1 和 .2 文件名后缀。

运行 python report.py 查看基线和补测。带百分号的分数表示全量评分完成。分数未出时展示生成数和题数。结果目录为 results/fp8_attn8 和 results/nvfp4_attn8，评分写入 summary_attn8.json。评分服务用 CPU，与基线评分分离。工作进程在各自队列耗尽时停止自己的服务。

从本目录复跑时先确认没有同组任务，GPU 0 和 3 空闲，再分别执行以下命令。每个进程可独立运行，第三、四个命令只需各启动一次。已存在的结果将保留。

```bash
python -u bench_attn8.py 0
python -u bench_attn8.py 3
CUDA_VISIBLE_DEVICES="" /tmp/ve38/bin/python -u score.py attn8 lcb
CUDA_VISIBLE_DEVICES="" /tmp/ve38/bin/python -u score.py attn8 score
```

## 四组在线稀疏 FP8 评测

`queue_sparse8.py` 每分钟检查一次 summary.json、summary_attn8.json。三组原始基线和两组稠密 FP8 Attention 的六项都已生成并全量出分后，等 GPU 0–3 及对应端口空闲再启动。等待时不加载模型。单实例文件锁防止队列重复启动，每组服务和评分分开记日志，服务故障时最多重试两次，只补缺失的样本。

| GPU | 权重 | 在线稀疏后端 | 结果目录 | 端口 |
|---|---|---|---|---|
| 0 | FP8 | tritonm | results/fp8_tritonm | 31220 |
| 1 | FP8 | FA4_sparse | results/fp8_fa4_sparse | 31221 |
| 2 | NVFP4 | tritonm | results/nvfp4_tritonm | 31222 |
| 3 | NVFP4 | FA4_sparse | results/nvfp4_fa4_sparse | 31223 |

每组沿用上文六项、4,073 个输入和采样参数。全注意力层使用 128-token 分页、FP8 E4M3 KV，prefill 与 decode 都用 FP8 QK、对 P 在线做 2:4 剪枝压缩、用稀疏 Tensor Core 做 PV。保留 GDN 和视觉编码器。启用 `TRITONM_IMPL=native`、`TRITONM_TUNE_DECODE=1` 或 `FA4_SPARSE_SPLIT_KV=auto`。启用 `Q38_REQUIRE_SPARSE_FP8=1`，在 Qwen 全注意力适配器中检查精度和回退条件。每组先核对服务信息、进程环境和 prefill/decode 分发日志，进行短请求验证，证据存入同名 .config.json。分段策略改变浮点归约顺序，结果可能和关闭分段时不同。

在 eval38 下运行 `python queue_sparse8.py --check` 查看缺少的评分，`tail queue_sparse8.log` 查看后台队列，`python report.py` 查看进度和全量分数，`python comparison_sparse8.py` 查看与同权重稠密 FP8 Attention 的差值。评分写入 summary_sparse8.json，全部完成后队列生成 comparison_sparse8.csv。每题仅一次随机采样，稠密 TRTLLM 与两个稀疏后端的实现和分页也有区别，分差不能单独归因于剪枝。

若进程退出，确认原因并修复后可用 `python -u queue_sparse8.py` 续跑，依赖当前节点 /tmp 下的题集和评分环境。离线测试用 `python test_sparse8.py`。

## GPQA Diamond 和 IFBench 判分复核

初次评测的 summary 文件和原始回答留作历史记录。新版本 score.py 在 GPQA 最后一行先移除 Markdown 标题标记，避免漏判形如 `## **D**` 的答案。IFBench 默认仍为 prompt-level strict，另行复算 prompt-level loose 便于区分两种口径。

在本目录运行 `CUDA_VISIBLE_DEVICES="" /tmp/ve38/bin/python audit_text.py`，校验题目、选项和标签，并将九组结果的复评分数写入 audit_text.csv。列名带 pct 的列为百分制，其余成绩列为正确数或通过数。未提取到答案的样本仍纳入分母。使用 `CUDA_VISIBLE_DEVICES="" python audit_template.py` 比较 BF16 服务记录的输入 token 数与本地 medium、xhigh 模板渲染长度。最终回答与生成 token 数差距过小的记录仅供排查，不代表能证实模型的结束方式。

这两项均为原输出复核，不涉及重新生成。Qwen 模型卡没有完整说明这两项的采样次数、题目模板和评分规则，不宜将官方成绩与本地分差直接解释为量化或稀疏造成的损失。

## xhigh 四项补测

七组均测 IFBench、GPQA Diamond、RealWorldQA、ERQA。BF16 权重沿用 BF16 缓存和 Triton 默认路径。FP8 和 NVFP4 权重分别用 TRTLLM 稠密 FP8、tritonm 稀疏 FP8 及 FA4_sparse 在线稀疏 FP8。GPU 0–3 各跑一个单卡服务，完成一组后领取下一组。每次评测先用相同消息分别请求 medium 和 xhigh，检查后者的输入长度增加了当前模板对应的 42 tokens。配置存放于各自的 *_xhigh.config.json。

本轮开启思考，temperature 1.0、top_p 0.95、top_k 20，每题采样一次。输出预算含推理和最终回答。新请求仅 LiveCodeBench v6 用 131072，其余任务均为 65536。本轮没有重跑 LiveCodeBench 或 OmniDocBench。原 medium 六项保留当时的 131070、65535 历史设置。

运行 `python report_xhigh.py` 查看进度，`tail queue_xhigh.log` 查看后台任务。每组 1663 道题，完成的小项自动评分。summary_xhigh.json 同时记录 IFBench 严格和宽松两项 prompt-level 分数、触顶数和未检测到思考结束标记的数量。comparison_xhigh.csv 对比相同指标，medium 的 GPQA 使用复核后分数。需要恢复任务时用 `python -u queue_xhigh.py`，已存在的回答会被保留，文件锁防止重复启动。队列结束时自动执行 `CUDA_VISIBLE_DEVICES="" /tmp/ve38/bin/python score_xhigh.py --once`。

## 吞吐统计

`python throughput.py` 读取 medium 的六项任务，`python throughput.py xhigh` 仅读取已经完成的四项 xhigh 任务。输出 token 数包含思考。分母为各副本从服务就绪到最后一题返回的秒数之和，包含预填充和收尾时间，排除加载、预热和评分。统计 decode 时另外筛选 64 并发的日志采样，按整批活跃 token 数分桶，报告每桶吞吐中位数。桶下界分别为 128、256、512、1024 Ki tokens，上界分别为 256、512、1024、1536 Ki tokens。并发、实际长度分布与调度差异仍会影响测量。

## MLP 的两项 xhigh 补测

本轮补齐 LiveCodeBench v6 的 1,055 题和 OmniDocBench 1.5 的 1,355 页。三种权重各跑稠密与稀疏 MLP，同一权重下 Attention、KV 和模板相同。共 14,460 条新回答。原来四项的回答、服务日志和吞吐统计独立保留。本轮仍用原稀疏实现。GPU 0 跑 BF16 稀疏，GPU 3 跑 BF16 稠密，GPU 1 和 2 分别跑 FP8 和 NVFP4，各自先稀疏再稠密。CPU 使用原有隔离判题器和文档评分器。

在 eval38 下运行 `python report_mlp_extra.py` 查看生成及判题进度，`python report_mlp_extra.py --export` 更新六项对比和本轮吞吐。补测输出保存在 `results/*_xhigh_extra/`，每项全量完成后才在 `summary_mlp_extra.json` 和 `comparison_mlp_six.csv` 中给分。LCB 为单次 pass@1，OmniDocBench 为前述综合分。吞吐只计本轮两项，若服务中断重启则跳过该组。排查时看 `queue_mlp_extra.log`、各服务和客户端日志。队列退出后可用 `MLP_SPARSE_IMPL=legacy python -u queue_mlp_extra.py` 续跑。

## Attention 的两项 xhigh 补测与最终版性能

`queue_attn_extra.py` 使用 GPU 0–3 分别生成 FP8 tritonm、FP8 FA4_sparse、NVFP4 tritonm、NVFP4 FA4_sparse 的 LiveCodeBench v6 和 OmniDocBench 1.5 结果。服务沿用原四项的 xhigh Attention 配置，检查模型、FP8 KV、预填充与解码分发。每组 2,410 条，写入 `results/*_xhigh_extra` 下独立的后端目录。稠密对照复用同权重的已完成测评。评分由 `bash score_attn_extra.sh` 独立执行，LiveCodeBench 保持原有隔离，OmniDocBench 复用 HTML 标注适配器。可从当前目录运行 `python report_attn_extra.py` 检查进度，`--write` 同步更新 Markdown。后台 `bash watch_attn_extra.sh` 每两分钟检查一次，完整得分和性能齐备后退出。

`perf_xhigh_final.py` 在 GPU 5 分时启动最终优化版和同权重稠密服务。每次重放 IFBench 前 64 条输入的 xhigh token ID，核对输入长度。每路固定生成 2,048 个 token，仅用于比较整模性能。保留启动参数、后端日志和三轮测量值，按配置保存至 `perf_xhigh_final/`。不写入精度评测的结果目录。
