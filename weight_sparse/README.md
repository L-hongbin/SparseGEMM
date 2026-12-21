# Qwen3.8-27B 的 MLP 联合权重稀疏

BF16、FP8 和 NVFP4 均稀疏化 64 层的 `gate_up_proj` 与 `down_proj`。吞吐和 xhigh 任务结果见[测试报告](../eval38/qwen38_xhigh_sparse_comparison.md)第 1.5 和第 3 节。未经恢复训练的剪枝权重在推理和代码任务上失分明显，请将这些模型用于实验。

## BF16 权重

模型目录为 `/fsx/lihongbin/model/Qwen3.8-27B-BF16-MLP-SparseGPT-2of4`。只改 64 个语言层的 `mlp.{gate,up,down}_proj.weight`，保留原始 Hugging Face safetensors 形状、索引和其余张量。磁盘上的稠密布局显式存零，可作为稠密数值参考。运行时压缩格式和 GPU 架构有关，启动时生成后复用。

## 在 B200 上使用

从项目根目录运行，GPU 选择空闲卡。以下示例采用单卡 TP=1。

```bash
CUDA_VISIBLE_DEVICES=5 /opt/sglang/bin/python -m weight_sparse.launch \
    --model-path ../model/Qwen3.8-27B-BF16-MLP-SparseGPT-2of4 \
    --served-model-name q38 --host 127.0.0.1 --port 31205 \
    --max-running-requests 64 --cuda-graph-max-bs 64 --mem-fraction-static 0.86
```

使用专用入口才能保证 MLP 走稀疏 GEMM。启动时验证权重在每行 K 方向的每组四个位置中至多两个非零，随后用 `torch._cslt_compress` 替换该进程的权重缓冲区。此服务专用于推理，重载权重时需重启服务。每次调用用 `torch._cslt_sparse_mm` 分别计算合并 gate + up、down，保持原始 SwiGLU 激活。BF16 输入行数填充到 8 的倍数后裁剪，两个投影均无稠密回退。Attention 和 KV 用原始 BF16 路径。

## 构建和核验

`paths.py` 指定输入模型、构建目录和最终目录。已存在的最终目录不能被构建脚本覆盖。复现时将目标指向新目录。构建需要一份独立的模型副本和 [WikiText-2 raw 训练集](https://huggingface.co/datasets/Salesforce/wikitext/tree/main/wikitext-2-raw-v1)。运行环境为本机 `/opt/sglang/bin/python`。

```bash
cd weight_sparse
mkdir -p /tmp/q38
curl -fL https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet -o /tmp/q38/wikitext-train.parquet
python stage.py
CUDA_VISIBLE_DEVICES=5 /opt/sglang/bin/python -u prune.py
CUDA_VISIBLE_DEVICES=5 /opt/sglang/bin/python -u check.py
```

[剪枝方法采用 SparseGPT](https://arxiv.org/abs/2301.00774)。每层先对 gate、up 共享输入二阶统计，分别在每四个位置保留两个，并按列补偿剩余权重。再以剪枝后的 SwiGLU 结果校准 down，输出传给下一层。每块 128 列，阻尼为对角均值的 1%，随机种子 38，校准数据和起点记录于模型目录 `sparse_mlp.json`。无额外微调或蒸馏。

`check.py` 逐张量核对未变部分与原始 checkpoint，核对稀疏组，逐层比较剪枝权重在稠密和稀疏投影中的数值结果，并对真实权重执行 PyTorch profiler。结果保存在 `checks.json`。

## 端到端测试

在 `eval38` 目录执行以下命令。第一条使用 GPU 5 对照同负载的原始 BF16 稠密结果。计时后通过 SGLang 的 profiler 单独记录一次生成。服务日志、三轮计时及采样调用汇总保存于 `weight_sparse/`。其余三条可放在三个终端并行运行，分别负责 GPU 0–3 共享任务队列、代码与文档判题、分数汇总。任务文件和分数与激活稀疏实验隔离。

```bash
CUDA_VISIBLE_DEVICES=5 /opt/sglang/bin/python -u perf_weight24.py
/opt/sglang/bin/python -u queue_weight24.py
bash score_weight24.sh
CUDA_VISIBLE_DEVICES="" /tmp/ve38/bin/python -u score_weight24.py
```

`summary_weight24.json` 按任务展示完整得分。报告由 `report_attn_extra.py --write` 合并同精度稠密基线，输出到 `eval38/qwen38_xhigh_sparse_comparison.md`。

## FP8 和 NVFP4

两份低精度模型也只改 MLP 权重及对应的权重缩放。原始权重目录和 BF16 稀疏模型都保留。FP8 版本从 BF16 2:4 剪枝结果转换，E4M3 的权重按 128 × 128 共享二次幂缩放。NVFP4 从原始 BF16 投影单独校准，组内将两个相邻通道的归一化误差平方相加，八个位置保留两对，随后按 32 个数一组量化到 E2M1。磁盘按原模型格式将同一缩放写入两个相邻的 VEC16 槽。量化可能将小值舍入为零。原有 NVFP4 输入缩放、量化模型的非 MLP 张量和 FP8 KV 保持不变。

| 权重 | 独立模型目录 | 稀疏 GEMM |
|:---|:---|:---|
| FP8 | `../model/Qwen3.8-27B-FP8-MLP-SparseGPT-2of4` | CUTLASS SM100 MXFP8，A 为 2:4 稀疏权重，激活动态量化为 E4M3 |
| NVFP4 | `../model/Qwen3.8-27B-NVFP4-MLP-SparseGPT-pair4of8` | CUTLASS SM100 NVFP4，A 为成对 4:8 稀疏权重，激活按 VEC32 量化为 E2M1 |

`wgemm.cu` 采用 `OpClassBlockScaledSparseTensorOp`，以列主序写回转置 GEMM 的结果，供后续算子直接作为行主序 BF16 使用。`low.py` 负责打包和每次前向的输入量化。两个投影均直接分发给稀疏算子。运行时不会根据行数切换为稠密 GEMM。启动和回归测试命令可以在 `eval38/weight24.py` 和 `eval38/perf_weight24.py` 查看。

在项目根目录运行以下示例。使用 NVFP4 时，将 `bits=8` 改为 `bits=4`。

```bash
bits=8
case "$bits" in
  8) model=Qwen3.8-27B-FP8-MLP-SparseGPT-2of4 ;;
  4) model=Qwen3.8-27B-NVFP4-MLP-SparseGPT-pair4of8 ;;
esac
CUDA_VISIBLE_DEVICES=5 Q38_WEIGHT_BITS="$bits" Q38_WEIGHT_IMPL=split2_acc \
    /opt/sglang/bin/python -m weight_sparse.launch_low \
    --model-path "../model/$model" --chat-template ../model/Qwen3.8-27B/chat_template.jinja \
    --served-model-name q38 --host 127.0.0.1 --port 31205 \
    --attention-backend trtllm_mha --page-size 64 --kv-cache-dtype fp8_e4m3 \
    --max-running-requests 64 --cuda-graph-max-bs 64 --mem-fraction-static 0.86
```

从项目根目录执行下列步骤可在新目标目录复现构建和核验。运行时使用本机 `/opt/sglang/bin/python`，`stage.py` 与 `convert.py` 在 `weight_sparse` 目录下执行。

```bash
export CUDA_VISIBLE_DEVICES=5
for kind in fp8 nvfp4; do
  (cd weight_sparse && python stage.py "$kind" && /opt/sglang/bin/python -u convert.py "$kind")
  /opt/sglang/bin/python -u -m weight_sparse.check_low "$kind" --optimized
  (cd eval38 && Q38_WEIGHT_KIND="$kind" /opt/sglang/bin/python -u perf_weight24.py)
done
```

`check_low.py` 从磁盘读回新的权重和缩放，逐行核验硬件约束，将同一份量化输入和权重解码到 FP32 后做稠密参考乘法，再与稀疏 GEMM 的 BF16 输出对照。分别检查 1、64、257 行输入。整模 GPU trace 由 `perf_weight24.py` 单独录制并按 CUDA Graph 的 correlation ID 分组，记录每个投影的调用次数。

`eval38/schedule_weight_low.sh fp8` 和 `eval38/schedule_weight_low.sh nvfp4` 分别使用 GPU 0–1、2–3，要求对应精度的吞吐和调用验证完成。卡空闲才启动。结果目录为 `results/{fp8,nvfp4}_weight24_xhigh_extra`。额外的 `check_weight24_model.py` 使用 WikiText-2 raw 验证集前 8 段、每段 2,048 个 token，比较原始权重与剪枝权重走稠密和稀疏后端的困惑度，独立于六项 xhigh 评测。


### 低精度解码优化

FP8 和 NVFP4 默认使用 `Q38_WEIGHT_IMPL=split2_acc`。输入为 1–64 行时只补齐到 16 行的倍数，底层 CUTLASS 分块宽度保持 128。`tuned.py` 将 SwiGLU 和输入量化融合成一次 Triton 调用。gate + up 调用一次稀疏 GEMM，down 沿 K 分成两个 8,704 通道的片段，以批量稀疏 GEMM 并行计算，再把部分和以 FP32 相加后转换为 BF16。预填充超过 64 行时继续使用 `wgemm.cu`。解码需要额外保留 down 分段后的压缩权重布局。BF16 继续使用 cuSPARSELt，不经过这一分支。

`check_tuned.py` 对照原稀疏路径，检查各层在 1、17、64 行输入下合并 gate + up 的逐值一致性及完整稀疏 MLP 的相对 L2 误差。不同归约顺序会产生小的数值差异。`check_low.py --optimized` 单独对照稠密数值参考。最终版的性能、GPU trace 和数值校验使用 `_split2_acc` 后缀。性能只比较同精度原始稠密模型与最终稀疏实现。整模测量前请让 GPU 5 上的其他任务退出。

## 复核结果

压缩包保留算子源码、三轮计时、GPU trace、核验记录和评分汇总。模型权重、评测集、逐题回答和运行环境保存在测试机上。脚本依赖本机 SGLang、CUDA、CUTLASS 以及 `/tmp/q38` 下的数据。完整评测还需要本机 IFBench、LiveCodeBench 判题环境及 OmniDocBench 1.5。

从 `eval38/` 运行 `Q38_WEIGHT_KIND=nvfp4 /tmp/ve38/bin/python audit_weight24.py` 可复核 NVFP4，其他精度使用 `bf16` 和 `fp8`。审计脚本检查逐题 ID、目标、采样参数、算子配置和评分。OmniDocBench 解析连续且未闭合的 HTML 表格时，若整段没有 `</table>`，解析器直接返回空表格列表，原文继续参与后续匹配。此处理避免递归重复扫描，保留全部 1,355 页。
