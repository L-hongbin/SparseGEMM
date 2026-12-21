# Qwen3.8-27B 在 B200 上的权重稀疏化方案

**已完成 64 层 MLP 的联合剪枝。** `gate_proj`、`up_proj`、`down_proj` 合计 171.13 亿个参数，占语言层线性权重的 70.28%。在单张 B200 上以 64 路并发、每路固定生成 2,048 个 token 测试，BF16、FP8、NVFP4 的整模吞吐分别提高 14.52%、6.79%、3.35%。本次只做 SparseGPT 剪枝和校准，未进行恢复训练，BF16 的 GPQA Diamond 从 88.384 降至 18.687。[xhigh 测试报告](../eval38/qwen38_xhigh_sparse_comparison.md)第 1.5 节列出各精度的任务结果，第 3 节列出吞吐。以下保留剪枝范围与方法的调研依据。

## 1. 公开方案通常剪哪些权重

**同一模型通常可以让多层、多个投影同时稀疏。** 例如对本机 64 层 MLP 统一剪 gate、up、down，部署时 192 个逻辑权重矩阵均应用各自的固定掩码。每个矩阵保留一半位置，三个投影合计仍保留一半 MLP 权重。校准可以按前向顺序逐组进行，gate 和 up 共享输入统计，各自选择保留位置，再用剪枝后的 SwiGLU 输出校准 down。单独测试各组可揭示哪一组引起精度变化，联合效果需单独测量。

| 范围 | 剪枝对象 | 公开依据 |
|:---|:---|:---|
| Transformer 块内全部大线性层 | SwiGLU 的 gate、up、down 和自注意力的 Q、K、V、O。通常跳过词嵌入和输出头 | [SparseGPT 的 LLaMA 实现](https://github.com/IST-DASLab/sparsegpt/blob/master/llama.py#L74-L85)明确列出七个投影。[Wanda 第 4 节](https://arxiv.org/pdf/2306.11695#page=5)统一剪块内线性层。[Red Hat 的 Sparse-Llama-3.1-8B](https://huggingface.co/RedHatAI/Sparse-Llama-3.1-8B-2of4)在全块 2:4 剪枝后另用 130 亿 token 蒸馏恢复精度 |
| 仅 MLP | gate、up、down，保留注意力 | [Elastix 对 Qwen3.6-27B 的 HyperPrune 复现](https://huggingface.co/elastix-ai/HyperPrune-Qwen3.6-27B-2to4)选择这三组权重。该模型与本机版本不同，只借鉴范围 |
| 选择性保留稠密层 | 根据每个投影的质量损失和实际形状的加速收益，整层或整组保留稠密 | [TensorRT 的稀疏策略选择说明](https://docs.nvidia.com/deeplearning/tensorrt/11.5.0/inference-library/data-formats-tensors.html)说明了部分符合稀疏格式的矩阵用稠密算法更快。具体选择需在目标后端验证 |

这些是有公开依据的做法，未按市场占有率排序。通用 LLaMA 剪枝方案没有直接验证本机的 Gated DeltaNet（GDN）递归状态路径。

## 2. 本地权重与优先级

按 BF16 checkpoint 的 `model.language_model.layers.*` 内二维投影权重统计，每个元素计一次。分母为 24,350,556,160 个参数，不含词嵌入、输出头、归一化、卷积、视觉和多 token 预测（MTP）模块。形状均为单层逻辑 `[输出通道, 输入通道]`。占比反映参数量，无法直接换算为延迟或加速比。

| 候选权重 | 层数 | 单层形状 | 占比 | 建议 |
|:---|---:|:---|---:|:---|
| MLP `gate_proj`、`up_proj` | 64 | 各 17,408 × 5,120 | 46.85% | 优先。保持 SGLang 的 `gate_up_proj` 合并调用 |
| MLP `down_proj` | 64 | 5,120 × 17,408 | 23.43% | 优先。单独测，再和 gate、up 合测 |
| GDN `in_proj_qkv`、`in_proj_z`、`out_proj` | 48 | 10,240 × 5,120、6,144 × 5,120、5,120 × 6,144 | 22.74% | 第二轮。先测 out，再测合并的 `in_proj_qkvz`，复核长序列误差 |
| 全注意力 `q_proj`、`o_proj` | 16 | 12,288 × 5,120、5,120 × 6,144 | 6.20% | 单独消融。Q 投影含输出门控，须保留打包顺序 |
| 全注意力 `k_proj`、`v_proj` | 16 | 各 1,024 × 5,120 | 0.69% | 初期保留。若只剪 Q，须计入拆分 `qkv_proj` 的调用代价，也可整组测试 QKV |
| GDN `in_proj_a`、`in_proj_b` | 48 | 各 48 × 5,120 | 0.10% | 保留稠密，矩阵小且参与状态更新 |

排除 MTP 后，本机 BF16 主模型共 27,356,728,560 个参数，含视觉、词嵌入和输出头。仅 MLP 按 50% 剪枝，置零位置约占主模型 **31.28%**。全模型存储还要计入索引、缩放因子、对齐及可能保留的稠密副本。

## 3. 稀疏 GEMM 如何落地

对 `Y = X Wᵀ`，令 `W` 为 `[N,K]`。沿每个输出行的输入通道 K 分组，固定掩码后将非零值和索引离线打包。对只接受稀疏 A 的内核，可计算 `Yᵀ = W_sparse Xᵀ`，通过布局描述输出，尽量避免额外转置。仅将部分权重写成零，常规稠密 GEMM 仍会执行完整乘法。[NVIDIA cuSPARSELt](https://docs.nvidia.com/cuda/cusparselt/) 和 [PyTorch 半结构化稀疏教程](https://docs.pytorch.org/tutorials/advanced/semi_structured_sparse.html)给出了压缩和调用路径。

| 本地精度 | B200 上的掩码 | 适配重点 |
|:---|:---|:---|
| BF16 | K 方向每 4 个标量保留 2 个 | 先用 cuSPARSELt，权重一次压缩、多次复用。理想打包下 4 个 BF16 从 64 bit 变为 32 bit 数值加 4 bit 索引，节省 43.75% |
| FP8 E4M3 | 每 4 个标量保留 2 个 | 本机 FP8 权重有 128 × 128 块缩放。核对 CUTLASS 或 cuSPARSELt 的缩放粒度和数据布局，单独量化重编码误差 |
| NVFP4 E2M1 | SM100a 的 `mxf4nvf4` v0 按相邻两数成对，每 8 个数的 4 对中保留 2 对 | 任意四选二标量掩码无法保证满足成对约束。仓库现有稀疏路径采用 VEC32，需核对原 VEC16 缩放。该 checkpoint 的注意力大投影实际为 FP8 |

格式见 [NVIDIA PTX ISA 的稀疏 tcgen05.mma.sp 章节](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-sparse-matrices)，尤其是 SM100a 的 `.kind::mxf4nvf4`。标准 2:4 方法扩到 NVFP4 时需要按对选择和补偿，不能将一般的 4:8 剪枝结果直接拿来用。

现有 `mlp_sparse/pack.py` 剪的是每个 token 的 SwiGLU 激活，`mlp_sparse/down.cu` 将激活作为稀疏 A，固定了 down 的维度。新路径要把压缩权重放到稀疏操作数一侧，重新适配形状、缩放、索引与输出布局。当前 Attention 稀疏剪的是运行时概率矩阵 P。权重实验应关闭这两处动态剪枝，QKᵀ、PV、KV 缓存和 GDN 状态更新都沿用稠密基线。

## 4. 掩码选择与验证

| 方案 | 核心步骤 | 用途 |
|:---|:---|:---|
| 绝对值剪枝 | 每组保留绝对值最大的两个权重 | 无需校准，快速验证打包和 kernel |
| [Wanda](https://arxiv.org/abs/2306.11695) | 对每个权重，用其绝对值乘对应输入通道在校准集上的 L2 范数，组内选前两名 | 首选低成本基线。down 使用真实 SwiGLU 输出做校准 |
| [SparseGPT](https://arxiv.org/abs/2301.00774) | 用输入二阶统计近似重建投影输出，剪枝时对保留权重做误差补偿 | 和 Wanda 在同一范围与校准数据上比较 |
| [MaskLLM](https://arxiv.org/abs/2409.17481) 或固定掩码蒸馏 | 前者在冻结权重时学习掩码，后者固定掩码、调整保留权重以拟合稠密教师 | 一次性剪枝损失过大且有训练预算时考虑 |

1. **准确性**　用独立于评测题目的文本、代码、推理和图文样本校准。先比较同一剪后权重在稠密和稀疏 GEMM 上的输出以排查实现问题，再对照原始稠密模型评估剪枝损失。低精度重编码另设不剪枝的对照。
2. **消融**　从同一份 BF16 稠密权重分别测试仅 gate + up、仅 down、全部 MLP。若某些层损失过大，逐层恢复并记录质量与吞吐变化。GDN 和全注意力投影分开评估。
3. **验收**　筛选时看层输出误差和验证集困惑度，候选方案用同一 xhigh 六项任务全量评测。性能只报告选定实现与同权重稠密版的差值，沿用单卡 B200、64 路、固定 2,048 个输出 token 口径，另行检查预填充和小批量解码是否回退。
