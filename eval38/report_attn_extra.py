from pathlib import Path
import json, csv, os, time, sys, statistics
from decimal import Decimal as D
from markdown_it import MarkdownIt
from attn_extra import MODELS, COUNTS
from perf_xhigh_final import TASKS, OUT, LENGTH, launch

os.chdir(Path(__file__).resolve().parent)


def load(s):
    return json.loads(Path(s).read_text(), parse_float=D)


def table(s):
    return list(csv.DictReader(Path(s).open()))


dense = load("summary_xhigh.json")
extra = load("summary_mlp_extra.json")
mlp = load("summary_mlp.json")
names = ["BF16", "FP8", "NVFP4"]
base = ["bf16", "fp8_attn8", "nvfp4_attn8"]
metrics = [
    ("IFBench Strict", "ifbench", "score", 300),
    ("IFBench Loose", "ifbench", "loose_score", 300),
    ("GPQA Diamond", "gpqa", "score", 198),
    ("RealWorldQA", "realworldqa", "score", 765),
    ("ERQA", "erqa", "score", 400),
    ("LiveCodeBench v6", "lcb", "score", 1055),
    ("OmniDocBench 1.5", "omni", "score", 1355),
]
for src in (dense, extra, mlp):
    for m, tasks in src.items():
        cfg = load(m + ".config.json")
        assert cfg["reasoning_effort"] == "xhigh"
        if "_mlp_" in m:
            assert (
                cfg["mlp_layers"] == 64
                and cfg["settings"]["MLP_SPARSE_MIN_TOKENS"] == "1"
                and cfg["settings"].get("MLP_SPARSE_IMPL", "legacy") == "legacy"
            )
        if "tritonm" in m or "fa4_sparse" in m:
            assert cfg["sparsity"] == "P 2:4" and cfg["kv_cache_dtype"] == "fp8_e4m3"
            assert set(cfg["launches"]) == {"prefill", "decode"}
        for _, t, k, n in metrics:
            if (t in ["lcb", "omni"]) != (src is extra):
                continue
            d = tasks[t]
            assert d["generated"] == d["total"] == n and k in d
            if t != "omni":
                assert d["graded"] == n
                assert round(
                    100 * d["loose_correct" if k == "loose_score" else "correct"] / n, 3
                ) == float(d[k])
            if k == "score":
                assert {
                    int(p.stem) for p in Path("results", m, t).glob("*.json")
                } == set(range(n))


def diff(a, b):
    return f"{a-b:+.3f}" if a != b else "0.000"


def rate(a, b):
    return f"{100*(D(a)/D(b)-1):+.2f}%"


def fmt(a):
    return f"{a:.3f}"


def num(a):
    return f"{D(a):,.2f}"


scores = load("summary_attn_extra.json")
counts = {}
for m in MODELS:
    for t, n in COUNTS.items():
        files = {int(p.stem) for p in Path("results", m, t).glob("*.json")}
        assert files <= set(range(n))
        counts[m, t] = len(files)
        rec = scores[m][t]
        if "score" not in rec:
            continue
        cfg = load(m + ".config.json")
        assert cfg["reasoning_effort"] == "xhigh" and cfg["sparsity"] == "P 2:4"
        assert set(cfg["launches"]) == {"prefill", "decode"}
        assert cfg["kernel"] == m.split("_", 1)[1].removesuffix("_xhigh_extra")
        assert rec["generated"] == rec["total"] == len(files) == n
        if t == "lcb":
            assert rec["graded"] == n and round(100 * rec["correct"] / n, 3) == float(
                rec["score"]
            )
            assert {int(p.stem) for p in Path("grades", m).glob("*.json")} == files
        else:
            assert Path(m + ".metrics.json").exists()
approved = sum("score" in scores[m][t] for m, t in counts)
complete = approved == len(counts)
perf = {}
for w, variant in TASKS:
    p = OUT / f"{w}_{variant}.json"
    if p.exists():
        data = load(p)
        assert (
            data["weights"] == w
            and data["variant"] == variant
            and data["reasoning_effort"] == "xhigh"
        )
        assert (
            data["length"] == LENGTH
            and data["batch"] == 64
            and data["prompt_tokens"] == 9006
        )
        assert len(data["rounds"]) == 3 and all(
            r["tokens"] == 64 * LENGTH for r in data["rounds"]
        )
        assert data["tps"] == statistics.median(r["tps"] for r in data["rounds"])
        args, env = launch(w, variant)
        assert data["cmd"][1:] == args[1:] and data["env"] == env
        assert all(
            abs(r["tokens"] / r["seconds"] - r["tps"]) < D("1e-8")
            for r in data["rounds"]
        )
        perf[w, variant] = data["tps"]
lines = []


def block(s):
    lines.extend(s.strip().splitlines())
    lines.append("")


def row(*v):
    lines.append("| " + " | ".join(v) + " |")


def title(*v):
    row(*v)
    lines.append("|:---|" + "---:|" * (len(v) - 1))


block("""
# Qwen3.8-27B｜xhigh 推理稀疏化评测

**MLP 激活稀疏对代码生成和科学推理的影响最明显。** 三种权重在 LiveCodeBench 上均下降，BF16、FP8、NVFP4 分别下降 2.654、3.791、7.298 个百分点。GPQA Diamond 上也均下降，其中 NVFP4 下降 6.566 个百分点。

**Attention 稀疏的结果因后端和任务而异。** FP8 权重下，tritonm 的 IFBench Strict 提高 5.334 个百分点，但 GPQA Diamond 下降 3.536 个百分点。NVFP4 权重下，两种 Attention 稀疏后端的 GPQA 得分均未低于稠密基线，同权重的 MLP 激活稀疏则少答对了 13 题。

## 评测范围与读表方法

| 实验 | 模型权重 | 稀疏化对象 | xhigh 覆盖范围 |
|:---|:---|:---|:---|
| MLP 激活稀疏 | BF16、FP8、NVFP4 | 64 个语言层中进入 `down_proj` 的激活 | 6 项，每个配置 4,073 条 |
| Attention 稀疏 | FP8、NVFP4 | 16 个全注意力层中参与 `PV` 的注意力概率矩阵 P | 6 项，每个配置 4,073 条，分别测试 tritonm 和 FA4_sparse |

每组实验只开启一种稀疏方式。**稠密基线**指同一原始权重精度下 MLP 和 Attention 都未启用结构化剪枝。FP8、NVFP4 表示模型权重精度，两组量化模型的全注意力及 KV 缓存均使用 FP8 E4M3。BF16 基线使用 BF16 Attention 和 KV 缓存。

所有任务按百分制列出，越高越好。**Δ = 稀疏得分 − 同精度原始稠密模型得分**，单位为百分点，按表内三位小数相减。正数表示得分提高。IFBench 的 Strict 和 Loose 来自同一批 300 条回答，只计一个任务。
""")
block("""
## 1. MLP 稀疏

第 1.1 至 1.4 节评估激活稀疏，第 1.5 节评估联合权重稀疏。两组均保持 Attention 稠密。

激活稀疏保留全部 MLP 权重。对每个 token 的 SwiGLU 输出沿 17,408 维中间通道在线剪枝，再与 `down_proj` 权重相乘。预填充和解码均启用，保留一半激活位置。

| 权重 | 保留规则 | 稀疏投影实现 |
|:---|:---|:---|
| BF16 | 每 4 个连续激活按绝对值保留最大的 2 个 | BF16 压缩激活与 cuSPARSELt |
| FP8 | 每 4 个连续激活按绝对值保留最大的 2 个 | 每 128 个通道动态量化，使用 CUTLASS MXFP8 |
| NVFP4 | 相邻两数配对，每 4 对按平方和保留最大的 2 对，共保留 4/8 个位置 | 每 32 个通道量化，使用 CUTLASS NVFP4 |

精度评测使用 `legacy` 稀疏 MLP，启用阈值为 1 个 token。第 3 节单独测量最终优化版的吞吐。NVFP4 的投影权重另从每 16 个通道共享缩放重编码为每 32 个通道共享缩放，分差也可能受到这一转换的影响。
""")
cmp = table("comparison_mlp_six.csv")
for i, (name, b) in enumerate(zip(names, base)):
    block("### 1." + str(i + 1) + " " + name + " 权重")
    title("指标", "稠密", "MLP 激活稀疏", "Δ（百分点）")
    for label, t, k, n in metrics:
        a = b + "_xhigh"
        c = name.lower() + "_mlp_xhigh"
        if t in ("lcb", "omni"):
            u, v = extra[a + "_extra"][t][k], extra[c + "_extra"][t][k]
        else:
            u, v = dense[a][t][k], mlp[c][t][k]
        rows = [
            r
            for r in cmp
            if r["precision"] == name.lower()
            and r["task"] == t
            and (
                t != "ifbench" or r["metric"] == ("strict" if k == "score" else "loose")
            )
        ]
        assert len(rows) == 1 and [
            D(rows[0][x]) for x in ("dense_mlp_pct", "sparse_mlp_pct", "delta_pp")
        ] == [u, v, v - u]
        row(label, fmt(u), fmt(v), diff(v, u))
    lines.append("")
block("""
### 1.4 如何解读分差

- **代码生成**　LiveCodeBench 共 1,055 题。稠密切换到稀疏后，BF16 通过数从 949 降至 921，FP8 从 965 降至 925，NVFP4 从 946 降至 869。三组分别少通过 28、40、77 题。
- **推理长度**　同一任务中，达到输出上限的回答数分别从 6 增至 17、从 7 增至 22、从 9 增至 32。截断可能影响 pass@1，仅凭总数无法确定有多少失分来自截断。
- **文档解析**　BF16 和 FP8 的 OmniDocBench 分差分别为 −0.173 和 −0.433 个百分点。NVFP4 则提高 1.920 个百分点，方向与其代码生成结果相反。
""")
wdir = Path("../weight_sparse")
weights_ready = (wdir / "checks.json").exists() and Path(
    "summary_weight24.json"
).exists()
wperf = {}
weight_done = {}
weight_states = []
if weights_ready:
    block("""
### 1.5 MLP 权重稀疏 · gate_up_proj 与 down_proj 同时启用

64 层的 gate、up、down 共 192 个矩阵沿输入通道做静态剪枝。SparseGPT 用 WikiText-2 训练集的 128 段校准输入，每段 2,048 个 token。先校准 gate、up，再用剪枝后的 SwiGLU 输出校准 down。没有进行微调或蒸馏。各实验保留激活和 Attention 的全部位置。

- **BF16**　每四个标量选两个。将权重压缩后用 cuSPARSELt 计算。
- **FP8**　将相同的 BF16 剪枝权重量化为 E4M3，权重缩放块为 128 × 128。CUTLASS 稀疏 MXFP8 路径将每个缩放因子映射到两个 K64 段。
- **NVFP4**　从原始 BF16 权重重新校准，每 8 个标量按相邻两数成对并保留 2 对。CUTLASS 稀疏 NVFP4 路径沿 K 每 32 个标量共享一个块缩放，舍入可能使保留位置变为零。两种低精度实验均保留各自稠密模型的非 MLP 权重，任务分差包含 MLP 重新量化的影响。

FP8 和 NVFP4 在输入不超过 64 行时将 SwiGLU 与激活量化融合，并把 down 的 K 维分为两段。两段部分和用 FP32 保存和相加，再写回 BF16。超过 64 行时沿用整段稀疏 GEMM。

以下误差采用相同剪枝权重和相同输入数值的稠密乘法作为参考。每种精度分别核验 64 层、两个投影和 1、64、257 三种输入行数，共 384 次。任务得分则与同精度未剪枝的稠密模型比较。
""")
    for name, base_name in zip(names, base):
        w = name.lower()
        suffix = "" if w == "bf16" else "_" + w
        final_suffix = suffix + ("_split2_acc" if w != "bf16" else "")
        check_file = wdir / f"checks{final_suffix}.json"
        if not check_file.exists():
            check_file = wdir / f"checks{suffix}.json"
        score_file = Path(f"summary_weight24{suffix}.json")
        if not check_file.exists() or not score_file.exists():
            continue
        checks = load(check_file)
        assert (
            checks.get("projections", checks.get("changed")) == 192
            and len(checks["errors"]) == 384
        )
        max_err = max(e["relative_l2"] for e in checks["errors"])
        wr = load(score_file)
        weight_done[name] = sum("score" in r for r in wr.values())
        weight_states.append(
            f"{name} {sum(r['generated'] for r in wr.values())}/4073，已评分 {weight_done[name]}/6 项"
        )
        block(f"#### {name} 权重")
        note = f"两个投影的最大相对 L2 误差为 {100*max_err:.4f}%。"
        trace_file = wdir / f"inference_trace{final_suffix}.json"
        if trace_file.exists():
            trace = load(trace_file)
            stages = trace["sparse_dispatch"]
            assert "prefill" in stages and len(stages) > 1
            assert all(
                v == {"gate_up_proj": 64, "down_proj": 64} for v in stages.values()
            )
            note += f"SGLang 的 GPU trace 记录到预填充 128 次稀疏 GEMM、{len(stages)-1} 次解码图回放合计 {128*(len(stages)-1)} 次，每次前向两个投影各执行 64 次。"
            wp = load(wdir / f"performance{final_suffix}.json")
            if w != "bf16":
                assert wp["implementation"] == "split2_acc"
            assert (
                wp["dense"] == perf[w, "dense"]
                and wp["length"] == 2048
                and wp["batch"] == 64
            )
            assert len(wp["rounds"]) == 3 and all(
                r["tokens"] == 131072 for r in wp["rounds"]
            )
            assert wp["tps"] == statistics.median(r["tps"] for r in wp["rounds"])
            wperf[w] = wp["tps"]
        block(note)
        title("指标", name + " 稠密", "MLP 权重稀疏", "Δ（百分点）")
        for label, t, k, n in metrics:
            u = (
                extra[base_name + "_xhigh_extra"][t][k]
                if t in ("omni", "lcb")
                else dense[base_name + "_xhigh"][t][k]
            )
            r = wr[t]
            if k in r:
                assert r["total"] == r["generated"] == n
                row(label, fmt(u), fmt(r[k]), diff(r[k], u))
            else:
                progress = (
                    f"已生成 {r['generated']}/{n}" if r["generated"] else "排队中"
                )
                row(label, fmt(u), progress if r["generated"] < n else "评分中", "—")
        lines.append("")
        if "score" in wr["ifbench"]:
            r = wr["ifbench"]
            block(
                f"IFBench 的 300 条回答中有 {r['missing_think_close']} 条未检测到思考结束标记，{r['length']} 条达到输出上限。"
            )
        if "score" in wr["gpqa"]:
            r = wr["gpqa"]
            block(
                f"GPQA Diamond 的 198 题中答对 {r['correct']} 题。评分器在 {r['no_match']} 条回答中未匹配到 A–D 选项，"
                f"{r['length']} 条达到输出上限。两项计数可能重叠。"
            )
        if weight_done[name] == 6:
            code = wr["lcb"]
            baseline = extra[base_name + "_xhigh_extra"]["lcb"]
            block(
                f"LiveCodeBench 的通过数从 {baseline['correct']} 变为 {code['correct']}，达到输出上限的回答从 {baseline['length']} 变为 {code['length']}。"
                f"含思考过程的平均输出长度从 {baseline['mean_tokens']:,} 变为 {code['mean_tokens']:,} 个 token。"
            )
            audit_file = Path(f"audit_weight24{suffix}.json")
            if audit_file.exists() and "lcb" in (audit := load(audit_file)):
                c = audit["lcb"]
                block(
                    f"代码题中有 {c['missing_think_close']} 条回答缺少思考结束标记，"
                    f"其中 {c['stop_without_close']} 条由模型自行停止。"
                )
block("""
## 2. Attention 稀疏

保持 MLP 稠密，仅修改语言模型的 16 个全注意力层。48 个线性注意力层（GDN）和视觉编码器沿用原实现。预填充和解码都先做稠密的 QKᵀ 计算，再对每个查询沿 key 方向每连续 4 个位置保留得分最高的 2 个有效位置。保留项在整行上重新归一化，压缩后的概率矩阵 P 与 V 做稀疏矩阵乘。**KV 缓存仍保留原有 token，2:4 指 P 的保留规则。**

稠密基线使用 TRTLLM MHA，每页 64 个 token。tritonm 和 FA4_sparse 均使用 FP8 QK、FP8 稀疏 PV 和每页 128 个 token 的 KV 缓存。后端、分页和归约顺序也有变化，表中分差反映整套配置的差异。

本轮仅覆盖 FP8 和 NVFP4 权重，未测试 BF16 权重下的 Attention 稀疏精度。精度评测保持原有后端配置，第 3 节的吞吐测试另行启用优化后的解码调度。
""")
if not complete:
    block(
        f"**补测进度**　LiveCodeBench 和 OmniDocBench 已生成 {sum(counts.values()):,} / 9,640 条，完成评分 {approved} / 8 组。下表的分数只在对应任务全量评分后列出。"
    )
for i, (name, b) in enumerate(zip(names[1:], base[1:])):
    block("### 2." + str(i + 1) + " " + name + " 权重 · FP8 Attention")
    title("指标", "稠密", "tritonm", "Δ（百分点）", "FA4_sparse", "Δ（百分点）")
    for label, t, k, n in metrics[:5]:
        u, v, w = [
            dense[z + "_xhigh"][t][k]
            for z in (b, name.lower() + "_tritonm", name.lower() + "_fa4_sparse")
        ]
        row(label, fmt(u), fmt(v), diff(v, u), fmt(w), diff(w, u))
    for label, t, k, n in metrics[5:]:
        u = extra[b + "_xhigh_extra"][t][k]
        cells = [label, fmt(u)]
        for backend in ("tritonm", "fa4_sparse"):
            m = name.lower() + "_" + backend + "_xhigh_extra"
            v = scores[m][t].get(k)
            if v is None:
                progress = counts[m, t]
                cells.extend(
                    [f"已生成 {progress}/{n}" if progress < n else "评分中", "—"]
                )
            else:
                cells.extend([fmt(v), diff(v, u)])
        row(*cells)
    lines.append("")
block("""
### 2.3 两种后端的取舍

- **FP8 权重**　tritonm 在两项 IFBench 指标上得分更高。FA4_sparse 的 GPQA Diamond 更接近稠密基线，198 题中答对 174 题，稠密为 175 题，tritonm 为 168 题。
- **NVFP4 权重**　tritonm 在 ERQA 上得分最高，较稠密提高 1.750 个百分点。FA4_sparse 在 GPQA Diamond 上多答对 1 题，在 RealWorldQA 上与稠密得分相同。
""")
if complete:
    code = []
    for name, b in zip(names[1:], base[1:]):
        records = [extra[b + "_xhigh_extra"]["lcb"]] + [
            scores[name.lower() + "_" + backend + "_xhigh_extra"]["lcb"]
            for backend in ("tritonm", "fa4_sparse")
        ]
        details = "、".join(
            f"{backend} {rec['correct']} 题（截断 {rec['length']} 题）"
            for backend, rec in zip(("稠密", "tritonm", "FA4_sparse"), records)
        )
        code.append(f"- **{name} 代码生成**　1,055 题中通过的题数分别为{details}。")
    lines.extend(code)

    def omni_component(model, category, metric):
        values = load(model + "_xhigh_extra.metrics.json")
        return values[category]["all"][metric]["all"] * 100

    table_diff = omni_component("fp8_fa4_sparse", "table", "TEDS") - omni_component(
        "fp8_attn8", "table", "TEDS"
    )
    cdm_diff = omni_component(
        "nvfp4_fa4_sparse", "display_formula", "CDM"
    ) - omni_component("nvfp4_attn8", "display_formula", "CDM")
    lines.append(
        f"- **文档解析**　FA4_sparse 在两种权重下的变化方向不同。"
        f"FP8 的表格 TEDS 较稠密下降 {-table_diff:.3f} 个百分点，"
        f"NVFP4 的公式 CDM 较稠密提高 {cdm_diff:.3f} 个百分点。"
    )
    lines.append("")
block("""
## 3. 最终优化版与稠密版的整模吞吐

在同一张 B200 上分时运行。每次只开启一类稀疏算子，表中单位为输出 token/s，括号内为与同精度原始稠密版相比的吞吐变化率。正值表示吞吐提高。
""")
title(
    "权重",
    "稠密",
    "MLP 激活稀疏",
    *(["MLP 权重稀疏"] if weights_ready else []),
    "Attention · tritonm",
    "Attention · FA4_sparse",
)
for name in names:
    w = name.lower()
    u = perf.get((w, "dense"))
    cells = [name, num(u) if u else "待测"]
    for variant in ("mlp", "tritonm", "fa4_sparse"):
        v = perf.get((w, variant))
        if (w, variant) not in TASKS:
            cells.append("未测")
        elif u and v:
            cells.append(f"{num(v)}（{rate(v,u)}）")
        else:
            cells.append("待测")
    if weights_ready:
        cells.insert(
            3, f"{num(wperf[w])}（{rate(wperf[w],u)}）" if w in wperf else "待测"
        )
    row(*cells)
lines.append("")
if wperf:
    changes = "、".join(
        f"{w.upper()} {rate(v,perf[w,'dense'])}" for w, v in wperf.items()
    )
    block(
        f"联合权重稀疏相对各自稠密版的吞吐变化为 **{changes}**。第 1.5 节与本节使用相同的剪枝权重和稀疏后端。"
    )
if len(perf) == len(TASKS):
    block(
        "在这一固定负载下，BF16 的 MLP 激活稀疏与稠密版的三轮吞吐范围重叠，"
        "中位数差异较小。FP8 和 NVFP4 的 MLP 激活稀疏及两种稀疏 Attention "
        "后端的吞吐均低于同权重稠密版。"
    )
block("""
- **对比版本**　MLP 激活稀疏使用最终融合实现，BF16 按行数选分块，FP8 和 NVFP4 的 64 路解码开启 Split-K。Attention 使用 tritonm 的 128-key 宽块解码或 FA4_sparse 的前瞻调度。稠密基线保持同一权重和 KV 精度。
- **固定负载**　使用 IFBench 前 64 条输入，按 xhigh 模板渲染，共 9,006 个输入 token。关闭前缀缓存，64 路并发，每路固定生成 2,048 个 token，忽略提前结束。每个配置预热后测 3 轮，取吞吐中位数。
- **计时范围**　从本地发出整批请求到收到全部返回，包含预填充、解码与本地接口开销。固定长度吞吐用于比较实现，不能代替六项任务自然结束时的吞吐或精度。

## 4. 精度测试与评分口径

- **运行设置**　NVIDIA B200，SGLang，单卡 TP=1，最大并发 64。统一使用 Qwen3.8-27B 模板，开启思考，`reasoning_effort=xhigh`，`temperature=1.0`，`top_p=0.95`，`top_k=20`。每题采样一次，小幅分差需结合随机波动解读。
- **输出预算**　LiveCodeBench 最多 131,072 个 token，其余任务最多 65,536 个 token，均包含思考过程。达到上限的样本仍计入分母。统一取最后一个 `</think>` 之后的回答。若缺少结束标记，正常停止时按返回的完整文本评分，截断时按空回答处理。
- **任务指标**　IFBench 为 300 题的提示级通过率。GPQA Diamond 198 题、RealWorldQA 765 题、ERQA 400 题均统计准确率。LiveCodeBench v6 的 1,055 题按 Python 公私测试全部通过计算 pass@1。单个测试用例限时 6 秒，整题限 90 秒 CPU 时间，外层等待上限 100 秒，超时计为未通过。
- **文档评分**　OmniDocBench 1.5 共 1,355 页，采用 quick_match，综合分为文本相似度（1 − Edit）、表格 TEDS 和公式 CDM 的平均值乘 100。对缺少 LaTeX 表格标注的页面，评分适配器用已有 HTML 标注做匹配，保留原评分器对仅输出 LaTeX 表格的处理。若原文中完全没有 `</table>`，HTML 解析器直接返回空表格列表，原文继续参与后续匹配，所有页面均计分。
- **数据来源**　项目 `eval38/` 下的 `summary_xhigh.json`、`summary_mlp.json`、`summary_mlp_extra.json`、`summary_attn_extra.json`、`perf_xhigh_final/` 及各组 xhigh 配置记录。各实验按原始权重精度共用稠密基线。
""")
s = "\n".join(lines)
if not complete:
    s = s.replace(
        "6 项，每个配置 4,073 条，分别测试", "4 项已完成，另 2 项补测中，分别测试"
    )
if weights_ready:
    bf = load("summary_weight24.json")["gpqa"]
    if "score" in bf and len(wperf) == 3:
        intro = (
            "**MLP 联合权重稀疏提高了固定长度吞吐，但推理精度损失明显。** "
            f"单张 B200 上，64 路并发、每路生成 2,048 个 token 时，{changes}。"
            f"BF16 的 GPQA Diamond 从 {fmt(dense['bf16_xhigh']['gpqa']['score'])} 降至 {fmt(bf['score'])}。"
            "本次剪枝后未做精度恢复训练。"
        )
        if sum(weight_done.values()) == 18:
            lcb_pass = [
                load(f"summary_weight24{suffix}.json")["lcb"]["correct"]
                for suffix in ("", "_fp8", "_nvfp4")
            ]
            before = "、".join(str(extra[m + "_xhigh_extra"]["lcb"]["correct"]) for m in base)
            after = "、".join(map(str, lcb_pass))
            intro += (
                f"LiveCodeBench 共 1,055 题，三种精度的通过数分别从 {before} 降至 {after}。"
                "建议保留稠密模型用于代码生成和科学推理。"
            )
        s = s.replace("**MLP 激活稀疏", intro + "\n\n**MLP 激活稀疏", 1)
    coverage = (
        "6 项，每个配置 4,073 条"
        if sum(weight_done.values()) == 18
        else "、".join(weight_states)
    )
    s = s.replace(
        "| Attention 稀疏 |",
        f"| MLP 权重稀疏 | BF16、FP8、NVFP4 | 64 层的 `gate_up_proj` 和 `down_proj` 权重 | {coverage} |\n| Attention 稀疏 |",
    )
    s = s.replace(
        "`perf_xhigh_final/` 及",
        "`perf_xhigh_final/`、`summary_weight24*.json`、`../weight_sparse/` 及",
    )
html = MarkdownIt().enable("table").render(s)
assert html.count("<table>") == 8 + len(weight_done)
assert html.count("<tr>") == 8 + 2 + 3 + 21 + 14 + 3 + int(weights_ready) + 8 * len(
    weight_done
)
assert "medium" not in s.lower()
out = Path("qwen38_xhigh_sparse_comparison.md")
if "--write" in sys.argv:
    for target in (out, Path("/mnt/data") / out.name):
        temp = target.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(s)
        temp.replace(target)
print(
    time.ctime(),
    sum(counts.values()),
    "of 9640 generated,",
    approved,
    "of 8 scored,",
    len(perf),
    "of 10 performance tests",
)
for m in MODELS:
    print(
        m,
        *(
            f"{t} {counts[m,t]}/{n} score {scores[m][t].get('score','-')}"
            for t, n in COUNTS.items()
        ),
        "LCB graded",
        len(list(Path("grades", m).glob("*.json"))),
    )
if complete and len(perf) == len(TASKS):
    print("Attention scores and original performance measurements complete")
if weights_ready:
    print("Weight sparsity:", *weight_states)
