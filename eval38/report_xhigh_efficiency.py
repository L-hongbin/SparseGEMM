"""Export paired throughput and last-request TTFT from verified fixed-work measurements."""
from pathlib import Path
import json
import math
import re

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

BASE = Path(__file__).resolve().parent
ROOT = BASE / "perf_sglang_lengths"
LENGTHS = (4096, 8192, 16384, 32768)
KINDS = ("bf16", "fp8", "nvfp4")


def read(path):
    return json.loads(path.read_text())


def records():
    rows = {(r["kind"], r["variant"], r["length"]): r
            for r in read(BASE / "perf_sglang_lengths.json")["rows"]}
    for k in KINDS:
        suffix = "cslt_tuned" if k == "bf16" else "split3_acc"
        # Includes the corrected BF16 16K dense reference.
        for v, data in read(ROOT / f"{k}_down_only_{suffix}.json").items():
            for n, row in data.items():
                rows[k, "down" if v == "weight" else v, int(n)] = row
    for path in (ROOT / "supplement").glob("*.json"):
        for v, data in read(path).items():
            if v == "dense":
                continue
            for n, row in data.items():
                assert row["variant"] == v and row["length"] == int(n)
                rows[row["kind"], v, int(n)] = row
    return rows


def metrics(row, dense):
    n = row["length"]
    assert n == dense["length"] and row["kind"] == dense["kind"]
    assert row["batch_size"] == 64 and row["input_len"] == 9006
    assert row["total_output_tokens"] == 64 * n and row["num_early_stopped"] == 0
    assert 0 < row["last_ttft"] < row["latency"]
    total = (9006 + n) * 64 / row["latency"]
    output = row["total_output_tokens"] / row["latency"]
    assert math.isclose(total, row["overall_throughput"], abs_tol=0.02)
    return row["last_ttft"], row["overall_throughput"], output, dense["latency"] / row["latency"] - 1


def configurations(variant, label):
    if variant == "down":
        return [("dense", "Dense"), ("mlp", "激活稀疏"), ("down", "权重稀疏")]
    return [("dense", "Dense"), (variant, label)]


def down_scores(text):
    """Reuse the exact score cells (including the official column) from sections 1.2 and 2.2."""
    def grid(anchor):
        part = text.split(f'<a id="{anchor}"></a>', 1)[1]
        table = re.search(r"^\| 任务 \| 官方 \|.*?(?=\n\n)", part, re.M | re.S).group()
        return table, [line.strip("| ").split(" | ") for line in table.splitlines()]

    _, mlp = grid("mlp")
    old, weight = grid("down")
    width = (len(weight[0]) - 2) // len(KINDS)
    assert width in (2, 3) and len(mlp) == len(weight) == 9
    updated = []
    for index, (a, w) in enumerate(zip(mlp, weight)):
        assert a[:2] == w[:2]
        row = a[:2]
        for j, k in enumerate(KINDS):
            left, right = 2 + 2*j, 2 + width*j
            assert a[left] == w[right]
            if index == 0:
                row.extend([k.upper() + " " + name for name in ("Dense", "激活稀疏", "权重稀疏")])
            else:
                row.extend([a[left], a[left + 1], w[right + width - 1]])
        updated.append(row)
    return old, updated


def add_accuracy(book, text):
    _, grid = down_scores(text)
    sheet = book.create_sheet("down 精度对比")
    sheet.freeze_panes = "C3"
    sheet.sheet_view.showGridLines = False
    sheet.page_setup.orientation = "landscape"
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.fitToWidth = 1
    sheet.page_setup.fitToHeight = 1
    for col, title in enumerate(grid[0], 1):
        sheet.column_dimensions[get_column_letter(col)].width = 25 if col == 1 else 21
        if col < 3:
            sheet.merge_cells(start_row=1, end_row=2, start_column=col, end_column=col)
            sheet.cell(1, col, title)
        else:
            kind, mode = title.split()
            if mode == "Dense":
                sheet.merge_cells(start_row=1, end_row=1, start_column=col, end_column=col+2)
                sheet.cell(1, col, kind)
            sheet.cell(2, col, mode)
    for i, row in enumerate(grid[2:], 3):
        for j, value in enumerate(row, 1):
            value = value.strip("*")
            if j == 1 or value == "—":
                sheet.cell(i, j, value)
                continue
            score, _, suffix = value.partition(" ")
            cell = sheet.cell(i, j, float(score))
            cell.number_format = ("0.0" if j == 2 else "0.000") + (f'" {suffix}"' if suffix else "")
    for i, row in enumerate(sheet.rows, 1):
        sheet.row_dimensions[i].height = 25
        for cell in row:
            j = cell.column
            bg = ("173854", "54648C", "176E78", "325F97")[(j-3)//3+1] if i <= 2 else (
                "D9E6F2" if i == 9 else ("F2F6FA", "E2F3F2", "FFF1DB")[(j-3)%3] if j > 2 else "F2F6FA"
            )
            cell.fill = PatternFill("solid", fgColor=bg)
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.font = Font(name="Calibri", size=11, bold=i <= 2 or i == 9, color="FFFFFF" if i <= 2 else "18364B")
    sheet.merge_cells("A11:K11")
    sheet["A11"] = "激活稀疏筛选 down 的输入，权重稀疏只剪枝 down 的权重。括号为相对同精度 Dense 的变化，单位为百分点。"


def add_sheet(book, rows, variant, name, label, kinds):
    sheet = book.create_sheet(name)
    sheet.sheet_view.showGridLines = False
    sheet.freeze_panes = "B4"
    last = 1 + 3 * len(kinds)
    sheet.column_dimensions["A"].width = 22
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.fitToWidth = 1
    sheet.page_setup.fitToHeight = 1

    def put(i, j, value, bg, fg="18364B", bold=False, align="center", fmt=None):
        c = sheet.cell(i, j, value)
        c.font = Font(name="Calibri", size=11, bold=bold, color=fg)
        c.fill = PatternFill("solid", fgColor=bg)
        c.alignment = Alignment(horizontal=align, vertical="center", indent=int(align != "center"))
        if fmt:
            c.number_format = fmt

    def banner(i, message):
        sheet.merge_cells(start_row=i, end_row=i, start_column=1, end_column=last)
        put(i, 1, message, "173854" if i == 1 else "EBF1F5",
            "FFFFFF" if i == 1 else "304D62", i == 1, "left")
        sheet.cell(i, 1).alignment = Alignment(horizontal="left", vertical="center", wrap_text=True, indent=1)
        sheet.row_dimensions[i].height = 42 if last == 4 else 28

    banner(1, f"Qwen3.8-27B    /    {name}    ·    B200 单卡 TP1    ·    64 个请求    ·    每请求输入 9,006 tokens")
    sheet.merge_cells("A2:A3")
    put(2, 1, "输出与配置", "294B68", "FFFFFF", True)
    for i, kind in enumerate(kinds):
        j = 2 + i * 3
        color = {"bf16": "54648C", "fp8": "176E78", "nvfp4": "325F97"}[kind]
        sheet.merge_cells(start_row=2, end_row=2, start_column=j, end_column=j + 2)
        put(2, j, kind.upper(), color, "FFFFFF", True)
        for t, title in enumerate(("TTFT (s)", "Total tok/s", "Output tok/s")):
            put(3, j + t, title, color, "FFFFFF", True)
            sheet.column_dimensions[get_column_letter(j + t)].width = (22, 25, 25)[t]
    for i in (2, 3):
        sheet.row_dimensions[i].height = 23
    line = 3
    for n in LENGTHS:
        if not any((kind, variant, n) in rows for kind in kinds):
            continue
        for v, display in configurations(variant, label):
            line += 1
            sheet.row_dimensions[line].height = 25
            bg = {"dense": "F2F6FA", "down": "FFF1DB"}.get(v, "E2F3F2")
            put(line, 1, f"{n//1024}K · " + display,
                bg, bold=v != "dense", align="left")
            for i, k in enumerate(kinds):
                r = rows.get((k, v, n))
                values = metrics(r, rows[k, "dense", n]) if r else None
                for j in range(3):
                    fmt = "#,##0.00"
                    if values and v != "dense":
                        delta = values[0] / rows[k, "dense", n]["last_ttft"] - 1 if j == 0 else values[3]
                        fmt += f'" ({delta:+.2%})"'
                    put(line, 2 + i * 3 + j, values[j] if values else "未测", bg,
                        bold=j == 2, align="right", fmt=fmt)
    banner(line + 2, "TTFT 为最后一个请求的首 token 延迟。Total 统计输入和输出，Output 仅统计输出，均除以整批耗时。")
    banner(line + 3, "括号为相对同精度、同输出长度 Dense 的变化。TTFT 越低越好，Total 与 Output 越高越好。")


def table(rows, variant, label, kinds):
    columns = [k.upper() + " " + m for k in kinds for m in ("TTFT (s)", "Total tok/s", "Output tok/s")]
    lines = ["| 输出与配置 | " + " | ".join(columns) + " |", "| --- |" + " ---: |" * len(columns)]
    changes = {v: [] for v, _ in configurations(variant, label)[1:]}
    for n in LENGTHS:
        if not any((kind, variant, n) in rows for kind in kinds):
            continue
        for v, display in configurations(variant, label):
            cells = [f"{n//1024}K · " + display]
            deltas = []
            for kind in kinds:
                r = rows.get((kind, v, n))
                if r is None:
                    cells.extend(["未测"] * 3)
                    deltas.extend([None] * 3)
                    continue
                d = rows[kind, "dense", n]
                ttft, total, output, change = metrics(r, d)
                for val, delta in ((ttft, ttft / d["last_ttft"] - 1), (total, change), (output, change)):
                    cells.append(f"{val:,.2f}" + (f" ({delta:+.2%})" if v != "dense" else ""))
                    deltas.append(delta)
            if v != "dense":
                changes[v].append(deltas)
            lines.append("| " + " | ".join(cells) + " |")
    for n in (3, 4):
        for v, display in configurations(variant, label)[1:]:
            if len(changes[v]) < n:
                continue
            prefix = display + " · " if variant == "down" else ""
            cells = [f"**{prefix}4K–{LENGTHS[n-1]//1024}K 平均变化**"]
            for vals in zip(*changes[v][:n]):
                cells.append(f"**{sum(vals)/n:+.2%}**" if None not in vals else "—")
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def update_sections(rows):
    path = BASE / "qwen38_xhigh_results.md"
    text = path.read_text()
    variants = [("fa4_sparse", "FA4"), ("mlp", "MLP"), ("weight", "联合剪枝"), ("down", "权重稀疏")]
    blocks = []
    for variant, label in variants:
        kinds = ("fp8", "nvfp4") if variant == "fa4_sparse" else KINDS
        body = [table(rows, variant, label, kinds)]
        timings = configurations(variant, label)[1:]
        if variant == "fa4_sparse":
            if ("bf16", variant, 4096) in rows:
                body.extend(["", "##### BF16 · FA4", "", table(rows, variant, label, ("bf16",))])
                kinds = KINDS
            body.extend(["", "<details>", "<summary>TritonM 原有测速结果</summary>", "",
                         table(rows, "tritonm", "TritonM", ("fp8", "nvfp4")), "", "</details>"])
            timings.append(("tritonm", "TritonM"))
        body.extend(["", "<details>", "<summary>查看整批耗时（秒）</summary>", "",
                     "| 输出与配置 | " + " | ".join(k.upper() for k in kinds) + " |",
                     "| --- |" + " ---: |" * len(kinds)])
        for n in LENGTHS:
            if not any((k, variant, n) in rows for k in kinds):
                continue
            for v, name in [("dense", "Dense")] + timings:
                if not any((k, v, n) in rows for k in kinds):
                    continue
                fields = [f"{n//1024}K · {name}"]
                for k in kinds:
                    row = rows.get((k, v, n))
                    fields.append(f"{row['latency']:,.2f}" if row else "—")
                body.append("| " + " | ".join(fields) + " |")
        body += ["", "</details>"]
        blocks.append("#### SGLang 效率测试\n\n" + "\n".join(body))
    markers = re.compile(r"^#### SGLang (?:端到端输出吞吐（tok/s）|效率测试)\n.*?^</details>(?=\n\n(?!<details>))", re.M | re.S)
    it = iter(blocks)
    text, count = markers.subn(lambda _: next(it), text)
    assert count == 4
    old, grid = down_scores(text)
    combined = "\n".join("| " + " | ".join(row) + " |" for row in grid)
    before, after = text.split('<a id="down"></a>', 1)
    path.write_text(before + '<a id="down"></a>' + after.replace(old, combined, 1))


def export_markdown(rows):
    lines = [
        "# Qwen3.8-27B 固定输出效率对比", "",
        "单卡 B200，TP=1。每批 64 个请求，每个请求输入 9,006 个随机 token，输出长度固定。", "",
        "TTFT 取最后一个请求收到首个 token 的时间，越低越好。Total 统计输入和输出，Output 只统计输出，两者均除以整批耗时，越高越好。括号表示相对同精度、同输出长度 Dense 的变化，按原始计时计算。", "",
        "[Excel 和绝对差值](qwen38_xhigh_efficiency.xlsx) · [六项任务与效率汇总](qwen38_xhigh_results.md)", "",
    ]
    sections = [("fa4_sparse", "Attention · FA4", "FA4", ("fp8", "nvfp4"))]
    if ("bf16", "fa4_sparse", 4096) in rows:
        sections.append(("fa4_sparse", "BF16 Attention · FA4", "FA4", ("bf16",)))
    sections.extend([("mlp", "MLP 激活稀疏", "MLP", KINDS),
                     ("weight", "联合权重剪枝", "联合剪枝", KINDS),
                     ("down", "down 投影 · MLP 激活稀疏与权重稀疏", "权重稀疏", KINDS)])
    for variant, title, label, kinds in sections:
        lines.extend(["## " + title, ""])
        lines.extend([table(rows, variant, label, kinds), ""])
    (BASE / "qwen38_xhigh_efficiency.md").write_text("\n".join(lines))


def differences(book, rows):
    sheet = book.create_sheet("绝对差值")
    sheet.freeze_panes = "D2"
    sheet.sheet_view.showGridLines = False
    sheet.append(["配置", "精度", "输出", "Δ TTFT (s)", "Δ Total tok/s", "Δ Output tok/s"])
    for v, label in (("fa4_sparse", "FA4"), ("mlp", "MLP 激活"), ("weight", "联合剪枝"), ("down", "权重稀疏")):
        for n in LENGTHS:
            for k in KINDS:
                if (k, v, n) not in rows:
                    continue
                r, d = rows[k, v, n], rows[k, "dense", n]
                diff = [a - b for a, b in zip(metrics(r, d)[:3], metrics(d, d)[:3])]
                sheet.append([label, k.upper(), f"{n//1024}K", *diff])
    for j in range(1, 7):
        sheet.column_dimensions[get_column_letter(j)].width = 23
    sheet.auto_filter.ref = sheet.dimensions
    for i, row in enumerate(sheet.rows, 1):
        sheet.row_dimensions[i].height = 23
        for c in row:
            c.alignment = Alignment(horizontal="center", vertical="center")
            c.font = Font(name="Calibri", size=11, bold=i == 1, color="FFFFFF" if i == 1 else "18364B")
            color = "173854" if i == 1 else ("E2F3F2" if i % 2 else "F2F6FA")
            c.fill = PatternFill("solid", fgColor=color)
            if i > 1 and c.column >= 4:
                c.number_format = "+#,##0.00;-#,##0.00;0.00"


if __name__ == "__main__":
    data = records()
    export_markdown(data)
    update_sections(data)
    wb = Workbook()
    wb.remove(wb.active)
    add_sheet(wb, data, "fa4_sparse", "Attention FA4", "FA4", ("fp8", "nvfp4"))
    if ("bf16", "fa4_sparse", 4096) in data:
        add_sheet(wb, data, "fa4_sparse", "BF16 FA4", "FA4", ("bf16",))
    add_sheet(wb, data, "mlp", "MLP 激活稀疏", "MLP", KINDS)
    add_sheet(wb, data, "weight", "联合权重剪枝", "联合剪枝", KINDS)
    add_sheet(wb, data, "down", "down 效率对比", "权重稀疏", KINDS)
    add_accuracy(wb, (BASE / "qwen38_xhigh_results.md").read_text())
    differences(wb, data)
    out = BASE / "qwen38_xhigh_efficiency.xlsx"
    wb.save(out)
    check = load_workbook(out)
    assert check.worksheets[0]["C5"].value == 7496.03
    assert "-3.93%" in check.worksheets[0]["C5"].number_format
    print(out, check.sheetnames)
