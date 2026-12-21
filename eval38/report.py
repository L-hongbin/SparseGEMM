from pathlib import Path
import json

rows = json.loads(Path("summary.json").read_text())
if Path("summary_attn8.json").exists():
    rows.update(json.loads(Path("summary_attn8.json").read_text()))
if Path("summary_sparse8.json").exists():
    rows.update(json.loads(Path("summary_sparse8.json").read_text()))


def cell(model, task):
    entry = rows[model][task]
    if "score" in entry:
        return f"{entry['score']:.2f}%"
    n = len(list(Path("results", model, task).glob("*.json")))
    return f"{n}/{entry['total']}"


print(f"{'Benchmark':13}", *(m.upper().ljust(max(13, len(m))) for m in rows))
for task in rows["bf16"]:
    print(f"{task:13}", *(cell(m, task).ljust(max(13, len(m))) for m in rows))
