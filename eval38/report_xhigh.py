"""Report only fully scored results. Print live counts for ongoing jobs."""

from pathlib import Path
from xhigh import COUNTS, MODELS
import json

rows = json.loads(Path("summary_xhigh.json").read_text())
print(
    f'{"model":20} {"IF strict":>11} {"IF loose":>11} {"GPQA":>11} {"RealWorldQA":>12} {"ERQA":>11}  generated'
)
for m in MODELS:
    done = 0
    cells = []
    for task, n in COUNTS.items():
        r = rows[m][task]
        count = len(list(Path("results", m, task).glob("*.json")))
        done += count
        cells.append(f'{r["score"]:.2f}%' if "score" in r else f"{count}/{n}")
        if task == "ifbench":
            cells.append(f'{r["loose_score"]:.2f}%' if "loose_score" in r else "-")
    print(
        f'{m.removesuffix("_xhigh"):20} {cells[0]:>11} {cells[1]:>11} {cells[2]:>11} {cells[3]:>12} {cells[4]:>11}  {done}/{sum(COUNTS.values())}'
    )
