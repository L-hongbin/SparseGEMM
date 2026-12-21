"""Live MLP benchmark counts, completed scores only."""

import json
from pathlib import Path
from mlp_xhigh import BASES, COUNTS, name


def report():
    directory = Path(__file__).parent
    summary = directory / "summary_mlp.json"
    scores = json.loads(summary.read_text()) if summary.exists() else {}
    print(
        f'{"model":18} {"IF strict":>11} {"IF loose":>11} {"GPQA":>10} {"RealWorldQA":>12} {"ERQA":>10}  generated'
    )
    for base in BASES:
        tag = name(base)
        row = scores.get(tag, {})
        cells = []
        total = 0
        for t, n in COUNTS.items():
            info = row.get(t, {})
            count = len(list((directory / "results" / tag / t).glob("*.json")))
            total += count
            cells.append(f'{info["score"]:.2f}%' if "score" in info else f"{count}/{n}")
            if t == "ifbench":
                cells.append(
                    f'{info["loose_score"]:.2f}%' if "loose_score" in info else "-"
                )
        print(
            f"{tag:18} {cells[0]:>11} {cells[1]:>11} {cells[2]:>10} {cells[3]:>12} {cells[4]:>10}  {total}/{sum(COUNTS.values())}"
        )


if __name__ == "__main__":
    report()
