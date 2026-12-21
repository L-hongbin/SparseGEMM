"""Compare complete scores with like-for-like weights, without mixing partial samples."""

from pathlib import Path
import csv
import json
import sys


def table():
    data = {}
    for name in ("summary.json", "summary_attn8.json"):
        if Path(name).exists():
            data.update(json.loads(Path(name).read_text()))
    yield [
        "model",
        "benchmark",
        "baseline_percent",
        "attn8_percent",
        "difference_pp",
        "attn8_generated",
        "total",
        "attn8_length_limited",
        "attn8_mean_output_tokens",
    ]
    for task in data["bf16"]:
        for base in ("fp8", "nvfp4"):
            new = base + "_attn8"
            row = data.get(new, {}).get(task, {})
            old_score = data[base][task].get("score")
            score = row.get("score")
            yield [
                base,
                task,
                old_score,
                score,
                (
                    round(score - old_score, 3)
                    if score is not None and old_score is not None
                    else None
                ),
                len(list(Path("results", new, task).glob("*.json"))),
                data[base][task]["total"],
                row.get("length"),
                row.get("mean_tokens"),
            ]


if __name__ == "__main__":
    csv.writer(sys.stdout).writerows(table())
