"""Pair each sparse run with dense FP8 attention for the same weights."""

import csv
import json
from pathlib import Path
import sys

from sparse8 import VARIANTS, COUNTS


def table():
    def load(path):
        return json.loads(path.read_text()) if path.is_file() else {}

    dense = load(Path("summary_attn8.json"))
    sparse = load(Path("summary_sparse8.json"))
    yield [
        "weights",
        "kernel",
        "task",
        "dense_fp8_percent",
        "sparse_fp8_percent",
        "delta_pp",
        "generated",
        "total",
        "length_limited",
        "mean_output_tokens",
    ]
    for name in VARIANTS:
        weights, kernel = name.split("_", 1)
        for task, total in COUNTS.items():
            row = sparse.get(name, {}).get(task, {})
            a = dense.get(weights + "_attn8", {}).get(task, {}).get("score")
            b = row.get("score")
            delta = round(b - a, 3) if a is not None and b is not None else None
            yield [
                weights,
                kernel,
                task,
                a,
                b,
                delta,
                len(list(Path("results", name, task).glob("*.json"))),
                total,
                row.get("length"),
                row.get("mean_tokens"),
            ]


if __name__ == "__main__":
    csv.writer(sys.stdout).writerows(table())
