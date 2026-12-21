"""Summarize the five matched GPU 6 runs in model_decode.py."""

import csv
import json
import statistics
import sys
from pathlib import Path


def load(tag):
    path = Path(__file__).with_name(f"decode_{tag}.jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 4
    values = {}
    for row in rows:
        assert f"{row['backend']}_{row['mode']}" == tag
        rates = [r["tps"] for r in row["runs"]]
        assert len(rates) == 3 and statistics.median(rates) == row["median_tps"]
        assert min(r["cache_pct"] for r in row["runs"]) >= 98
        values[row["case"]] = row["median_tps"]
    assert len(values) == 4
    return values


def main():
    dense = load("dense_base")
    rows = {case: {"case": case, "dense_tps": rate} for case, rate in dense.items()}
    for kernel in ("fa4_sparse", "tritonm"):
        base = load(kernel + "_base")
        tuned = load(kernel + "_balanced")
        for case, row in rows.items():
            rate = tuned[case]
            row[kernel + "_before_tps"] = base[case]
            row[kernel + "_after_tps"] = rate
            row[kernel + "_gain_pct"] = round(100 * (rate / base[case] - 1), 2)
            row[kernel + "_vs_dense_pct"] = round(100 * (rate / dense[case] - 1), 2)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(next(iter(rows.values()))))
    writer.writeheader()
    writer.writerows(rows.values())


if __name__ == "__main__":
    main()
