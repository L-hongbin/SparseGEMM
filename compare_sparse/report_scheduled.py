"""Make the shared-card decode report and check matched, complete trials."""

import csv
import json
import statistics
import sys
from pathlib import Path


def main():
    rows = {}
    path = Path(__file__).with_name("scheduled_model.jsonl")
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = row["case"], row["mode"]
        assert key not in rows
        assert len(row["runs"]) == 3
        assert all(0 < r["count"] < 64 * 256 for r in row["runs"])
        assert statistics.median(r["tps"] for r in row["runs"]) == row["median_tps"]
        rows[key] = row
    assert len(rows) == 6
    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "case",
            "balanced_tps",
            "scheduled_tps",
            "gain_pct",
            "balanced_min",
            "balanced_max",
            "scheduled_min",
            "scheduled_max",
            "sparse_unique_output_hashes",
            "dense_tps",
            "scheduled_vs_dense_pct",
            "dense_min",
            "dense_max",
        ]
    )
    for name in ("uniform4k", "tail4k"):
        old, new = [rows[name, mode] for mode in ("balanced", "lookahead")]
        dense = rows[name, "dense"]
        dense_rates = [r["tps"] for r in dense["runs"]]
        a, b = old["median_tps"], new["median_tps"]
        before, after = [[r["tps"] for r in row["runs"]] for row in (old, new)]
        hashes = {r["output_hash"] for row in (old, new) for r in row["runs"]}
        writer.writerow(
            [
                name,
                a,
                b,
                round(100 * (b / a - 1), 2),
                min(before),
                max(before),
                min(after),
                max(after),
                len(hashes),
                dense["median_tps"],
                round(100 * (b / dense["median_tps"] - 1), 2),
                min(dense_rates),
                max(dense_rates),
            ]
        )


if __name__ == "__main__":
    main()
