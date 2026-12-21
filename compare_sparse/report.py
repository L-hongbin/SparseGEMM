"""Summarize the two services and verify paired trials."""

from pathlib import Path
import csv, json, statistics, sys

root = Path(__file__).resolve().parent
names = tuple(sys.argv[1:]) or ("tritonm", "fa4_sparse")
assert len(names) == 2 and names[0] != names[1]
measure = ("ttft_ms", "tpot_ms", "elapsed_ms", "output_tps")
groups = {}
for name in names:
    rows = [json.loads(l) for l in (root / (name + ".jsonl")).read_text().splitlines()]
    assert len(rows) == 28
    for row in rows:
        if not row["warmup"]:
            key = (row["b"], row["n"], row["output"])
            groups.setdefault(key, {}).setdefault(name, []).append(row)
assert len(groups) == 4
writer = csv.writer(sys.stdout)
writer.writerow(
    ["batch", "input", "output"]
    + [f"{name}_{m}" for m in measure for name in names]
    + [f"{names[1].removesuffix('_sparse')}_vs_{names[0]}_tps_percent"]
)
for key, data in sorted(groups.items()):
    a, b = [data[name] for name in names]
    assert len(a) == len(b) == 5 and [x["seed"] for x in a] == [x["seed"] for x in b]
    values = [
        statistics.median(x[m] for x in group) for m in measure for group in (a, b)
    ]
    writer.writerow(
        [
            *key,
            *[round(x, 3) for x in values],
            round((values[-1] / values[-2] - 1) * 100, 2),
        ]
    )
