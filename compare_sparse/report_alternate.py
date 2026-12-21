"""Summarize complete ABBA cycles in each 64-way SGLang generation."""

import csv
import json
import re
import argparse
from pathlib import Path
from statistics import median, mean

folder = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tritonm", action="store_true")
    parser.add_argument("path", type=Path, nargs="?")
    args = parser.parse_args()
    prefix = "tritonm" if args.tritonm else "scheduled"
    variant = "wide" if args.tritonm else "scheduled"
    path = args.path or folder / f"{prefix}_events.txt"
    log = path.read_text(errors="replace")
    assert all(f"Q38_CAPTURE 64 {i} " in log for i in (0, 1))
    values = [
        (int(n), int(v), float(t))
        for n, v, t in re.findall(r"Q38_GRAPH (\d+) ([01]) ([0-9.]+)", log)
    ]
    # SGLang can issue one extra pipelined step before observing EOS.
    # Eight events are deliberately left unread by the asynchronous recorder.
    stride, rem = divmod(len(values) + 8, 6)
    assert not rem and stride in (255, 256), len(values)
    for i, (n, v, t) in enumerate(values):
        assert i == n and v == int((i // 4) % 4 in (1, 2)) and t > 0
    hashes = {}
    files = [f"{prefix}_alternate.jsonl"]
    if not args.tritonm:
        files.append("scheduled_model.jsonl")
    for path in files:
        for line in (folder / path).read_text().splitlines():
            row = json.loads(line)
            if row["mode"] == "dense":
                continue
            hashes.setdefault(row["case"], set()).update(
                x["output_hash"] for x in row["runs"]
            )
    with (folder / f"{prefix}_steps.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["step", "mode", "milliseconds"])
        w.writerows(values)
    with (folder / f"{prefix}_graphs.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case",
                "replay",
                "cycles",
                "balanced_mean_ms",
                f"{variant}_mean_ms",
                "mean_change_pct",
                "balanced_median_ms",
                f"{variant}_median_ms",
                "median_change_pct",
                "unique_output_hashes",
            ]
        )
        for ci, name in enumerate(["uniform4k", "tail4k"]):
            totals = []
            for trial in range(3):
                offset = (ci * 3 + trial) * stride
                first = (offset + 32 + 15) // 16 * 16
                cycles = []
                for start in range(first, offset + 224 - 15, 16):
                    group = values[start : start + 16]
                    cycles.append(
                        tuple(mean(t for _, v, t in group if v == i) for i in [0, 1])
                    )
                totals += cycles
                write(w, name, trial + 1, cycles, hashes)
            write(w, name, "combined", totals, hashes)


def write(w, name, idx, cycles, hashes):
    row = [name, idx, len(cycles)]
    for agg in [mean, median]:
        a, b = map(agg, zip(*cycles))
        row.extend([round(a, 4), round(b, 4), round(100 * (b / a - 1), 2)])
    row.append(len(hashes[name]))
    w.writerow(row)
    print(row)


if __name__ == "__main__":
    main()
