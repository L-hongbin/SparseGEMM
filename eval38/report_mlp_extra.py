"""Live progress and matched xhigh dense/sparse MLP scores for all six tasks."""

import csv
import json
import os
from pathlib import Path
import sys
import time

from mlp_extra import BASES, COUNTS, MODELS, tag
from mlp_xhigh import name
from throughput import read_log

ROOT = Path(__file__).resolve().parent


def progress():
    rows = json.loads((ROOT / "summary_mlp_extra.json").read_text())
    for m in MODELS:
        parts = []
        for task, n in COUNTS.items():
            item = rows[m][task]
            done = len(list((ROOT / "results" / m / task).glob("*.json")))
            score = f" ({item['score']:.3f})" if "score" in item else ""
            parts.append(f"{task} {done}/{n}{score}")
        graded = len(list((ROOT / "grades" / m).glob("*.json")))
        print(f"{m:24}  {parts[0]:25} {parts[1]:25} LCB graded {graded}")
    return rows


def write_csv(filename, data):
    path = Path(filename)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w", newline="") as f:
        csv.writer(f).writerows(data)
    tmp.replace(path)
    if Path("/mnt/data").is_dir():
        copy = Path("/mnt/data", "qwen38_xhigh_" + filename)
        tmp = copy.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(path.read_bytes())
        tmp.replace(copy)


def export(rows):
    dense = json.loads(Path("summary_xhigh.json").read_text())
    sparse = json.loads(Path("summary_mlp.json").read_text())
    data = [
        [
            "precision",
            "task",
            "metric",
            "dense_mlp_pct",
            "sparse_mlp_pct",
            "delta_pp",
            "dense_generated",
            "sparse_generated",
            "total",
            "dense_limit_hits",
            "sparse_limit_hits",
        ]
    ]
    for base in BASES:
        a = {**dense[base + "_xhigh"], **rows[tag(base, False)]}
        b = {**sparse[name(base)], **rows[tag(base, True)]}
        for task, ref in a.items():
            test = b[task]
            for key in (["score", "loose_score"] if task == "ifbench" else ["score"]):
                metric = {
                    "ifbench": "strict" if key == "score" else "loose",
                    "lcb": "pass@1",
                    "omni": "overall",
                }.get(task, "accuracy")
                delta = (
                    round(test[key] - ref[key], 3)
                    if key in test and key in ref
                    else None
                )
                data.append(
                    [
                        base.split("_")[0],
                        task,
                        metric,
                        ref.get(key),
                        test.get(key),
                        delta,
                        ref["generated"],
                        test["generated"],
                        ref["total"],
                        ref.get("length"),
                        test.get("length"),
                    ]
                )
    write_csv("comparison_mlp_six.csv", data)
    rates = [["model", "gpu_seconds", "completion_tokens", "tokens_per_gpu_second"]]
    for m in MODELS:
        if any(t["generated"] != t["total"] for t in rows[m].values()):
            continue
        if list(Path(".").glob(m + ".server.*.log")):
            continue
        entries = [s.split() for s in Path(m + ".run.log").read_text().splitlines()]
        lengths = {
            (p[1], int(p[2])): int(p[3])
            for p in entries
            if len(p) == 5 and p[1] in COUNTS and p[4] in ("length", "stop")
        }
        if len(lengths) == sum(COUNTS.values()):
            seconds = read_log(m)[0]
            tokens = sum(lengths.values())
            rates.append([m, seconds, tokens, round(tokens / seconds, 2)])
    write_csv("throughput_mlp_extra.csv", rates)


if __name__ == "__main__":
    os.chdir(ROOT)
    while True:
        rows = progress()
        if "--watch" in sys.argv or "--export" in sys.argv:
            export(rows)
        if "--watch" not in sys.argv or all(
            "score" in t for m in rows.values() for t in m.values()
        ):
            break
        time.sleep(90)
