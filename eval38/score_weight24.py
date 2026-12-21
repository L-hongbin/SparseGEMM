"""Verify the shared xhigh output and combine four-task and extra graders."""

from pathlib import Path
import os, json, time, sys, subprocess, fcntl
from weight24 import TAG, MODEL, COUNTS, worker, GEMM, BASE, SUFFIX, BITS, DOWN_ONLY
from score_xhigh import grade_task


def read(f):
    return json.loads(Path(f).read_text())


def update():
    path = Path(f"summary_weight24{SUFFIX}.json")
    old = read(path) if path.exists() else {}
    extra = read(f"summary_weight24{SUFFIX}_extra.json")[TAG]
    rows = {}
    for task, n in COUNTS.items():
        files = list(Path("results", TAG, task).glob("*.json"))
        if task in old and "score" in old[task]:
            rows[task] = old[task]
            continue
        if len(files) < n or (task in extra and "score" not in extra[task]):
            rows[task] = dict(generated=len(files), total=n)
            continue
        gold = read(Path("/tmp/q38/inputs", task + ".json"))
        gpus = set()
        for f in files:
            d = read(f)
            i = int(f.stem)
            assert d["input_id"] == i and d["target"] == gold[i][1]
            assert d["gemm"] == GEMM and d["mlp_sparse_operand"] == "weight"
            assert d["params"]["reasoning_effort"] == "xhigh"
            assert d["params"]["max_tokens"] == (131072 if task == "lcb" else 65536)
            if SUFFIX and BITS != 16:
                assert d["weight_implementation"] == "split2_acc"
            gpus.add(d["gpu"])
        for gpu in gpus:
            cfg = read(worker(gpu) + ".config.json")
            assert cfg["mlp_layers"] == 64 and cfg["projections"] == [
                "gate_up_proj",
                "down_proj",
            ]
            assert cfg["gemm"] == GEMM and cfg["model_path"] == str(MODEL)
        rows[task] = (
            extra[task]
            if task in extra
            else grade_task(TAG, task, files, mlp_baseline=BASE)
        )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=2))
    tmp.replace(path)
    print(
        time.ctime(),
        sum(x["generated"] for x in rows.values()),
        "of 4073",
        sum("score" in x for x in rows.values()),
        "of 6",
        flush=True,
    )
    return all("score" in x for x in rows.values())


if __name__ == "__main__":
    with open(f".weight24{SUFFIX}_scores.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            ready = update()
            if Path("../weight_sparse/checks.json").exists():
                subprocess.run(
                    ["/opt/sglang/bin/python", "report_attn_extra.py", "--write"],
                    check=True,
                )
            if ready or "--once" in sys.argv:
                break
            time.sleep(90)
