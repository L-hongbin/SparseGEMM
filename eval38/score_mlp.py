"""Check all xhigh inputs and compare completed MLP-only tasks to matched baselines."""

import csv, json, fcntl
from pathlib import Path

from mlp_xhigh import BASES, COUNTS, name
from score_xhigh import grade_task
from throughput import read_log


def update():
    target = Path("summary_mlp.json")
    report = Path("comparison_mlp.csv")
    baseline = json.loads(Path("summary_xhigh.json").read_text())
    scores = json.loads(target.read_text()) if target.exists() else {}
    with report.with_suffix(".tmp").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            "model,task,metric,dense_mlp_pct,sparse_mlp_pct,delta_pp,generated,total,limit_hits,mean_completion_tokens".split(
                ","
            )
        )
        for base in BASES:
            tag = name(base)
            tasks = scores.setdefault(tag, {})
            for task, n in COUNTS.items():
                files = list(Path("results", tag, task).glob("*.json"))
                if len(files) == n:
                    if "score" not in tasks.get(task, {}):
                        cfg = json.loads(Path(tag + ".config.json").read_text())
                        assert (
                            cfg["mlp_layers"] == 64
                            and cfg["mlp_dtype"] == base.split("_")[0]
                        )
                        assert cfg["attention_backend"] == (
                            "triton" if base == "bf16" else "trtllm_mha"
                        )
                        tasks[task] = grade_task(tag, task, files, mlp_baseline=base)
                else:
                    tasks[task] = dict(generated=len(files), total=n)
                row = tasks[task]
                for k in (["score", "loose_score"] if task == "ifbench" else ["score"]):
                    metric = (
                        ("loose" if k == "loose_score" else "strict")
                        if task == "ifbench"
                        else "accuracy"
                    )
                    ref = baseline[base + "_xhigh"][task][k]
                    value = row.get(k)
                    w.writerow(
                        [
                            tag,
                            task,
                            metric,
                            ref,
                            value,
                            None if value is None else round(value - ref, 3),
                            len(files),
                            n,
                            row.get("length"),
                            row.get("mean_tokens"),
                        ]
                    )
    draft = target.with_suffix(".tmp")
    draft.write_text(json.dumps(scores, indent=2))
    draft.replace(target)
    report.with_suffix(".tmp").replace(report)
    rate = Path("throughput_mlp.csv")
    with rate.with_suffix(".tmp").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            "model,gpu_seconds,completion_tokens,tokens_per_gpu_second,dense_baseline_tps,change_pct".split(
                ","
            )
        )
        for base in BASES:
            tag = name(base)
            if not all("score" in scores[tag][t] for t in COUNTS):
                continue

            def throughput(key):
                import re

                output = sum(
                    int(y)
                    for y in re.findall(
                        r"^\d+:\d+:\d+ \w+ \d+ (\d+) (?:stop|length)",
                        Path(key + ".run.log").read_text(),
                        re.M,
                    )
                )
                seconds = read_log(key)[0]
                return seconds, output, output / seconds

            if list(Path(".").glob(tag + ".server.*.log")):
                continue  # Interrupted service. Never report rate from only its last session.
            seconds, output, r = throughput(tag)
            ref = throughput(base + "_xhigh")[-1]
            w.writerow(
                [
                    tag,
                    seconds,
                    output,
                    round(r, 2),
                    round(ref, 2),
                    round(100 * (r / ref - 1), 2),
                ]
            )
    rate.with_suffix(".tmp").replace(rate)
    # Mirror the two reports only when the local download directory exists.
    downloads = Path("/mnt/data")
    if downloads.is_dir():
        for src in (report, rate):
            mirror = downloads / ("qwen38_xhigh_" + src.name)
            try:
                tmp = mirror.with_suffix(".tmp")
                tmp.write_bytes(src.read_bytes())
                tmp.replace(mirror)
            except OSError as exc:
                print("Could not mirror benchmark report", exc, flush=True)


if __name__ == "__main__":
    with open(".mlp_score.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        update()
