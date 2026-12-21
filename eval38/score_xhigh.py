"""Grade complete xhigh tasks, keeping strict and loose IFBench scores separate."""

from pathlib import Path
import csv, fcntl, json, os, sys, time
from score import grade, inputs, ev
from xhigh import MODELS, COUNTS, SPARSE

os.chdir(Path(__file__).resolve().parent)
OUT = Path("summary_xhigh.json")
CSV = Path("comparison_xhigh.csv")
GOLD = {t: json.loads(Path("/tmp/q38/inputs", t + ".json").read_text()) for t in COUNTS}
for t, n in COUNTS.items():
    assert len(GOLD[t]) == n
previous = {}
for path in ("summary.json", "summary_attn8.json", "summary_sparse8.json"):
    previous.update(json.loads(Path(path).read_text()))
audit = {r["model"]: r for r in csv.DictReader(open("audit_text.csv"))}


def grade_task(model, task, files, *, mlp_baseline=None):
    base = mlp_baseline or model.removesuffix("_xhigh")
    n = COUNTS[task]
    assert set(p.stem for p in files) == set(map(str, range(n)))
    total = loose = limit = empty = unclosed = correct = unmatched = 0
    for p in files:
        i = int(p.stem)
        d = json.loads(p.read_text())
        if mlp_baseline:
            assert d["mlp"] == "sparse" and d["mlp_dtype"] == base.split("_")[0]
            assert "sparsity" not in d
        params = d["params"]
        assert d["input_id"] == i and d["target"] == GOLD[task][i][1]
        assert params["reasoning_effort"] == "xhigh" and params["max_tokens"] == 65536
        assert (
            params["temperature"] == 1.0
            and params["top_p"] == 0.95
            and params["top_k"] == 20
        )
        assert params["chat_template_kwargs"]["enable_thinking"] is True
        if base != "bf16":
            assert d["prefill_qkv"] == d["decode_qkv"] == d["kv"] == "fp8_e4m3"
            assert d["attention"] == (
                base.split("_", 1)[1] if base in SPARSE else "trtllm_mha"
            )
        limit += d["finish"] == "length"
        total += d["usage"]["completion_tokens"]
        empty += not d["answer"].strip()
        unclosed += not d["think_closed"]
        correct += grade(task, i, d)
        if task == "ifbench":
            q = inputs[i]
            loose += ev.test_instruction_following_loose(
                q, {q.prompt: d["answer"]}
            ).follow_all_instructions
        if task == "gpqa":
            unmatched += not any(grade(task, i, dict(d, target=x)) for x in "ABCD")
    row = dict(
        generated=n,
        graded=n,
        total=n,
        correct=correct,
        score=round(100 * correct / n, 3),
        length=limit,
        empty=empty,
        missing_think_close=unclosed,
        mean_tokens=round(total / n),
    )
    if task == "ifbench":
        row.update(loose_correct=loose, loose_score=round(100 * loose / n, 3))
    if task == "gpqa":
        row.update(no_match=unmatched)
    print(time.ctime(), model, task, row, flush=True)
    return row


def export(rows):
    draft = CSV.with_suffix(".tmp")
    with draft.open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "model",
                "task",
                "metric",
                "medium_pct",
                "xhigh_pct",
                "delta_pp",
                "generated",
                "total",
                "limit_hits",
                "missing_think_close",
                "mean_tokens",
            ]
        )
        for m, tasks in rows.items():
            base = m.removesuffix("_xhigh")
            for t, r in tasks.items():
                old = previous[base][t]["score"]
                if t == "gpqa":
                    old = float(audit[base]["gpqa_corrected_pct"])
                pairs = [
                    ("strict" if t == "ifbench" else "accuracy", old, r.get("score"))
                ]
                if t == "ifbench":
                    pairs.append(
                        (
                            "loose",
                            float(audit[base]["ifbench_loose_pct"]),
                            r.get("loose_score"),
                        )
                    )
                for metric, src, dst in pairs:
                    w.writerow(
                        [
                            base,
                            t,
                            metric,
                            src,
                            dst,
                            None if dst is None else round(dst - src, 3),
                            r["generated"],
                            r["total"],
                            r.get("length"),
                            r.get("missing_think_close"),
                            r.get("mean_tokens"),
                        ]
                    )
    draft.replace(CSV)


def update():
    with open(".xhigh_score.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = json.loads(OUT.read_text()) if OUT.exists() else {}
        done = True
        for m in MODELS:
            jobs = rows.setdefault(m, {})
            for t, n in COUNTS.items():
                if "score" in jobs.get(t, {}):
                    continue
                files = list(Path("results", m, t).glob("*.json"))
                if len(files) == n:
                    jobs[t] = grade_task(m, t, files)
                else:
                    jobs[t] = dict(total=n, generated=len(files))
                    done = False
        OUT.with_suffix(".tmp").write_text(json.dumps(rows, indent=2))
        OUT.with_suffix(".tmp").replace(OUT)
        export(rows)
        return done


if __name__ == "__main__":
    while not update():
        if "--once" in sys.argv:
            sys.exit(1)
        time.sleep(45)
    if "--once" in sys.argv:
        import subprocess

        output = Path("throughput_xhigh.csv")
        with output.with_suffix(".tmp").open("w") as f:
            subprocess.run(
                [sys.executable, "throughput.py", "xhigh"], stdout=f, check=True
            )
        output.with_suffix(".tmp").replace(output)
