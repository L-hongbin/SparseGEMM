"""Teacher-forced diagnostic on held-out text, separate from xhigh benchmarks."""

import json, math, time, fcntl, statistics
from pathlib import Path
import requests
from queue_sparse8 import start, stop, busy
from sparse8 import ROOT
from weight24 import switch, verify_projections, MODEL, KIND, SUFFIX, IMPL
import perf_xhigh_final as bench
from tokenizers import Tokenizer
import pyarrow.parquet as pq

OUT = (
    ROOT
    / "weight_sparse"
    / (f"validation{SUFFIX}" if IMPL == "baseline" else f"validation{SUFFIX}_{IMPL}")
)


def chunks():
    lines = pq.read_table("/tmp/q38/wikitext-validation.parquet", columns=["text"])[
        "text"
    ].to_pylist()
    tokenizer = Tokenizer.from_file(
        str(ROOT.parent / "model/Qwen3.8-27B/tokenizer.json")
    )
    ids = tokenizer.encode("\n\n".join(lines), add_special_tokens=False).ids
    assert len(ids) > 16384
    return [ids[i : i + 2048] for i in range(0, 16384, 2048)]


def evaluate(mode, inputs):
    dest = OUT / (mode + ".json")
    if dest.exists():
        return json.loads(dest.read_text())
    while busy([5]):
        time.sleep(10)
    args, env = bench.launch(KIND, "dense")
    if mode == "pruned_sparse":
        switch(args, env)
    elif mode == "pruned_dense":
        args[args.index("--model-path") + 1] = str(MODEL)
    log = OUT / f"{mode}.{time.time_ns()}.log"
    proc = start(args, log, env, ROOT)
    print(time.ctime(), mode, proc.pid, flush=True)
    try:
        for _ in range(600):
            if proc.poll() is not None:
                raise RuntimeError("startup failed", log)
            if "ready to roll" in log.read_text(errors="replace"):
                break
            time.sleep(2)
        else:
            raise TimeoutError(log)
        info = requests.get(bench.URL + "/server_info", timeout=20).json()
        assert (
            info["disable_radix_cache"]
            and info["model_path"] == args[args.index("--model-path") + 1]
        )
        lp = []
        for ids in inputs:
            resp = requests.post(
                bench.URL + "/generate",
                json=dict(
                    input_ids=ids,
                    return_logprob=True,
                    logprob_start_len=0,
                    sampling_params=dict(max_new_tokens=1, temperature=0),
                ),
                timeout=120,
            )
            if not resp.ok:
                raise RuntimeError(resp.status_code, resp.text[:350])
            data = resp.json()["meta_info"]["input_token_logprobs"]
            assert len(data) == len(ids) and [x[1] for x in data[1:]] == ids[1:], (
                len(data),
                data[:2],
                ids[:2],
            )
            lp.extend(x[0] for x in data[1:])
        text = log.read_text(errors="replace")
        if mode == "pruned_sparse":
            verify_projections(text)
        else:
            assert "Q38_WEIGHT" not in text
        assert len(lp) == 8 * 2047 and all(math.isfinite(x) for x in lp)
        d = dict(
            mode=mode,
            cmd=args,
            log=log.name,
            nll=-statistics.mean(lp),
            ppl=math.exp(-statistics.mean(lp)),
            lp=lp,
        )
        dest.write_text(json.dumps(d))
        return d
    finally:
        stop(proc)


def main():
    OUT.mkdir(exist_ok=True)
    inputs = chunks()
    values = {}
    for mode in ("pruned_dense", "pruned_sparse", "original_dense"):
        d = evaluate(mode, inputs)
        values[mode] = d
        print(time.ctime(), mode, d["ppl"], flush=True)
    summary = {m: {k: d[k] for k in ("nll", "ppl")} for m, d in values.items()}
    for m in ("original_dense", "pruned_sparse"):
        summary[m]["mean_abs_logprob_difference_vs_pruned_dense"] = statistics.mean(
            abs(a - b) for a, b in zip(values[m]["lp"], values["pruned_dense"]["lp"])
        )
    summary["num_scored_tokens"] = len(values["pruned_dense"]["lp"])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    with (bench.OUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
