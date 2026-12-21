"""Check every response, score and service for one final weight experiment."""

import json, os, sys, statistics
from pathlib import Path
from weight24 import (
    BASE,
    KIND,
    TAG,
    MODEL,
    SUFFIX,
    BITS,
    GEMM,
    IMPL,
    COUNTS,
    worker,
    verify_projections,
)
from score_xhigh import grade_task


def read(p):
    return json.loads(Path(p).read_text())


def audit():
    rows = read(f"summary_weight24{SUFFIX}.json")
    dense = BASE + "_xhigh"
    results = {}
    for t, n in COUNTS.items():
        if "score" not in rows[t]:
            continue
        dp = Path("results", dense + ("_extra" if t in ("lcb", "omni") else ""), t)
        files = list(Path("results", TAG, t).glob("*.json"))
        assert {int(f.stem) for f in files} == set(range(n))
        corr = 0
        device_counts = {}
        length = unclosed = unstopped = empty = 0
        for p in files:
            a = read(p)
            b = read(dp / p.name)
            assert a["target"] == b["target"] and a["input_id"] == b["input_id"] == int(
                p.stem
            )
            assert (
                a["params"] == b["params"]
                and a["params"]["reasoning_effort"] == "xhigh"
            )
            assert (
                a["mlp_dtype"] == KIND
                and a["mlp_sparse_operand"] == "weight"
                and a["gemm"] == GEMM
            )
            if BITS != 16:
                assert a["weight_implementation"] == IMPL
                for k in ("attention", "kv", "prefill_qkv", "decode_qkv"):
                    assert a[k] == b[k], (k, a[k], b[k])
            if t == "lcb":
                corr += read(Path("grades", TAG, p.name))["passed"]
            device_counts[a["gpu"]] = device_counts.get(a["gpu"], 0) + 1
            unclosed += not a["think_closed"]
            length += a["finish"] == "length"
            unstopped += a["finish"] == "stop" and not a["think_closed"]
            empty += not a["answer"].strip()
        assert rows[t]["length"] == length
        if t == "lcb":
            assert corr == rows[t]["correct"] and rows[t]["score"] == round(
                100 * corr / n, 3
            )
        elif t == "omni":
            m = read(TAG + ".metrics.json")
            s = (
                (
                    1
                    - m["text_block"]["all"]["Edit_dist"]["ALL_page_avg"]
                    + m["table"]["all"]["TEDS"]["all"]
                    + m["display_formula"]["all"]["CDM"]["all"]
                )
                * 100
                / 3
            )
            assert rows[t]["score"] == round(s, 3)
        else:
            assert rows[t] == grade_task(TAG, t, files, mlp_baseline=BASE)
        for gpu in device_counts:
            cfg = read(worker(gpu) + ".config.json")
            assert (
                cfg["model_path"] == str(MODEL)
                and cfg["mlp_layers"] == 64
                and cfg["reasoning_effort"] == "xhigh"
            )
            assert (
                cfg["gemm"] == GEMM
                and cfg["probe_prompt_tokens"]["xhigh"]
                - cfg["probe_prompt_tokens"]["medium"]
                == 42
            )
            if BITS != 16:
                assert cfg["weight_implementation"] == IMPL
            verify_projections(
                Path(worker(gpu) + ".server.log").read_text(errors="replace")
            )
        results[t] = dict(
            n=n,
            missing_think_close=unclosed,
            length=length,
            stop_without_close=unstopped,
            empty=empty,
            gpus=device_counts,
        )
        print(t, results[t], flush=True)
    out = Path(f"audit_weight24{SUFFIX}.json")
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=2))
    tmp.replace(out)
    assert len(results) == 6 or "--partial" in sys.argv


if __name__ == "__main__":
    audit()
