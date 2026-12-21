"""GPU 5 TP1 fixed-work xhigh throughput. Only dense and final sparse variants."""

import argparse
import fcntl
import json
import os
import re
import socket
from pathlib import Path
from statistics import median
import time

import requests
import xhigh
import mlp_xhigh
from queue_sparse8 import start, stop, busy
from sparse8 import ROOT

OUT = ROOT / "eval38" / "perf_xhigh_final"
PORT = 31205
URL = f"http://127.0.0.1:{PORT}"
TASKS = [
    (w, v)
    for w in ("bf16", "fp8", "nvfp4")
    for v in (
        ("dense", "mlp") if w == "bf16" else ("dense", "mlp", "tritonm", "fa4_sparse")
    )
]
LENGTH = 2048


def prompts():
    from tokenizers import Tokenizer
    from transformers.utils.chat_template_utils import _compile_jinja_template

    model = ROOT.parent / "model/Qwen3.8-27B"
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    template = _compile_jinja_template((model / "chat_template.jinja").read_text())
    inputs = json.loads(Path("/tmp/q38/inputs/ifbench.json").read_text())
    ids = []
    for i, ([text], _) in enumerate(inputs[:64]):
        rendered = template.render(
            messages=[{"role": "user", "content": [{"type": "text", "text": text}]}],
            add_generation_prompt=True,
            enable_thinking=True,
            reasoning_effort="xhigh",
        )
        tokens = tok.encode(rendered, add_special_tokens=False).ids
        example = json.loads(
            (ROOT / f"eval38/results/bf16_xhigh/ifbench/{i}.json").read_text()
        )
        assert example["params"]["reasoning_effort"] == "xhigh"
        assert len(tokens) == example["usage"]["prompt_tokens"]
        ids.append(tokens)
    assert len(ids) == 64 and sum(map(len, ids)) == 9006
    return ids


def launch(w, v):
    base = w if w == "bf16" else w + "_attn8"
    if v in ("tritonm", "fa4_sparse"):
        base = w + "_" + v
    args, env = (mlp_xhigh if v == "mlp" else xhigh).service(0, base)
    env.update(CUDA_VISIBLE_DEVICES="5")
    if v == "mlp":
        env.update(
            MLP_SPARSE_IMPL="fused", MLP_SPARSE_SPLIT_K="2" if w != "bf16" else "1"
        )
    if v == "tritonm":
        env.update(TRITONM_WIDE_DECODE="1", Q38_BALANCED_DECODE="1")
    if v == "fa4_sparse":
        env.update(Q38_FA4_LOOKAHEAD="1", Q38_BALANCED_DECODE="1")
    for opt in ("--mamba-radix-cache-strategy", "--cuda-graph-backend-prefill"):
        if opt in args:
            i = args.index(opt)
            del args[i : i + 2]
    args[args.index("--port") + 1] = str(PORT)
    args[args.index("--mem-fraction-static") + 1] = "0.86"
    args += [
        "--disable-radix-cache",
        "--max-mamba-cache-size",
        "80",
        "--max-total-tokens",
        "327680",
        "--context-length",
        "40960",
        "--cuda-graph-bs",
        "1",
        "32",
        "64",
        "--disable-piecewise-cuda-graph",
    ]
    return args, env


def measure(ids, length):
    params = dict(
        input_ids=ids,
        sampling_params=dict(
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            max_new_tokens=length,
            ignore_eos=True,
        ),
        stream=False,
    )
    t0 = time.perf_counter()
    r = requests.post(URL + "/generate", json=params, timeout=1200)
    dt = time.perf_counter() - t0
    if not r.ok:
        raise RuntimeError(r.status_code, r.text[:500])
    meta = [x["meta_info"] for x in r.json()]
    assert len(meta) == len(ids)
    assert all(x["completion_tokens"] == length for x in meta)
    assert sorted(x["prompt_tokens"] for x in meta) == sorted(map(len, ids))
    return dict(seconds=dt, tokens=len(ids) * length, tps=len(ids) * length / dt)


def verify(w, v, text, info):
    assert info["max_running_requests"] == 64 and info["disable_radix_cache"]
    if w != "bf16":
        assert info["kv_cache_dtype"] == "fp8_e4m3"
        if v in ("mlp", "dense"):
            assert all(f"Q38_FP8 {p}" in text for p in ("prefill", "decode"))
    if v == "mlp":
        mode = "single" if w == "bf16" else "split"
        hits = re.findall(
            rf"Q38_MLP {w} layer (\d+) rows 64 sparse_down fused {mode}\b", text
        )
        assert set(map(int, hits)) == set(range(64)), (w, mode, len(hits))
    if v == "tritonm":
        assert re.search(r"Q38 balanced decode tritonm .*64, 24, 256.*wide True", text)
    if v == "fa4_sparse":
        assert re.search(
            r"Q38 balanced decode fa4_sparse .*64, 24, 256.*scheduled True", text
        )
    assert "#running-req: 64," in text


def run(w, v, ids):
    dest = OUT / f"{w}_{v}.json"
    if dest.exists():
        return
    while busy([5]):
        print(time.ctime(), "waiting for GPU 5", flush=True)
        time.sleep(30)
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", PORT))
    args, env = launch(w, v)
    log = OUT / f"{w}_{v}.{time.time_ns()}.log"
    proc = start(args, log, env, ROOT)
    print(time.ctime(), "starting", w, v, proc.pid, log.name, flush=True)
    try:
        for _ in range(600):
            if proc.poll() is not None:
                raise RuntimeError("startup failed", log)
            if "ready to roll" in log.read_text(errors="replace"):
                break
            time.sleep(2)
        else:
            raise TimeoutError(log)
        info = requests.get(URL + "/server_info", timeout=20).json()
        measure(ids, 128)
        verify(w, v, log.read_text(errors="replace"), info)
        rows = []
        for _ in range(3):
            rows.append(measure(ids, LENGTH))
            print(time.ctime(), w, v, rows[-1], flush=True)
        result = dict(
            weights=w,
            variant=v,
            reasoning_effort="xhigh",
            batch=64,
            prompt_tokens=sum(map(len, ids)),
            length=LENGTH,
            rounds=rows,
            env=env,
            cmd=args,
            log=log.name,
            tps=median(r["tps"] for r in rows),
        )
        dest.with_suffix(".tmp").write_text(json.dumps(result, indent=2))
        dest.with_suffix(".tmp").replace(dest)
    finally:
        stop(proc)


if __name__ == "__main__":
    import traceback

    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs=2)
    opts = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    jobs = TASKS if not opts.only else [tuple(opts.only)]
    assert set(jobs) <= set(TASKS)
    with (OUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ids = prompts()
        for _ in range(2):
            for job in jobs:
                try:
                    run(*job, ids)
                except Exception:
                    traceback.print_exc()
        assert all((OUT / f"{w}_{v}.json").is_file() for w, v in jobs)
        print(time.ctime(), "done", flush=True)
