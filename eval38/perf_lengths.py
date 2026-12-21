"""Fixed-length throughput at 4096, 8192 and 16384 output tokens on GPU 5."""
import fcntl, json, os, re, socket, statistics, sys, time
from pathlib import Path
import requests
from queue_sparse8 import start, stop
from sparse8 import ROOT
import perf_xhigh_final as bench

KIND = sys.argv[1]
GPU = int(os.environ.get("Q38_BENCH_GPU", "0"))
LENGTHS = (4096, 8192, 16384)
VARIANTS = ("dense", "mlp", "weight") if KIND == "bf16" else ("dense", "mlp", "weight", "tritonm", "fa4_sparse")
OUT = ROOT / "eval38" / "perf_xhigh_lengths"
PORT = 31205 + GPU
URL = f"http://127.0.0.1:{PORT}"


def launch(kind, variant):
    if variant == "weight":
        from weight24 import switch
        args, env = bench.launch(kind, "dense")
        args, env = switch(args, env)
    else:
        args, env = bench.launch(kind, variant)
    env["CUDA_VISIBLE_DEVICES"] = str(GPU)
    args[args.index("--port") + 1] = str(PORT)
    return args, env


def configure(args, length):
    args = list(args)
    # 64 requests retain their prompt and generated tokens simultaneously.
    total = 64 * (max(PROMPT_LENGTHS) + length + 512)
    if "--max-total-tokens" in args:
        i = args.index("--max-total-tokens")
        args[i + 1] = str(total)
    else:
        args += ["--max-total-tokens", str(total)]
    return args


def measure(ids, length):
    params = dict(
        input_ids=ids,
        sampling_params=dict(temperature=1.0, top_p=0.95, top_k=20,
                             max_new_tokens=length, ignore_eos=True),
        stream=False,
    )
    t0 = time.perf_counter()
    r = requests.post(URL + "/generate", json=params, timeout=3600)
    dt = time.perf_counter() - t0
    r.raise_for_status()
    meta = [x["meta_info"] for x in r.json()]
    assert len(meta) == len(ids)
    assert all(x["completion_tokens"] == length for x in meta)
    assert sorted(x["prompt_tokens"] for x in meta) == sorted(map(len, ids))
    return {"seconds": dt, "tokens": len(ids) * length, "tps": len(ids) * length / dt}


def verify(kind, variant, text, info):
    assert info["max_running_requests"] == 64 and info["disable_radix_cache"]
    if kind != "bf16":
        assert info["kv_cache_dtype"] == "fp8_e4m3"
    if variant == "weight":
        from weight24 import verify_projections, BITS, IMPL
        verify_projections(text)
        if BITS != 16:
            hits = re.findall(rf"Q38_WEIGHT_LOW {BITS} (\d+) small 64 gate_up_proj down_proj CUTLASS {IMPL}\\b", text)
            assert set(map(int, hits)) == set(range(64)), len(hits)
    elif variant == "mlp":
        mode = "single" if kind == "bf16" else "split"
        hits = re.findall(rf"Q38_MLP {kind} layer (\d+) rows 64 sparse_down fused {mode}\\b", text)
        assert set(map(int, hits)) == set(range(64)), len(hits)
    elif variant == "tritonm":
        assert re.search(r"Q38 balanced decode tritonm .*64, 24, 256.*wide True", text)
    elif variant == "fa4_sparse":
        assert re.search(r"Q38 balanced decode fa4_sparse .*64, 24, 256.*scheduled True", text)


def run_variant(ids, variant):
    args, env = launch(KIND, variant)
    results = {}
    for length in LENGTHS:
        args_len = configure(args, length)
        # Each length gets a fresh service, avoiding cache and allocator carryover.
        log = OUT / f"{KIND}_{variant}_{length}.{time.time_ns()}.log"
        proc = start(args_len, log, env, ROOT)
        print(time.ctime(), "starting", KIND, variant, length, proc.pid, flush=True)
        try:
            for _ in range(900):
                if proc.poll() is not None:
                    raise RuntimeError("startup failed", log)
                if "ready to roll" in log.read_text(errors="replace"):
                    break
                time.sleep(2)
            else:
                raise TimeoutError(log)
            info = requests.get(URL + "/server_info", timeout=30).json()
            verify(KIND, variant, log.read_text(errors="replace"), info)
            measure(ids, 128)
            rows = [measure(ids, length) for _ in range(3)]
            for row in rows:
                print(time.ctime(), KIND, variant, length, row, flush=True)
            results[str(length)] = {"rounds": rows, "tps": statistics.median(x["tps"] for x in rows),
                                   "batch": len(ids), "prompt_tokens": sum(map(len, ids)), "length": length}
        finally:
            stop(proc)
    return results


def main():
    global PROMPT_LENGTHS
    ids = bench.prompts()
    PROMPT_LENGTHS = [len(x) for x in ids]
    OUT.mkdir(exist_ok=True)
    dest = OUT / f"{KIND}.json"
    all_results = {}
    for variant in VARIANTS:
        all_results[variant] = run_variant(ids, variant)
    dest.write_text(json.dumps(all_results, indent=2))
    print(time.ctime(), "finished", dest, flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
