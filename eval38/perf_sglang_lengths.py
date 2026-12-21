"""SGLang one-batch serving benchmark for long fixed output lengths."""
import fcntl, json, os, re, subprocess, sys, time
from pathlib import Path
from queue_sparse8 import start, stop
from sparse8 import ROOT
import perf_xhigh_final as bench

KIND = sys.argv[1]
GPU = int(os.environ.get("Q38_BENCH_GPU", "0"))
DOWN_ONLY = os.environ.get("Q38_DOWN_ONLY") == "1"
PORT = 31205 + GPU
URL = f"http://127.0.0.1:{PORT}"
LENGTHS = (4096, 8192, 16384)
VARIANTS = ("dense", "mlp", "weight") if KIND == "bf16" else ("dense", "mlp", "weight", "tritonm", "fa4_sparse")
OUT = ROOT / "eval38" / "perf_sglang_lengths"
FILE_PREFIX = KIND + ("_down_only" if DOWN_ONLY else "")


def launch(variant):
    if variant == "weight":
        from weight24 import switch
        args, env = bench.launch(KIND, "dense")
        args = switch(args, env)
    else:
        args, env = bench.launch(KIND, variant)
    env["CUDA_VISIBLE_DEVICES"] = str(GPU)
    args[args.index("--port") + 1] = str(PORT)
    return args, env


def configure(args, length):
    args = list(args)
    # The SGLang one-batch benchmark holds all 64 prompts and generations.
    total = 64 * (9006 + length + 512)
    if "--max-total-tokens" in args:
        args[args.index("--max-total-tokens") + 1] = str(total)
    else:
        args += ["--max-total-tokens", str(total)]
    return args


def verify(variant, text):
    if variant == "weight":
        from weight24 import verify_projections, BITS, IMPL
        verify_projections(text)
        if BITS != 16:
            hits = re.findall(rf"Q38_WEIGHT_LOW {BITS} (\d+) small 64 gate_up_proj down_proj CUTLASS {IMPL}\b", text)
            assert set(map(int, hits)) == set(range(64)), len(hits)
    elif variant == "mlp":
        mode = "single" if KIND == "bf16" else "split"
        hits = re.findall(rf"Q38_MLP {KIND} layer (\d+) rows \d+ sparse_down fused (?:{mode}|cluster)\b", text)
        assert set(map(int, hits)) == set(range(64)), len(hits)
    elif variant == "tritonm":
        assert re.search(r"Q38 balanced decode tritonm .*64, 24, 256.*wide True", text)
    elif variant == "fa4_sparse":
        assert re.search(r"Q38 balanced decode fa4_sparse .*64, 24, 256.*scheduled True", text)


def run_variant(variant):
    result = {}
    for length in LENGTHS:
        existing = OUT / f"{FILE_PREFIX}_{variant}_{length}.jsonl"
        if existing.exists() and existing.stat().st_size:
            try:
                result[str(length)] = json.loads(existing.read_text().splitlines()[-1])
                print(time.ctime(), "reuse", existing, flush=True)
                continue
            except (ValueError, json.JSONDecodeError):
                pass
        args, env = launch(variant)
        args = configure(args, length)
        log = OUT / f"{FILE_PREFIX}_{variant}_{length}.{time.time_ns()}.server.log"
        proc = start(args, log, env, ROOT)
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
            benchlog = OUT / f"{FILE_PREFIX}_{variant}_{length}.benchmark.log"
            cmd = [
                "/opt/sglang/bin/python", "-m", "sglang.benchmark.one_batch_server",
                "--model-path", str(ROOT.parent / "model/Qwen3.8-27B"), "--base-url", URL, "--backend", "sglang",
                "--dataset-name", "random-ids", "--batch-size", "64",
                "--input-len", "9006", "--output-len", str(length),
                "--skip-warmup", "--skip-token-capacity-check", "--show-report",
                "--result-filename", str(OUT / f"{FILE_PREFIX}_{variant}_{length}.jsonl"),
            ]
            with benchlog.open("w") as f:
                subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=7200)
            text = benchlog.read_text(errors="replace")
            verify(variant, log.read_text(errors="replace"))
            # Keep the complete structured output from SGLang's one-batch
            # benchmark, including TTFT and decode-stage throughput.
            vals = json.loads((OUT / f"{KIND}_{variant}_{length}.jsonl").read_text().splitlines()[-1])
            vals.update(kind=KIND, variant=variant, length=length, batch=64, input_tokens=9006*64)
            result[str(length)] = vals
            print(time.ctime(), vals, flush=True)
        finally:
            stop(proc)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    only = os.environ.get("Q38_ONLY_VARIANT")
    variants = (only,) if only else VARIANTS
    all_results = {v: run_variant(v) for v in variants}
    (OUT / f"{FILE_PREFIX}.json").write_text(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT / f".{KIND}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
