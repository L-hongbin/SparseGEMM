"""Compare pinned backend settings with identical, prefix-warmed Qwen FP8 requests on GPU 6."""

import json, os, random, socket, statistics, subprocess as sp, sys, time
from pathlib import Path
import requests
from eval38.sparse8 import service, ROOT

url = "http://127.0.0.1:31206"
folder = Path(__file__).resolve().parent


def batch(ns, seed):
    rng = random.Random(seed)
    prompts = [[rng.randrange(100, 28000) for _ in range(n)] for n in ns]
    client = requests.Session()

    def call(count):
        req = client.prepare_request(
            requests.Request(
                "POST",
                url + "/generate",
                json=dict(
                    input_ids=prompts,
                    sampling_params=dict(
                        temperature=0, max_new_tokens=count, ignore_eos=True
                    ),
                    stream=True,
                ),
            )
        )
        milestones = {i: {} for i in [1, 16, count]}
        cached = {}
        with client.send(req, stream=True, timeout=600) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(chunk_size=4096):
                if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                    continue
                item = json.loads(line[5:])
                ix = item["index"]
                meta = item["meta_info"]
                num = meta["completion_tokens"]
                if num in milestones:
                    milestones[num].setdefault(ix, time.perf_counter())
                    cached[ix] = meta.get("cached_tokens", 0)
        assert len(milestones[count]) == len(ns)
        if count > 16:
            assert len(milestones[16]) == len(ns)
            t = max(milestones[count].values()) - max(milestones[16].values())
            return dict(
                tps=round((count - 16) * len(ns) / t, 2),
                cache_pct=round(100 * sum(cached.values()) / sum(ns), 2),
            )

    call(1)
    return [call(144) for _ in range(3)]


def main(backend, mode):
    assert backend in ("tritonm", "fa4_sparse", "dense") and mode in (
        "base",
        "balanced",
        "lookahead",
    )
    if mode == "lookahead":
        assert backend == "fa4_sparse"
    tag = f"decode_{backend}_{mode}"
    args, env = service(0 if backend == "tritonm" else 1)
    if backend == "dense":
        assert mode == "base"
        args[1:3] = [str(ROOT / "eval38" / "fp8_attention.py")]
        args[args.index("--attention-backend") + 1] = "trtllm_mha"
        args[args.index("--page-size") + 1] = "64"
        env = {"SGLANG_JIT_DEEPGEMM_PRECOMPILE": "0"}
    env["CUDA_VISIBLE_DEVICES"] = "6"
    env["Q38_FA4_LOOKAHEAD"] = str(int(mode == "lookahead"))
    if mode in ("balanced", "lookahead"):
        env["Q38_BALANCED_DECODE"] = "1"
    else:
        env["Q38_BALANCED_DECODE"] = "0"
    args[args.index("--port") + 1] = "31206"
    args[args.index("--mem-fraction-static") + 1] = "0.72"
    args += [
        "--context-length",
        "40960",
        "--cuda-graph-bs",
        "1",
        "8",
        "16",
        "32",
        "64",
        "--cuda-graph-bs-prefill",
        "512",
        "2048",
        "8192",
        "16384",
        "--stream-interval",
        "1",
    ]
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 31206))
    assert (
        int(
            sp.check_output(
                [
                    "nvidia-smi",
                    "--id=6",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ]
            )
        )
        < 1024
    )
    log = Path("/tmp") / (tag + ".log")
    with log.open("w") as f:
        p = sp.Popen(
            args, env={**os.environ, **env}, cwd=ROOT, stdout=f, stderr=sp.STDOUT
        )
    try:
        for _ in range(360):
            if p.poll() is not None:
                raise RuntimeError(log)
            if "ready to roll" in log.read_text(errors="replace"):
                break
            time.sleep(3)
        else:
            raise TimeoutError(log)
        info = requests.get(url + "/server_info", timeout=20).json()
        assert info["kv_cache_dtype"] == "fp8_e4m3" and info["page_size"] == (
            64 if backend == "dense" else 128
        )
        if backend == "dense":
            text = log.read_text(errors="replace")
            assert info["attention_backend"] == "trtllm_mha"
            assert "Q38_FP8 prefill" in text and "Q38_FP8 decode" in text
        with (folder / (tag + ".jsonl")).open("w") as dest:
            tests = {
                "uniform4k": [4097] * 64,
                "mix4k": [129 + ((i * 37) % 64) * 128 for i in range(64)],
                "tail4k": [
                    32769 if i % 16 == 0 else 1 + (i * 37 % 64) * 72 for i in range(64)
                ],
                "mix8k": [1 + (i * 37 % 64) * 256 for i in range(64)],
            }
            for i, (label, ns) in enumerate(tests.items()):
                runs = batch(ns, 381 + i)
                res = dict(
                    backend=backend,
                    mode=mode,
                    case=label,
                    median_tps=statistics.median(t["tps"] for t in runs),
                    runs=runs,
                )
                print(time.ctime(), res, flush=True)
                print(json.dumps(res), file=dest, flush=True)
        if mode == "lookahead" and "scheduled True" not in log.read_text(
            errors="replace"
        ):
            raise RuntimeError("Missing FA4 lookahead marker")
        if mode == "balanced" and "Q38 balanced decode" not in log.read_text(
            errors="replace"
        ):
            raise RuntimeError("Missing optimized decode marker")
    finally:
        if p.poll() is None:
            p.terminate()
            p.wait(timeout=120)


if __name__ == "__main__":
    main(*sys.argv[1:])
