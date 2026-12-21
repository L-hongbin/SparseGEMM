"""Limited-memory Qwen integration check on kernel test GPU 5. No prefix reuse."""

import hashlib
import json
import os
import random
import socket
import statistics
import sys
import subprocess
import time
from pathlib import Path
import requests

from eval38.sparse8 import service, ROOT

URL = "http://127.0.0.1:31205"


def batch(prompts):
    payload = dict(
        input_ids=prompts,
        sampling_params=dict(temperature=0, max_new_tokens=256, ignore_eos=True),
        stream=True,
    )
    progress = [0] * len(prompts)
    output = [None] * len(prompts)
    begin = end = None
    with requests.post(
        URL + "/generate", json=payload, stream=True, timeout=600
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines(chunk_size=4096):
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            r = json.loads(line[5:])
            n = r["meta_info"]["completion_tokens"]
            progress[r["index"]] = n
            if n == 256:
                output[r["index"]] = r["text"]
            if begin is None and min(progress) >= 32:
                begin = (time.perf_counter(), sum(progress))
            if end is None and max(progress) >= 224:
                end = (time.perf_counter(), sum(progress))
    assert min(progress) == 256 and all(t is not None for t in output)
    assert begin and end and end[0] > begin[0]
    return dict(
        tps=round((end[1] - begin[1]) / (end[0] - begin[0]), 2),
        count=end[1] - begin[1],
        output_hash=hashlib.sha256(json.dumps(output).encode()).hexdigest(),
    )


def test(mode):
    is_tritonm = mode == "tritonm_alternate"
    args, env = service(0 if is_tritonm else 1)
    assert mode in ("lookahead", "balanced", "dense", "alternate", "tritonm_alternate")
    new = mode in ("lookahead", "alternate")
    if mode == "alternate" or is_tritonm:
        env["Q38_AB_BACKEND"] = "tritonm" if is_tritonm else "fa4_sparse"
        env["TRITONM_WIDE_DECODE"] = str(int(is_tritonm))
        args[2] = "compare_sparse.alternate_graphs"
    if mode == "dense":
        args[1:3] = [str(ROOT / "eval38" / "fp8_attention.py")]
        args[args.index("--attention-backend") + 1] = "trtllm_mha"
        args[args.index("--page-size") + 1] = "64"
        env = {"SGLANG_JIT_DEEPGEMM_PRECOMPILE": "0"}
    env.update(
        CUDA_VISIBLE_DEVICES="5",
        Q38_FA4_LOOKAHEAD=str(int(new)),
        Q38_BALANCED_DECODE="1",
    )
    args[args.index("--port") + 1] = "31205"
    args[args.index("--max-running-requests") + 1] = "68"
    i = args.index("--mamba-radix-cache-strategy")
    del args[i : i + 2]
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
        "--cuda-graph-bs-prefill",
        "512",
        "4096",
        "8192",
        "--chunked-prefill-size",
        "8192",
        "--stream-interval",
        "1",
    ]
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 31205))
    free = int(
        subprocess.check_output(
            [
                "nvidia-smi",
                "--id=5",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ]
        )
    )
    # Weights, Mamba slots and capped KV together need about 51 GiB.
    # Leave at least 14 GiB for capture buffers and activation peaks.
    assert free >= 72 * 1024, free
    args[args.index("--mem-fraction-static") + 1] = str(round(58 * 1024 / free, 4))
    log = Path(f"/tmp/q38_smoke5_{mode}.log")
    with log.open("w") as f:
        p = subprocess.Popen(
            args,
            cwd=ROOT,
            env={**os.environ, **env},
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    try:
        for _ in range(240):
            if p.poll() is not None:
                raise RuntimeError(log)
            if "ready to roll" in log.read_text(errors="replace"):
                break
            time.sleep(2)
        else:
            raise TimeoutError(log)
        info = requests.get(URL + "/server_info", timeout=20).json()
        assert info["kv_cache_dtype"] == "fp8_e4m3"
        text = log.read_text(errors="replace")
        if mode == "dense":
            assert info["attention_backend"] == "trtllm_mha" and info["page_size"] == 64
            assert "Q38_FP8 prefill" in text and "Q38_FP8 decode" in text
        elif is_tritonm:
            assert info["page_size"] == 128 and "tritonm sparse decode" in text
            assert all(f"Q38_CAPTURE 64 {i} " in text for i in (0, 1))
        else:
            assert info["page_size"] == 128 and "scheduled " + str(new) in text
        lengths = {
            "uniform4k": [4097] * 64,
            "tail4k": [
                32769 if i % 16 == 0 else 1 + (i * 37 % 64) * 72 for i in range(64)
            ],
        }
        for i, (label, ns) in enumerate(lengths.items()):
            rng = random.Random(381 + 2 * i)
            prompts = [[rng.randrange(100, 28000) for _ in range(n)] for n in ns]
            runs = [batch(prompts) for _ in range(3)]
            row = dict(
                mode=mode,
                case=label,
                median_tps=statistics.median(x["tps"] for x in runs),
                runs=runs,
            )
            print(json.dumps(row), flush=True)
        assert "#running-req: 64" in log.read_text(errors="replace")
    finally:
        if p.poll() is None:
            p.terminate()
            p.wait(timeout=120)


if __name__ == "__main__":
    modes = sys.argv[1:] or ["lookahead", "balanced", "dense"]
    for idx, mode in enumerate(modes):
        if idx:
            time.sleep(8)
        test(mode)
