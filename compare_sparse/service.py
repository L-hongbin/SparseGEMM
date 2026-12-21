"""Local SGLang open-loop batch probes on one GPU, no overlap between trials."""

import json, random, statistics, sys, time
from pathlib import Path
import requests

url = "http://127.0.0.1:31206"
client = requests.Session()
tokens = 64


def trial(b, n, seed):
    rng = random.Random(seed)
    prompts = [[rng.randrange(100, 28000) for _ in range(n)] for _ in range(b)]
    # Prepare the payload outside the timer. Different first pages prevent reuse.
    req = client.prepare_request(
        requests.Request(
            "POST",
            url + "/generate",
            json=dict(
                input_ids=prompts if b > 1 else prompts[0],
                sampling_params=dict(
                    temperature=0, max_new_tokens=tokens, ignore_eos=True
                ),
                stream=True,
            ),
        )
    )
    first = {}
    last = {}
    cached = {}
    start = time.perf_counter()
    with client.send(req, stream=True, timeout=180) as stream:
        stream.raise_for_status()
        for line in stream.iter_lines():
            now = time.perf_counter()
            if not line.startswith(b"data:"):
                continue
            text = line[5:].strip()
            if text == b"[DONE]":
                break
            packet = json.loads(text)
            if "meta_info" not in packet:
                raise RuntimeError(str(packet)[:300])
            idx = packet.get("index", 0)
            meta = packet["meta_info"]
            count = meta["completion_tokens"]
            if count:
                if idx not in first:
                    assert count == 1, (idx, count)
                    first[idx] = now
                if count == tokens:
                    assert meta["prompt_tokens"] == n
                    last.setdefault(idx, now)
                    cached[idx] = meta.get("cached_tokens", 0)
    assert len(first) == len(last) == b and not any(cached.values()), (
        len(first),
        len(last),
        cached,
    )
    duration = max(last.values()) - start
    return dict(
        b=b,
        n=n,
        seed=seed,
        output=tokens,
        ttft_ms=statistics.median((x - start) * 1000 for x in first.values()),
        tpot_ms=statistics.median(
            (last[i] - first[i]) * 1000 / (tokens - 1) for i in first
        ),
        elapsed_ms=duration * 1000,
        output_tps=b * tokens / duration,
    )


if __name__ == "__main__":
    name = sys.argv[1]
    info = client.get(url + "/server_info", timeout=10).json()
    print(
        {
            k: info.get(k)
            for k in [
                "model_path",
                "kv_cache_dtype",
                "page_size",
                "attention_backend",
                "cuda_graph_backend_prefill",
            ]
        },
        flush=True,
    )
    assert info["attention_backend"] == dict(tritonm="triton", fa4_sparse="fa4")[name]
    assert info["kv_cache_dtype"] == "fp8_e4m3" and info["page_size"] == 128
    path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / (name + ".jsonl")
    with path.open("w") as out:
        for r in range(7):
            for i, (b, n) in enumerate([(1, 1024), (1, 4096), (8, 1024), (8, 4096)]):
                row = trial(b, n, 800 + r * 4 + i)
                row["warmup"] = r < 2
                print(json.dumps(row), file=out, flush=True)
                print(
                    r,
                    b,
                    n,
                    *(round(row[k], 2) for k in ["ttft_ms", "tpot_ms", "output_tps"]),
                    flush=True
                )
