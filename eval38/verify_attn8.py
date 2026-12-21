"""Validate the two kernel entrypoints as well as the live service configuration."""

import json
import os
from pathlib import Path
import re
import requests


def prefix(gpu):
    return {0: "fp8_attn8", 1: "fp8_attn8.1", 2: "nvfp4_attn8.2", 3: "nvfp4_attn8"}[gpu]


def verify(
    gpu, sparse=False, high_base=None, mlp_only=False, extra=False, weight24=False
):
    bf16 = high_base == "bf16"
    if high_base:
        from xhigh import PORT, service
        from sparse8 import BACKENDS

        base = high_base + "_xhigh"
        if mlp_only:
            from mlp_xhigh import service, name

            base = name(high_base)
        if weight24:
            from weight24 import (
                service,
                worker,
                verify_projections,
                KIND,
                MASK,
                GEMM,
                IMPL,
            )

            base = worker(gpu)
        if extra and sparse:
            from attn_extra import tag

            base = tag(high_base)
        elif extra:
            from mlp_extra import tag

            base = tag(high_base, mlp_only)
        kernel = high_base.split("_", 1)[1] if sparse else None
        backend = BACKENDS[kernel] if sparse else ("triton" if bf16 else "trtllm_mha")
    elif sparse:
        from sparse8 import VARIANTS, BACKENDS, PORT, service

        base = VARIANTS[gpu]
        kernel = base.split("_", 1)[1]
        backend = BACKENDS[kernel]
    else:
        base, backend, PORT = prefix(gpu), "trtllm_mha", 31210
    url = f"http://127.0.0.1:{PORT+gpu}"
    resp = requests.get(url + "/server_info", timeout=15)
    resp.raise_for_status()
    info = resp.json()
    model = "Qwen3.8-27B-" + ("FP8" if gpu in (0, 1) else "NVFP4")
    if high_base:
        args, expected = service(gpu, high_base)
        model = Path(args[args.index("--model-path") + 1]).name
    if (
        Path(info["model_path"]).name != model
        or info["attention_backend"] != backend
        or info["kv_cache_dtype"]
        not in (("auto", "bf16", "bfloat16") if bf16 else ("fp8_e4m3",))
        or info["page_size"] != (128 if sparse else 1 if bf16 else 64)
    ):
        raise RuntimeError("Unexpected service configuration")
    path = Path(f"{base}.server.log")
    pid = int(Path(f"{base}.server.pid").read_text())
    if not os.path.samefile(f"/proc/{pid}/fd/1", path):
        raise RuntimeError("Stale server log")
    if sparse or high_base:
        if not high_base:
            expected = service(gpu)[1]
        actual = Path(f"/proc/{pid}/environ").read_bytes().split(b"\x00")
        if any(f"{k}={v}".encode() not in actual for k, v in expected.items()):
            raise RuntimeError("Sparse launcher settings mismatch")
    probe = requests.post(
        url + "/v1/chat/completions",
        json=dict(
            model="q38",
            messages=[dict(role="user", content="What is 3+4? Answer with one digit.")],
            temperature=0,
            max_tokens=16,
            chat_template_kwargs=dict(enable_thinking=False),
        ),
        timeout=180,
    )
    probe.raise_for_status()
    answer = probe.json()["choices"][0]["message"]["content"].strip()
    if not re.search(r"\b7\b", answer):
        raise RuntimeError(f"Unexpected smoke test response {answer!r}")
    log = path.read_text(errors="replace")
    proof = {}
    for phase in (() if bf16 else ("prefill", "decode")):
        if sparse:
            marker = "tritonm sparse" if kernel == "tritonm" else "fa4_sparse paged"
            pattern = rf"{marker} {phase} torch.Size\(\[\d+, 24, 256\]\)[^\r\n]*torch\.float8_e4m3fn[^\r\n]*"
        else:
            pattern = (
                rf"Q38_FP8 {phase} trtllm_paged_attention_\w+ QKV=E4M3 D=256 [^\r\n]*"
            )
        line = re.search(pattern, log)
        if not line:
            raise RuntimeError(f"{phase} FP8 launch not observed")
        proof[phase] = line.group()
    config = {
        k: info.get(k)
        for k in (
            "model_path",
            "quantization",
            "kv_cache_dtype",
            "attention_backend",
            "page_size",
            "mamba_radix_cache_strategy",
            "max_running_requests",
            "context_length",
            "cuda_graph_backend_prefill",
        )
    }
    config.update(gpu=gpu, pid=pid, probe=answer, launches=proof)
    if weight24:
        requests.post(
            url + "/generate",
            json={
                "input_ids": [100] * 128,
                "sampling_params": {"temperature": 0, "max_new_tokens": 2},
            },
            timeout=120,
        ).raise_for_status()
        verify_projections(path.read_text(errors="replace"))
        config.update(
            mlp="weight " + MASK,
            mlp_layers=64,
            mlp_dtype=KIND,
            projections=(
                ["down_proj"]
                if os.environ.get("Q38_DOWN_ONLY") == "1"
                else ["gate_up_proj", "down_proj"]
            ),
            gemm=GEMM,
            weight_implementation=IMPL,
        )
    if mlp_only:
        kinds = high_base.split("_")[0]
        lines = re.findall(rf"Q38_MLP {kinds} layer (\d+) rows (\d+) sparse_down", log)
        for small in (False, True):
            layers = {int(i) for i, n in lines if (int(n) <= 64) == small}
            if layers != set(range(64)):
                raise RuntimeError(
                    f"MLP launches missing for small={small}: {set(range(64))-layers}"
                )
        config.update(mlp="sparse", mlp_layers=64, mlp_dtype=kinds, settings=expected)
    if sparse:
        config.update(kernel=kernel, sparsity="P 2:4", settings=expected)
    if high_base:
        # Probe the production API with identical messages. Only xhigh should
        # add the checkpoint's 42-token reasoning instruction vs medium.
        sizes = {}
        for effort in ("medium", "xhigh"):
            r = requests.post(
                url + "/v1/chat/completions",
                json=dict(
                    model="q38",
                    messages=[
                        dict(
                            role="user",
                            content=[dict(type="text", text="What is 3+4?")],
                        )
                    ],
                    temperature=0,
                    max_tokens=1,
                    reasoning_effort=effort,
                    chat_template_kwargs=dict(enable_thinking=True),
                ),
                timeout=120,
            )
            r.raise_for_status()
            sizes[effort] = r.json()["usage"]["prompt_tokens"]
        print("Prompt token counts", sizes, flush=True)
        if sizes["xhigh"] - sizes["medium"] != 42:
            raise RuntimeError("Unexpected xhigh instruction length")
        config.update(reasoning_effort="xhigh", probe_prompt_tokens=sizes)
    Path(f"{base}.config.json").write_text(json.dumps(config, indent=2))
    print(config, flush=True)
