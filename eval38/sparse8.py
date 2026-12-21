"""Configuration shared by the queue, service checks, workers and scorers."""

from pathlib import Path
import sys

PORT = 31220
VARIANTS = ("fp8_tritonm", "fp8_fa4_sparse", "nvfp4_tritonm", "nvfp4_fa4_sparse")
COUNTS = dict(ifbench=300, gpqa=198, realworldqa=765, erqa=400, lcb=1055, omni=1355)
ROOT = Path(__file__).resolve().parents[1]
BACKENDS = {"tritonm": "triton", "fa4_sparse": "fa4"}


def service(gpu):
    weights, kernel = VARIANTS[gpu].split("_", 1)
    models = ROOT.parent / "model"
    env = dict(
        CUDA_VISIBLE_DEVICES=str(gpu),
        SGLANG_JIT_DEEPGEMM_PRECOMPILE="0",
        Q38_REQUIRE_SPARSE_FP8="1",
        TRITONM_IMPL="native",
        TRITONM_TUNE_DECODE="1",
        FA4_SPARSE_SPLIT_KV="auto",
    )
    args = [
        sys.executable,
        "-m",
        kernel + ".launch",
        "--model-path",
        str(models / ("Qwen3.8-27B-" + weights.upper())),
        "--chat-template",
        str(models / "Qwen3.8-27B/chat_template.jinja"),
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT + gpu),
        "--served-model-name",
        "q38",
        "--attention-backend",
        BACKENDS[kernel],
        "--max-running-requests",
        "64",
        "--cuda-graph-max-bs",
        "64",
        "--mem-fraction-static",
        "0.84",
        "--page-size",
        "128",
        "--kv-cache-dtype",
        "fp8_e4m3",
        "--mamba-radix-cache-strategy",
        "extra_buffer",
        "--cuda-graph-backend-prefill",
        "breakable",
    ]
    return args, env
