"""Four-task, seven-configuration Qwen xhigh evaluation, one process per GPU."""

import sys
from pathlib import Path
from sparse8 import PORT, ROOT, VARIANTS as SPARSE, service as sparse_service

COUNTS = dict(ifbench=300, gpqa=198, realworldqa=765, erqa=400)
BASES = (
    "bf16",
    "fp8_attn8",
    "nvfp4_attn8",
    "fp8_tritonm",
    "nvfp4_tritonm",
    "fp8_fa4_sparse",
    "nvfp4_fa4_sparse",
)
MODELS = tuple(base + "_xhigh" for base in BASES)


def service(gpu, base):
    assert base in BASES and gpu in range(4)
    if base in SPARSE:
        cmd, env = sparse_service(SPARSE.index(base))
        cmd[cmd.index("--port") + 1] = str(PORT + gpu)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        return cmd, env
    env = {"CUDA_VISIBLE_DEVICES": str(gpu), "SGLANG_JIT_DEEPGEMM_PRECOMPILE": "0"}
    bf16 = base == "bf16"
    weights = "Qwen3.8-27B" + ("" if bf16 else "-" + base.split("_")[0].upper())
    models = ROOT.parent / "model"
    launch = (
        ["-m", "sglang.launch_server"]
        if bf16
        else [str(ROOT / "eval38" / "fp8_attention.py")]
    )
    args = [
        sys.executable,
        *launch,
        "--model-path",
        str(models / weights),
        "--chat-template",
        str(models / "Qwen3.8-27B/chat_template.jinja"),
        "--port",
        str(PORT + gpu),
        "--host",
        "127.0.0.1",
        "--served-model-name",
        "q38",
        "--max-running-requests",
        "64",
        "--cuda-graph-max-bs",
        "64",
        "--mem-fraction-static",
        "0.86",
    ]
    if not bf16:
        args.extend(
            [
                "--mamba-radix-cache-strategy",
                "extra_buffer",
                "--page-size",
                "64",
                "--attention-backend",
                "trtllm_mha",
                "--kv-cache-dtype",
                "fp8_e4m3",
            ]
        )
    return args, env
