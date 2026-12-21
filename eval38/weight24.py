"""TP1 replicas share answer files for a single precision, across all six tasks."""

import re, os
import xhigh
from sparse8 import COUNTS, ROOT

KIND = os.environ.get("Q38_WEIGHT_KIND", "bf16")
BITS = {"bf16": 16, "fp8": 8, "nvfp4": 4}[KIND]
IMPL = "baseline" if BITS == 16 else os.getenv("Q38_WEIGHT_IMPL", "split2_acc")
BASE = KIND if BITS == 16 else KIND + "_attn8"
GEMM = "cuSPARSELt" if BITS == 16 else "CUTLASS"
TAG = KIND + "_weight24_xhigh_extra"
DOWN_ONLY = os.getenv("Q38_DOWN_ONLY") == "1"
if DOWN_ONLY:
    TAG += "_down_only"
SUFFIX = ("_down_only" if DOWN_ONLY else "") if BITS == 16 else "_" + KIND
MASK = "pair4of8" if BITS == 4 else "2of4"
MODEL = ROOT.parent / (
    f"model/Qwen3.8-27B-{KIND.upper()}-MLP-"
    + ("Down-SparseGPT-" if DOWN_ONLY else "SparseGPT-")
    + MASK
)


def worker(gpu):
    return TAG + f".gpu{gpu}"


def service(gpu, base=BASE):
    assert base == BASE
    args, env = xhigh.service(gpu, base)
    return switch(args, env), env


def switch(args, env=None):
    assert (MODEL / "sparse_mlp.json").exists()
    args[args.index("--model-path") + 1] = str(MODEL)
    if BITS == 16:
        args[args.index("sglang.launch_server")] = "weight_sparse.launch"
        if DOWN_ONLY:
            env["Q38_DOWN_ONLY"] = "1"
    else:
        args[1 : args.index("--model-path")] = ["-m", "weight_sparse.launch_low"]
        env.update(Q38_WEIGHT_BITS=str(BITS))
    return args


def verify_projections(log):
    if DOWN_ONLY:
        prefix = "Q38_WEIGHT24" if BITS == 16 else f"Q38_WEIGHT_LOW {BITS}"
        suffix = "cuSPARSELt" if BITS == 16 else "CUTLASS"
        for key in ("small", "large"):
            hits = re.findall(
                rf"{prefix} (\d+) {key} \d+ dense_gate_up sparse_down {suffix}"
                + ("" if BITS == 16 else (" " + IMPL if key == "small" else " baseline")),
                log,
            )
            if set(map(int, hits)) != set(range(64)):
                raise RuntimeError(
                    f"Missing down-only sparse dispatch for {key}, got {len(hits)} layers"
                )
        return
    prefix = "Q38_WEIGHT24" if BITS == 16 else f"Q38_WEIGHT_LOW {BITS}"
    for key in ("small", "large"):
        hits = re.findall(
            rf"{prefix} (\d+) {key} \d+ gate_up_proj down_proj {GEMM}"
            + ("" if BITS == 16 else (" " + IMPL if key == "small" else " baseline")),
            log,
        )
        if set(map(int, hits)) != set(range(64)):
            raise RuntimeError(
                f"Missing sparse dispatch for {key}, got {len(hits)} layers"
            )
