"""Separate the K16->K32 weight conversion, pair pruning and activation quantization."""

import json
from pathlib import Path

import torch
from safetensors import safe_open

from . import pack
from .backend import project
from .check import decode4, apply_mask
from .native import K, N
from .probe import swiglu


def load(root):
    idx = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]

    def get(s):
        name = "model.language_model.layers.32.mlp.down_proj." + s
        with safe_open(root / idx[name], framework="pt", device="cpu") as f:
            return f.get_tensor(name).cuda()

    return [get(s) for s in ["weight", "weight_scale", "input_scale", "weight_scale_2"]]


def error(new, old):
    return round(((new - old).norm() / old.norm()).item(), 7)


if __name__ == "__main__":
    torch.manual_seed(38)
    torch.backends.cuda.matmul.allow_tf32 = False
    w, s, gs, gw = load(Path("../model/Qwen3.8-27B-NVFP4"))
    w32, s32 = pack.fp4_weight(w, pack.swizzle(s))

    def recover(v, scale):
        return (
            decode4(v).view(N, scale.shape[1], -1) * scale.float()[..., None] * gw
        ).view(N, K)

    orig = recover(w, s)
    cvt = recover(w32, pack.unswizzle(s32))
    gu = torch.randn(512, K * 2, device="cuda", dtype=torch.bfloat16)
    z = swiglu(gu, False).float()
    zp, _ = apply_mask(z, 4)
    dense = z @ orig.T
    converted = z @ cvt.T
    pruned = zp @ cvt.T
    kernel = project(gu, "nvfp4", (w32, s32, gs * gw, 1.0 / gs)).float()
    print(
        json.dumps(
            dict(
                weight_conversion=error(cvt, orig),
                output_conversion=error(converted, dense),
                pair_prune=error(pruned, converted),
                activation_quant_and_mma=error(kernel, pruned),
                total=error(kernel, dense),
            ),
            indent=2,
        )
    )
