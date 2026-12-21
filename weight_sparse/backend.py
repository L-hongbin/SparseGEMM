"""BF16 TP=1 sparse weights only. No dense fallback for either MLP projection."""

import re
import sys
from functools import wraps
import torch
import torch.nn.functional as F
import os


def compress(w):
    if (
        w.ndim != 2
        or not w.is_cuda
        or w.dtype != torch.bfloat16
        or not w.is_contiguous()
    ):
        raise RuntimeError("Expected a contiguous BF16 CUDA weight matrix")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "Sparse weights must be compressed before CUDA Graph capture"
        )
    for chunk in w.split(1024):
        if not (chunk.view(-1, 4).count_nonzero(1) <= 2).all().item():
            raise RuntimeError("Weight violates K 2:4 sparsity")
    packed = torch._cslt_compress(w)
    assert packed.numel() * 16 == w.numel() * 9
    return packed


def project(x, packed):
    # N in the transposed GEMM is the number of tokens. Align to 8 for BF16.
    n = x.shape[0]
    pad = -n % 8
    if pad:
        x = F.pad(x, (0, 0, 0, pad))
    return torch._cslt_sparse_mm(packed, x.T, transpose_result=True)[:n]


def install():
    from sglang.srt.models.qwen2_moe import Qwen2MoeMLP

    cls = Qwen2MoeMLP
    if getattr(cls.forward, "_q38_weights", False):
        return
    original = cls.forward
    down_only = os.getenv("Q38_DOWN_ONLY") == "1"
    seen = set()

    @wraps(original)
    def forward(self, x):
        g, d = self.gate_up_proj, self.down_proj
        if not hasattr(self, "_weight_layer"):
            match = re.search(r"(?:^|\.)layers\.(\d+)\.mlp\.gate_up_proj$", g.prefix)
            if (
                not match
                or g.tp_size != 1
                or d.tp_size != 1
                or g.bias is not None
                or d.bias is not None
            ):
                raise RuntimeError(f"Unsupported layer {g.prefix}")
            if g.weight.shape != (34816, 5120) or d.weight.shape != (5120, 17408):
                raise RuntimeError("Unexpected weight shapes")
            # Replace both dense buffers before graph capture. This inference
            # worker never uses or serializes the original Linear modules.
            if not down_only:
                g.weight.data = compress(g.weight.data)
            d.weight.data = compress(d.weight.data)
            self._weight_layer = int(match[1])
        if (
            x.ndim != 2
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or x.size(1) != 5120
        ):
            raise RuntimeError(f"Unsupported input {x.shape} {x.dtype}")
        if x.shape[0] == 0:
            return x
        y = F.linear(x, g.weight) if down_only else project(x.contiguous(), g.weight)
        z = project(self.act_fn(y), d.weight)
        key = (self._weight_layer, "small" if len(x) <= 64 else "large")
        if key not in seen:
            print(
                "Q38_WEIGHT24",
                key[0],
                key[1],
                len(x),
                "dense_gate_up sparse_down cuSPARSELt"
                if down_only
                else "gate_up_proj down_proj cuSPARSELt",
                file=sys.stderr,
                flush=True,
            )
            seen.add(key)
        return z

    forward._q38_weights = True
    cls.forward = forward
