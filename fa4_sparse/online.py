"""Inference-only 2:4 attention for FA4's SM100 register row layout."""

import torch
import cutlass
from cutlass import cute, Float32
from flash_attn.cute.interface import flash_attn_func


@cute.jit
def prune_four(vals, offset: cutlass.Constexpr):
    # When neither pair dominates, keep the winner of each pair.
    # The left pair wins cross-pair ties, the first lane wins internal ties.
    a, b = vals[offset], vals[offset + 1]
    c, d = vals[offset + 2], vals[offset + 3]
    left = -cute.arch.fmax(-a, -b) >= cute.arch.fmax(c, d)
    right = -cute.arch.fmax(-c, -d) > cute.arch.fmax(a, b)
    vals[offset] = a if left | ((a >= b) & ~right) else -Float32.inf
    vals[offset + 1] = b if left | ((b > a) & ~right) else -Float32.inf
    vals[offset + 2] = c if right | ((c >= d) & ~left) else -Float32.inf
    vals[offset + 3] = d if right | ((d > c) & ~left) else -Float32.inf


FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)


def attention(
    q,
    k,
    v,
    *,
    causal=False,
    sparse=True,
    native=True,
    return_lse=False,
    q_descale=None,
    k_descale=None,
    v_descale=None
):
    """FA4 forward on B,S,H,D tensors. FP8 scales are FP32 [batch, KV heads]."""
    fp8 = q.dtype in FP8
    scales = (q_descale, k_descale, v_descale)
    if not fp8 and any(x is not None for x in scales):
        raise ValueError("descale tensors require FP8 inputs")
    if not sparse and not fp8:
        return flash_attn_func(
            q, k, v, causal=causal, pack_gqa=False, num_splits=1, return_lse=return_lse
        )
    if not q.is_cuda or torch.cuda.get_device_capability(q.device) != (10, 0):
        raise ValueError("Expected SM100")
    if any(x.requires_grad for x in (q, k, v)):
        raise ValueError("Inference only")
    if q.dtype not in (torch.bfloat16, torch.float16, *FP8) or q.size(-1) not in (
        64,
        128,
        256,
    ):
        raise ValueError("Use BF16, FP16, E4M3FN or E5M2 and dimensions 64, 128 or 256")
    if any(
        x.device != q.device or x.dtype != q.dtype or x.ndim != 4 for x in (q, k, v)
    ):
        raise ValueError("Q/K/V must be 4D with matching device and dtype")
    if (
        v.shape != k.shape
        or q.size(-1) != k.size(-1)
        or q.size(0) != k.size(0)
        or not k.size(2)
        or q.size(2) % k.size(2)
    ):
        raise ValueError("Incompatible Q/K/V shapes")
    for scale in scales:
        if scale is not None and (
            scale.device != q.device
            or scale.dtype != torch.float32
            or scale.shape != (q.size(0), k.size(2))
            or scale.requires_grad
        ):
            raise ValueError(
                "Expected FP32 descale [batch, KV heads] on the input device"
            )
    from .dispatch import sparse_forward

    fwd = sparse_forward(q.size(-1) == 256, fp8, sparse, native)
    return fwd(
        q,
        k,
        v,
        causal=causal,
        pack_gqa=False,
        return_lse=return_lse,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
    )[:2]
