"""SM100 256d sparse BF16/E4M3, packed queries and native 128-token TMA pages."""

import functools
import inspect

import torch
from flash_attn.cute import interface
from .dispatch import sparse_forward


@functools.cache
def paged_forward(fp8=True, *, decode_only=False, scheduled=False):
    # Reuse the sparse generic SM100 class. The dense HD256 specialization
    # rejects seqused_k and external descales before constructing the kernel.
    fwd = sparse_forward(
        True, fp8, True, True, decode_only=decode_only, scheduled=scheduled
    )
    env = dict(fwd.__globals__)
    env["FlashAttentionForwardSm100"] = env["BlackwellFusedMultiHeadAttentionForward"]
    src = inspect.getsource(interface._flash_attn_fwd)
    for old, new in [
        (
            "use_dedicated_hd256_kernel = arch // 10 in [10, 11] and head_dim == 256 and head_dim_v == 256",
            "use_dedicated_hd256_kernel = False",
        ),
        (
            "use_2cta_instrs = use_2cta_instrs or use_dedicated_hd256_kernel",
            "use_2cta_instrs = False",
        ),
        ("q_stage = 2 if seqlen_q_packgqa > tile_m else 1", "q_stage = 1"),
    ]:
        if src.count(old) != 1:
            raise RuntimeError(f"Unexpected FA4 source: {old}")
        src = src.replace(old, new)
    exec(compile(src, "<fa4_sparse_paged>", "exec"), env)
    fn = env["_flash_attn_fwd"]
    fn.compile_cache = {}
    return fn


def paged(
    q,
    k,
    v,
    table,
    lengths,
    cu_q,
    max_q,
    scale=1 / 16,
    out=None,
    k_scale=None,
    v_scale=None,
    pack=None,
    split=False,
):
    assert q.ndim == 3 and q.shape[1:] == (24, 256)
    assert k.shape == v.shape and k.shape[1:] == (128, 4, 256)
    assert k.dtype == v.dtype and k.dtype in (torch.float8_e4m3fn, torch.bfloat16)
    fp8 = k.dtype == torch.float8_e4m3fn
    if not fp8 and (
        q.dtype != torch.bfloat16 or k_scale is not None or v_scale is not None
    ):
        raise ValueError("BF16 attention requires BF16 Q and unscaled BF16 KV")
    if pack is None:
        pack = max_q == 1 and len(q) >= 8
    # Choose by static shapes only. The length vector changes on graph replay.
    if (
        split
        and max_q == 1
        and len(q) == len(table)
        and 0 < len(q) <= (16 if split == "auto" else 4)
        and table.shape[1] >= 8
        and k_scale is None
        and v_scale is None
        and (out is None or out.is_contiguous())
    ):
        from .split import split_decode

        if split == "auto":
            parts = min(
                32 >> ((len(q) - 1).bit_length()),
                1 << (table.shape[1].bit_length() - 1),
            )
            return split_decode(q, k, v, table, lengths, parts, scale, out, pack=True)
        parts = 16 if len(q) == 1 and table.shape[1] >= 128 else 4
        return split_decode(q, k, v, table, lengths, parts, scale, out)
    return paged_forward(fp8)(
        q.to(k.dtype),
        k,
        v,
        cu_seqlens_q=cu_q,
        seqused_k=lengths,
        max_seqlen_q=max_q,
        max_seqlen_k=table.shape[1] * 128,
        page_table=table,
        causal=True,
        pack_gqa=pack,
        num_splits=1,
        softmax_scale=scale,
        out=out,
        k_descale=k_scale,
        v_descale=v_scale,
    )[0]
