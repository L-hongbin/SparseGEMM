"""Decode-only page-aligned split KV and log-sum-exp reduction."""

import torch
import triton
import triton.language as tl
from .paged import paged_forward


@triton.jit
def _partition(
    Tab,
    Len,
    Sub,
    Size,
    Stride: tl.constexpr,
    S: tl.constexpr,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    i = tl.program_id(1)
    n = tl.load(Len + b)
    chunk = tl.cdiv(n, 128 * S)
    first = i * chunk
    rem = tl.maximum(0, tl.minimum(n - first * 128, chunk * 128))
    # Give empty partitions a valid dummy token. The reducer ignores them.
    tl.store(Size + b * S + i, tl.maximum(1, rem))
    j = tl.arange(0, BLOCK)
    src = tl.where(rem > 0, first + j, 0)
    page = tl.load(Tab + b * Stride + src, (j * 128 < rem) & (j < W), other=0)
    tl.store(Sub + (b * S + i) * W + j, page, j < W)


@triton.jit
def _merge(O, Lse, Len, Y, S: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    i = tl.arange(0, S)
    j = tl.arange(0, 256)
    n = tl.load(Len + b)
    mask = i * tl.cdiv(n, 128 * S) * 128 < n
    l = tl.load(Lse + (b * S + i) * 24 + h, mask, -float("inf"))
    w = tl.exp(l - tl.max(l, 0))
    v = tl.load(
        O + ((b * S + i[:, None]) * 24 + h) * 256 + j[None, :], mask[:, None], 0.0
    )
    y = tl.sum(v.to(tl.float32) * w[:, None], 0) / tl.sum(w, 0)
    tl.store(Y + (b * 24 + h) * 256 + j, tl.where(n > 0, y, 0.0))


def split_decode(q, k, v, table, lengths, s, scale=1 / 16, out=None, *, pack=False):
    b = len(q)
    assert b == len(table) and table.stride(1) == 1
    width = triton.cdiv(table.shape[1], s)
    sub = table.new_empty((b * s, width))
    lens = lengths.new_empty(b * s)
    _partition[(b, s)](
        table,
        lengths,
        sub,
        lens,
        table.stride(0),
        s,
        width,
        triton.next_power_of_2(width),
        num_warps=1,
    )
    qq = (
        q.to(k.dtype)[:, None]
        .expand(-1, s, -1, -1)
        .contiguous()
        .view(b * s, 1, 24, 256)
    )
    o, lse = paged_forward(k.dtype == torch.float8_e4m3fn)(
        qq,
        k,
        v,
        seqused_k=lens,
        max_seqlen_q=1,
        max_seqlen_k=width * 128,
        page_table=sub,
        causal=False,
        pack_gqa=pack,
        num_splits=1,
        softmax_scale=scale,
        return_lse=True,
    )[:2]
    if out is None:
        out = torch.empty(q.shape, device=q.device, dtype=torch.bfloat16)
    assert out.is_contiguous() and lse.is_contiguous() and o.is_contiguous()
    _merge[(b, 24)](o, lse, lengths, out, s, num_warps=2)
    return out
