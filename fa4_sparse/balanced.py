"""Balance long paged decode requests across a fixed CUDA-graph launch grid."""

import torch
import triton
import triton.language as tl
from .paged import paged_forward


@triton.jit
def _plan(
    Len,
    Begin,
    Chunk,
    B: tl.constexpr,
    P: tl.constexpr,
    CAP: tl.constexpr,
    MAX: tl.constexpr,
):
    i = tl.arange(0, CAP)
    n = tl.load(Len + i, i < B, 0)
    pages = tl.cdiv(n, 128)
    # One extra slot per sequence covers rounding to a whole page.
    target = tl.maximum(
        1,
        tl.maximum(
            tl.cdiv(tl.sum(pages, 0), B * (P - 1)), tl.cdiv(tl.max(pages, 0), MAX)
        ),
    )
    parts = tl.where(i < B, tl.maximum(1, tl.cdiv(pages, target)), 0)
    last = tl.cumsum(parts, axis=0)
    tl.store(Begin + i, last - parts, i < B)
    tl.store(Begin + B, tl.sum(parts, 0))
    tl.store(Chunk, target)


@triton.jit
def _scatter(
    Q,
    Tab,
    Len,
    Begin,
    Chunk,
    Sub,
    Lens,
    QQ,
    B: tl.constexpr,
    CAP: tl.constexpr,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    QB: tl.constexpr,
    QH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    slot = tl.program_id(0)
    i = tl.arange(0, CAP)
    end = tl.load(Begin + 1 + i, i < B, 2147483647)
    owner = tl.sum((slot >= end).to(tl.int32), 0)
    live = owner < B
    b = tl.minimum(B - 1, owner)
    part = slot - tl.load(Begin + b)
    size = tl.load(Chunk)
    first = part * size
    n = tl.load(Len + b)
    rem = tl.where(live, tl.maximum(0, tl.minimum(size * 128, n - first * 128)), 0)
    tl.store(Lens + slot, tl.maximum(1, rem))
    # Only initialize the table entries reachable at this replay's live length.
    for start in range(0, tl.maximum(1, tl.cdiv(rem, 128)), BLOCK):
        j = start + tl.arange(0, BLOCK)
        x = tl.load(Tab + b * STRIDE + first + j, j * 128 < rem, 0)
        tl.store(Sub + slot * WIDTH + j, x, j * 128 < tl.maximum(1, rem))
    for j in tl.static_range(6):
        off = j * 1024 + tl.arange(0, 1024)
        val = tl.load(Q + b * QB + off // 256 * QH + off % 256)
        tl.store(QQ + slot * 6144 + off, val)


@triton.jit
def _prepare(
    Q,
    Tab,
    Len,
    Begin,
    Perm,
    WAVE: tl.constexpr,
    Sub,
    Lens,
    QQ,
    B: tl.constexpr,
    CAP: tl.constexpr,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    QB: tl.constexpr,
    QH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    slot = tl.program_id(0)
    i = tl.arange(0, CAP)
    # Recompute the short scan in each warp, avoiding a separate planning
    # launch and a read-after-write dependency on the global prefix sum.
    n_all = tl.load(Len + i, i < B, 0)
    pages = tl.cdiv(n_all, 128)
    size = tl.maximum(
        1, tl.maximum(tl.cdiv(tl.sum(pages, 0), B * 4), tl.cdiv(tl.max(pages, 0), 32))
    )
    parts = tl.where(i < B, tl.maximum(1, tl.cdiv(pages, size)), 0)
    end = tl.cumsum(parts, axis=0)
    total = tl.sum(parts, 0)
    if slot == 0:
        tl.store(Begin + i, end - parts, i < B)
        tl.store(Begin + B, total)
        # The final column is reserved for the persistent scheduler.
        tl.store(Sub + WIDTH - 1, total)
    owner = tl.sum(((slot >= end) & (i < B)).to(tl.int32), 0)
    live = slot < total
    b = tl.minimum(B - 1, owner)
    part = slot - tl.sum(tl.where(i == b, end - parts, 0), 0)
    first = part * size
    n = tl.sum(tl.where(i == b, n_all, 0), 0)
    # Schedule complete parts first. Stable-rank each request's last part
    # by page count, then reverse the next wave so long and short tails
    # land on the same persistent SM. Preserve logical order for reduction.
    last = tl.sum(tl.where(i == b, end, 0), 0)
    tails = pages - (parts - 1) * size
    mine = tl.sum(tl.where(i == b, tails, 0), 0)
    rank = tl.sum(
        ((i < B) & ((tails > mine) | ((tails == mine) & (i < b)))).to(tl.int32), 0
    )
    idx = total - B + rank
    start = (total - B) // WAVE * WAVE
    rev = tl.minimum(WAVE, total - start - WAVE)
    idx = tl.where(
        (idx >= start + WAVE) & (idx < start + WAVE + rev),
        2 * (start + WAVE) + rev - 1 - idx,
        idx,
    )
    dest = tl.where(slot + 1 == last, idx, slot - b)
    tl.store(Perm + slot, dest, live)
    slot = tl.where(live, dest, slot)
    rem = tl.where(live, tl.maximum(0, tl.minimum(size * 128, n - first * 128)), 0)
    tl.store(Lens + slot, tl.where(live, tl.maximum(1, rem), 0))
    if live:
        # Only initialize the table entries reachable at this replay's live length.
        for start in range(0, tl.maximum(1, tl.cdiv(rem, 128)), BLOCK):
            j = start + tl.arange(0, BLOCK)
            x = tl.load(Tab + b * STRIDE + first + j, j * 128 < rem, 0)
            tl.store(Sub + slot * WIDTH + j, x, j * 128 < tl.maximum(1, rem))
        for j in tl.static_range(6):
            off = j * 1024 + tl.arange(0, 1024)
            val = tl.load(Q + b * QB + off // 256 * QH + off % 256)
            tl.store(QQ + slot * 6144 + off, val)


@triton.jit
def _reduce(O, LSE, Begin, Len, Y, Perm, MAX: tl.constexpr, D: tl.constexpr):
    h = tl.program_id(0)
    b = h // 24
    i = tl.arange(0, MAX)
    d = tl.program_id(1) * D + tl.arange(0, D)
    start = tl.load(Begin + b)
    stop = tl.load(Begin + b + 1)
    valid = start + i < stop
    slot = start + i
    if Perm is not None:
        slot = tl.load(Perm + slot, valid, 0)
    r = slot * 24 + h % 24
    l = tl.load(LSE + r, valid, -float("inf"))
    w = tl.exp(l - tl.max(l, 0))
    x = tl.load(O + r[:, None] * 256 + d[None, :], valid[:, None], 0.0)
    y = tl.sum(x.to(tl.float32) * w[:, None], 0) / tl.sum(w, 0)
    tl.store(Y + h * 256 + d, tl.where(tl.load(Len + b) > 0, y, 0.0))


def decode(
    q, k, v, table, lengths, out, scale=1 / 16, *, budget=5, maximum=32, scheduled=False
):
    b = len(q)
    # This variant omits work for rows above 31. Six GQA rows are live.
    assert k.shape == v.shape and k.shape[1:] == (128, 4, 256)
    assert k.dtype == v.dtype and k.dtype in (torch.float8_e4m3fn, torch.bfloat16)
    assert lengths.shape == (b,) and out.shape == q.shape
    assert b > 0 and table.shape[1] > 0
    assert q.shape == (b, 24, 256) and q.stride(2) == 1 and out.is_contiguous()
    assert table.shape[0] == b and table.stride(1) == 1 and lengths.is_contiguous()
    assert budget >= 2 and maximum > 0 and maximum & (maximum - 1) == 0
    width = table.shape[1]
    if scheduled:
        assert 32 <= b <= 64 and budget == 5 and maximum == 32
        # At most ceil(width/4) pages per part. Keep one extra column
        # for the number of live segments, then align each row to 16 B.
        width = triton.cdiv(triton.cdiv(width, 4) + 1, 4) * 4
    slots = b * budget
    cap = triton.next_power_of_2(b)
    begin = table.new_empty(b + 1)
    perm = table.new_empty(slots) if scheduled else None
    lens = lengths.new_empty(slots)
    sub = table.new_empty(slots, width)
    qq = k.new_empty(slots, 1, 24, 256)
    if scheduled:
        wave = max(
            1, torch.cuda.get_device_properties(q.device).multi_processor_count // 4
        )
        _prepare[(slots,)](
            q,
            table,
            lengths,
            begin,
            perm,
            wave,
            sub,
            lens,
            qq,
            b,
            cap,
            width,
            table.stride(0),
            q.stride(0),
            q.stride(1),
            128,
            num_warps=1,
        )
    else:
        chunk = table.new_empty(1)
        _plan[(1,)](lengths, begin, chunk, b, budget, cap, maximum, num_warps=1)
        _scatter[(slots,)](
            q,
            table,
            lengths,
            begin,
            chunk,
            sub,
            lens,
            qq,
            b,
            cap,
            width,
            table.stride(0),
            q.stride(0),
            q.stride(1),
            128,
            num_warps=4,
        )
    o, lse = paged_forward(
        k.dtype == torch.float8_e4m3fn, decode_only=True, scheduled=scheduled
    )(
        qq,
        k,
        v,
        seqused_k=lens,
        max_seqlen_q=1,
        max_seqlen_k=width * 128,
        page_table=sub,
        causal=False,
        pack_gqa=True,
        num_splits=1,
        softmax_scale=scale,
        return_lse=True,
    )[
        :2
    ]
    assert lse.is_contiguous() and o.is_contiguous()
    _reduce[(b * 24, 4)](o, lse, begin, lengths, out, perm, maximum, 64, num_warps=2)
    return out
