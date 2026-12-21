"""SM100 E4M3 sparse GQA prefill and split-KV decode, eight warps per CTA."""

from triton.experimental import gluon
import triton.experimental.gluon.language as L


@gluon.jit
def _top2(x):
    # Stable pairwise tournament. Store winners in original key order.
    x = L.convert_layout(x, L.BlockedLayout([1, 4], [8, 4], [1, 8], [1, 0]))
    even, odd = L.split(L.reshape(x, (16, 16, 2, 2)))
    a, c = L.split(even)
    b, d = L.split(odd)
    ab = a >= b
    cd = c >= d
    hi = L.maximum(a, b)
    lo = L.minimum(a, b)
    hj = L.maximum(c, d)
    lj = L.minimum(c, d)
    left = lo >= hj
    right = lj > hi
    i = L.where(left, 0, L.where(right, 2, L.where(ab, 0, 1)))
    j = L.where(left, 1, L.where(right, 3, L.where(cd, 2, 3)))
    return (
        L.where(left, a, L.where(right, c, hi)),
        L.where(left, b, L.where(right, d, hj)),
        i | (j << 2),
    )


@gluon.jit
def _fragments(x):
    # [row, half-K, lane%4] -> four [8,4] register fragments
    T: L.constexpr = L.BlockedLayout([1, 1], [8, 4], [1, 8], [1, 0])
    x = L.convert_layout(x, L.BlockedLayout([2, 2], [8, 4], [1, 8], [1, 0]))
    frag = L.permute(L.reshape(x, (2, 8, 2, 4)), (1, 3, 0, 2))
    low, high = L.split(
        L.convert_layout(
            frag,
            L.BlockedLayout([1, 1, 2, 2], [8, 4, 1, 1], [1, 8, 1, 1], [3, 2, 1, 0]),
        )
    )
    a, b = L.split(low)
    c, d = L.split(high)
    return (
        L.convert_layout(a, T),
        L.convert_layout(b, T),
        L.convert_layout(c, T),
        L.convert_layout(d, T),
    )


@gluon.jit
def _compress(p, r, meta):
    F: L.constexpr = L.BlockedLayout([1, 2], [8, 4], [1, 8], [1, 0])
    p = L.convert_layout(p, F)
    r = L.convert_layout(r, F)
    meta = L.convert_layout(meta, F)
    u = p.to(L.float8e4nv).to(L.uint8, bitcast=True).to(L.int32)
    v = r.to(L.float8e4nv).to(L.uint8, bitcast=True).to(L.int32)
    x, y = L.split(L.reshape(u | (v << 8), (16, 8, 2)))
    a, b, c, d = _fragments(x | (y << 16))
    m, n = L.split(L.reshape(meta, (16, 8, 2)))
    # Each lane supplies one byte. Collect the row into its designated lane.
    m0, m1, m2, m3 = _fragments(m | (n << 4))
    T: L.constexpr = L.BlockedLayout([1, 1], [8, 4], [1, 8], [1, 0])
    lane = L.arange(0, 4, layout=L.SliceLayout(0, T))
    # Transpose 4x4 bytes with two XOR exchanges.
    e0 = L.where((lane[None, :] & 1) == 0, m0, m1)
    e1 = L.where((lane[None, :] & 1) == 0, m1, m0)
    e2 = L.where((lane[None, :] & 1) == 0, m2, m3)
    e3 = L.where((lane[None, :] & 1) == 0, m3, m2)
    pair = L.inline_asm_elementwise(
        "shfl.sync.bfly.b32 $0,$1,1,31,0xffffffff;",
        constraints="=r,r",
        args=[e1 | (e3 << 16)],
        dtype=L.int32,
        is_pure=True,
        pack=1,
    )
    z = L.where(
        (lane[None, :] & 1) == 0,
        e0 | (e2 << 16) | (pair << 8),
        pair | (e0 << 8) | (e2 << 24),
    )
    other = L.inline_asm_elementwise(
        "shfl.sync.bfly.b32 $0,$1,2,31,0xffffffff;",
        constraints="=r,r",
        args=[z],
        dtype=L.int32,
        is_pure=True,
        pack=1,
    )
    md = L.where(
        lane[None, :] < 2,
        (z & 65535) | (other << 16),
        (z & -65536) | ((other >> 16) & 65535),
    )
    return a, b, c, d, md


@gluon.jit
def _pv(a, b, c, d, md, v, D: L.constexpr):
    # B operand has 4 successive K bytes per lane and 4 groups spaced by 16.
    T: L.constexpr = L.BlockedLayout([1, 1, 1], [8, 4, 1], [1, 1, 8], [1, 0, 2])
    v = L.convert_layout(v, L.BlockedLayout([4, 1], [4, 8], [1, 8], [0, 1]))
    x = L.permute(
        L.reshape(v.to(L.uint8, bitcast=True), (4, 4, 4, D // 8, 8)), (4, 1, 3, 0, 2)
    )
    p, q = L.split(L.reshape(x, (8, 4, D // 8, 4, 2, 2)))
    y, z = L.split(p.to(L.int32) | (q.to(L.int32) << 8))
    lo, hi = L.split(L.reshape(y | (z << 16), (8, 4, D // 8, 2, 2)))
    v0, v2 = L.split(lo)
    v1, v3 = L.split(hi)
    zero = L.full((8, 4, D // 8), 0, L.int32, layout=T)
    aa = L.convert_layout(a, L.SliceLayout(2, T))[:, :, None] + zero
    bb = L.convert_layout(b, L.SliceLayout(2, T))[:, :, None] + zero
    cc = L.convert_layout(c, L.SliceLayout(2, T))[:, :, None] + zero
    dd = L.convert_layout(d, L.SliceLayout(2, T))[:, :, None] + zero
    mm = L.convert_layout(md, L.SliceLayout(2, T))[:, :, None] + zero
    o0, o1, o2, o3 = L.inline_asm_elementwise(
        "mma.sp.sync.aligned.m16n8k64.row.col.f32.e4m3.e4m3.f32 {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9,$10,$11}, {$13,$13,$13,$13}, $12, 0;",
        constraints="=f,=f,=f,=f,r,r,r,r,r,r,r,r,r,f",
        args=[
            aa,
            bb,
            cc,
            dd,
            L.convert_layout(v0, T),
            L.convert_layout(v1, T),
            L.convert_layout(v2, T),
            L.convert_layout(v3, T),
            mm,
            zero.to(L.float32),
        ],
        dtype=(L.float32, L.float32, L.float32, L.float32),
        is_pure=True,
        pack=1,
    )
    result = L.join(L.join(o0, o1), L.join(o2, o3))
    return L.reshape(L.permute(result, (4, 0, 2, 1, 3)), (16, D))


@gluon.jit
def _stage(
    Q,
    K,
    V,
    Ptr,
    Idx,
    Out,
    Lse,
    Splits,
    scale,
    QB: L.constexpr,
    QH: L.constexpr,
    KB: L.constexpr,
    VB: L.constexpr,
    NH: L.constexpr,
    G: L.constexpr,
    D: L.constexpr,
    S: L.constexpr,
    Qptr=None,
    NewK=None,
    NewV=None,
    ks=1.0,
    vs=1.0,
    PREFILL: L.constexpr = False,
):
    M: L.constexpr = L.NVMMADistributedLayout([2, 0], [1, 8], [16, 8])
    A: L.constexpr = L.DotOperandLayout(0, M, 4)
    B: L.constexpr = L.DotOperandLayout(1, M, 4)
    R: L.constexpr = L.SliceLayout(1, M)
    X: L.constexpr = L.BlockedLayout([1, 16], [2, 16], [8, 1], [1, 0])
    b = L.program_id(0)
    head = L.program_id(1)
    h = head // G if PREFILL else head
    s = L.program_id(2)
    base = L.load(Ptr + b)
    length = L.load(Ptr + b + 1) - base
    if PREFILL:
        first = L.load(Qptr + b)
        qlen = L.load(Qptr + b + 1) - first
        start = 0
        end = L.where(s * 16 < qlen, length + L.minimum(qlen, s * 16 + 16), 0)
    else:
        part = L.cdiv(L.cdiv(length, L.load(Splits + b)), 32) * 32
        start = s * part
        end = L.minimum(length, start + part)
    if start < end:
        row = L.arange(0, 16, layout=L.SliceLayout(1, X))
        dim = L.arange(0, D, layout=L.SliceLayout(0, X))
        if PREFILL:
            qr = s * 16 + row
            q = L.load(
                Q + (first + qr[:, None]) * QB + head * QH + dim[None, :],
                qr[:, None] < qlen,
                0.0,
            ).to(L.float8e4nv)
        else:
            q = L.load(
                Q + b * QB + (h * G + row[:, None]) * QH + dim[None, :],
                row[:, None] < G,
                0.0,
            ).to(L.float8e4nv)
        qa = L.convert_layout(q, A)
        mx = L.full((16,), -float("inf"), L.float32, layout=R)
        den = L.full((16,), 0.0, L.float32, layout=R)
        acc = L.full((16, D), 0.0, L.float32, layout=M)
        for pos in range(start, end, 64):
            t = pos + L.arange(0, 64, layout=L.SliceLayout(1, X))
            ids = L.load(Idx + base + t, t < L.minimum(length, end), 0).to(L.int64)
            k = L.load(
                K + ids[:, None] * KB + h * D + dim[None, :],
                t[:, None] < L.minimum(length, end),
                0.0,
            )
            if PREFILL:
                local_k = L.load(
                    NewK
                    + ((first + t[:, None] - length) * (NH // G) + h) * D
                    + dim[None, :],
                    (t[:, None] >= length) & (t[:, None] < end),
                    0.0,
                )
                k = L.where(
                    t[:, None] < length,
                    k,
                    (local_k.to(L.float32) / ks).to(L.float8e4nv),
                )
            raw = L.nvidia.ampere.mma_v2(
                qa,
                L.convert_layout(L.permute(k, (1, 0)), B),
                L.full((16, 64), 0.0, L.float32, layout=M),
            )
            score = L.where(
                L.convert_layout(t, L.SliceLayout(0, M))[None, :] < end,
                raw * scale,
                -float("inf"),
            )
            if PREFILL:
                limit = length + s * 16 + L.arange(0, 16, layout=R)
                score = L.where(
                    L.convert_layout(t, L.SliceLayout(0, M))[None, :] <= limit[:, None],
                    score,
                    -float("inf"),
                )
            l, r, meta = _top2(score)
            nxt = L.maximum(mx, L.convert_layout(L.max(L.maximum(l, r), 1), R))
            corr = L.exp(mx - nxt)
            l = L.convert_layout(l, M)
            r = L.convert_layout(r, M)
            p = L.exp(l - nxt[:, None])
            u = L.exp(r - nxt[:, None])
            den = den * corr + L.sum(p + u, 1)
            a0, a1, a2, a3, e = _compress(p * 256.0, u * 256.0, meta)
            v = L.load(
                V + ids[:, None] * VB + h * D + dim[None, :],
                t[:, None] < L.minimum(length, end),
                0.0,
            )
            if PREFILL:
                local_v = L.load(
                    NewV
                    + ((first + t[:, None] - length) * (NH // G) + h) * D
                    + dim[None, :],
                    (t[:, None] >= length) & (t[:, None] < end),
                    0.0,
                )
                v = L.where(
                    t[:, None] < length,
                    v,
                    (local_v.to(L.float32) / vs).to(L.float8e4nv),
                )
            val = _pv(a0, a1, a2, a3, e, v, D)
            acc = acc * corr[:, None] + L.convert_layout(val, M)
            mx = nxt
        i = L.arange(0, 16, layout=R)
        j = L.arange(0, D, layout=L.SliceLayout(0, M))
        if PREFILL:
            dest = ((first + s * 16 + i).to(L.int64) * NH + head) * D
            L.store(
                Out + dest[:, None] + j[None, :],
                acc * (vs / 256.0) / den[:, None],
                (s * 16 + i[:, None]) < qlen,
            )
        else:
            off = (b.to(L.int64) * NH + h * G + i) * S + s
            L.store(
                Out + off[:, None] * D + j[None, :],
                acc / (256.0 * den[:, None]),
                i[:, None] < G,
            )
            L.store(Lse + off, mx + L.log(den), i < G)


def stage(q, k, v, ptr, idx, out, lse, splits, scale):
    b, h, d = q.shape
    n = k.shape[-2]
    return _stage[(b, n, out.shape[2])](
        q,
        k,
        v,
        ptr,
        idx,
        out,
        lse,
        splits,
        float(scale),
        q.stride(0),
        q.stride(1),
        k.stride(-3),
        v.stride(-3),
        h,
        h // n,
        d,
        out.shape[2],
        num_warps=8,
        num_stages=1,
        maxnreg=232,
    )
