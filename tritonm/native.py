"""SM100 BF16/E4M3 sparse GQA prefill and split-KV decode, 8 or 16 warps per CTA."""

from triton.experimental import gluon
import triton.experimental.gluon.language as L
from triton.experimental.gluon.language.nvidia import blackwell as bw
from .lowering import SparseKernel


@gluon.jit
def _top2(x, WG: L.constexpr = 2):
    # Stable pairwise tournament. Store winners in original key order.
    x = L.convert_layout(x, L.BlockedLayout([1, 32], [32, 1], [4, WG], [0, 1]))
    even, odd = L.split(L.reshape(x, (128, 8 * WG, 2, 2)))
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
    # Two 2-bit indices per quartet. Same-pair winners encode (0,1) or (2,3).
    mixed = L.where(ab, 0, 1) | L.where(cd, 8, 12)
    return (
        L.where(left, a, L.where(right, c, hi)),
        L.where(left, b, L.where(right, d, hj)),
        L.where(left, 4, L.where(right, 14, mixed)),
    )


@gluon.jit
def _pack_e4m3(l, r, WG: L.constexpr):
    # Each group of 32 keys contributes four P words and one metadata word.
    pairs = L.inline_asm_elementwise(
        "{ .reg .b16 p; cvt.rn.satfinite.e4m3x2.f32 p, $2, $1; cvt.u32.u16 $0, p; }",
        constraints="=r,f,f",
        args=[l * 256.0, r * 256.0],
        dtype=L.int32,
        is_pure=True,
        pack=1,
    )
    x, y = L.split(L.reshape(pairs, (128, 4 * WG, 2)))
    words = x | (y << 16)
    return words


@gluon.jit
def _pack(l, r, meta, BF16: L.constexpr, WG: L.constexpr = 2):
    m, n = L.split(L.reshape(meta, (128, 4 * WG, 2)))
    u, v = L.split(L.reshape(m | (n << 4), (128, 2 * WG, 2)))
    g, h = L.split(L.reshape(u | (v << 8), (128, WG, 2)))
    e = g | (h << 16)
    if BF16:
        # Sparse BF16 uses one K32 instruction per warp group. Each uses eight words of
        # compressed P and a two-column metadata slot (second word unused).
        a = l.to(L.bfloat16).to(L.uint16, bitcast=True).to(L.int32)
        b = r.to(L.bfloat16).to(L.uint16, bitcast=True).to(L.int32)
        words = a | (b << 16)
        # Each 16-lane group shares the low and high selector halves across
        # rows i and i^8. Remap before writing into the metadata slots.
        E: L.constexpr = L.BlockedLayout([1, 1], [32, 1], [4, WG], [0, 1])
        own = L.convert_layout(e, E)
        peer = L.inline_asm_elementwise(
            "shfl.sync.bfly.b32 $0, $1, 8, 31, 0xffffffff;",
            constraints="=r,r",
            args=[own],
            dtype=L.int32,
            is_pure=True,
            pack=1,
        )
        row = L.arange(0, 128, layout=L.SliceLayout(1, E))
        sel = L.where(
            (row[:, None] & 8) == 0,
            (own & 65535) | (peer << 16),
            ((peer >> 16) & 65535) | (own & -65536),
        )
        selectors = L.reshape(L.join(sel, L.zeros_like(sel)), (128, 2 * WG))
        return words, selectors
    else:
        return _pack_e4m3(l, r, WG), e


@gluon.jit
def _tile_ptrs(
    K,
    V,
    Idx,
    NewK,
    NewV,
    t,
    dim,
    h,
    base,
    length,
    end,
    first,
    KB: L.constexpr,
    VB: L.constexpr,
    NK: L.constexpr,
    D: L.constexpr,
    PREFILL: L.constexpr,
):
    # Idx holds physical token slots, including for page sizes greater than one.
    ids = L.load(Idx + base + t, t < L.minimum(length, end), 0).to(L.int64)
    pk = K + ids[:, None] * KB + h * D + dim[None, :]
    pv = V + ids[:, None] * VB + h * D + dim[None, :]
    if PREFILL:
        offset = ((first + t[:, None] - length).to(L.int64) * NK + h) * D + dim[None, :]
        pk = L.where(t[:, None] < length, pk, NewK + offset)
        pv = L.where(t[:, None] < length, pv, NewV + offset)
    return pk, pv


def can_async_copy(k, v):
    # Gluon only emits vector cp.async for sufficiently aligned global loads.
    return all(t.data_ptr() % 16 == 0 and t.stride(-3) % 16 == 0 for t in (k, v))


@gluon.jit
def _copy(dst, ptr, mask, ASYNC: L.constexpr):
    if ASYNC:
        bw.async_copy.async_copy_global_to_shared(dst, ptr, mask=mask)
        bw.async_copy.commit_group()
    else:
        dst.store(L.load(ptr, mask, 0.0))


@gluon.jit
def _wait(ASYNC: L.constexpr, QK: L.constexpr):
    if ASYNC:
        bw.async_copy.wait_group(1)
    else:
        L.barrier()
    if QK or not ASYNC:
        bw.fence_async_shared()


@SparseKernel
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
    ASYNC: L.constexpr = True,
    BATCH_DECODE: L.constexpr = False,
    WIDE: L.constexpr = False,
):
    # One warp group processes 32 columns, with one thread per row.
    L.static_assert(not WIDE or (BATCH_DECODE and not PREFILL))
    WG: L.constexpr = 4 if WIDE else 2
    T: L.constexpr = 32 * WG
    NW: L.constexpr = 4 * WG
    M: L.constexpr = L.BlockedLayout([1, 32], [32, 1], [4, WG], [0, 1])
    DT: L.constexpr = K.dtype.element_ty
    BF16: L.constexpr = DT == L.bfloat16
    WIDTH: L.constexpr = 16 if BF16 else 8
    MW: L.constexpr = 2 * WG if BF16 else WG
    PW: L.constexpr = 8 * WG if BF16 else 4 * WG
    PSCALE: L.constexpr = 1.0 if BF16 else 256.0
    TQ: L.constexpr = L.NVMMASharedLayout(128, WIDTH)
    TV: L.constexpr = L.NVMMASharedLayout(128, WIDTH)
    TS: L.constexpr = bw.TensorMemoryLayout((128, T), 1)
    TP: L.constexpr = bw.TensorMemoryLayout((128, PW * 2), 1)
    TO: L.constexpr = bw.TensorMemoryLayout((128, 256), 1)
    LS: L.constexpr = bw.get_tmem_reg_layout(L.float32, [128, T], TS, NW)
    LP: L.constexpr = bw.get_tmem_reg_layout(
        L.int32, [128, PW], bw.TensorMemoryLayout((128, PW), 1), NW
    )
    LE: L.constexpr = bw.get_tmem_reg_layout(
        L.int32, [128, MW], bw.TensorMemoryLayout((128, MW), 1), NW
    )
    LO: L.constexpr = bw.get_tmem_reg_layout(L.float32, [128, 256], TO, NW)
    R: L.constexpr = L.SliceLayout(1, M)
    X: L.constexpr = L.BlockedLayout([1, 8 if BF16 else 16], [2, 16], [NW, 1], [1, 0])
    b = L.program_id(0)
    head = L.program_id(1)
    h = head // G if PREFILL else head
    s = L.program_id(2)
    # Schedule the longest causal blocks first to reduce the tail of the grid.
    if PREFILL:
        s = L.num_programs(2) - 1 - s
    base = L.load(Ptr + b)
    length = L.load(Ptr + b + 1) - base
    if PREFILL:
        first = L.load(Qptr + b)
        qlen = L.load(Qptr + b + 1) - first
        start = 0
        end = L.where(s * 128 < qlen, length + L.minimum(qlen, s * 128 + 128), 0)
    else:
        first = 0
        if Splits is None:
            # Small-batch split mode only uses 64-key tiles.
            part = L.cdiv(length, S * 64) * 64
        else:
            part = L.cdiv(L.cdiv(length, L.load(Splits + b)), 32) * 32
        start = s * part
        end = L.minimum(length, start + part)
    if start < end:
        row = L.arange(0, 128, layout=L.SliceLayout(1, X))
        dim = L.arange(0, D, layout=L.SliceLayout(0, X))
        if PREFILL:
            qr = s * 128 + row
            q = L.load(
                Q + (first + qr[:, None]) * QB + head * QH + dim[None, :],
                qr[:, None] < qlen,
                0.0,
            ).to(DT)
        else:
            q = L.load(
                Q + b * QB + (h * G + row[:, None]) * QH + dim[None, :],
                row[:, None] < G,
                0.0,
            ).to(DT)
        bar = bw.mbarrier.allocate_mbarrier()
        bw.mbarrier.init(bar, count=1)
        qa = L.allocate_shared_memory(DT, [128, 256], TQ, q)
        st = bw.allocate_tensor_memory(L.float32, [128, T], TS)
        ot = bw.allocate_tensor_memory(L.float32, [128, 256], TO)
        mx = L.full((128,), -float("inf"), L.float32, layout=R)
        if BATCH_DECODE:
            # Each warp owns a stripe of each row. Carry its denominator
            # fragments locally and combine only once after the final KV tile.
            DR: L.constexpr = L.BlockedLayout(
                [1, 1, 8], [32, 1, 1], [4, WG, 1], [0, 2, 1]
            )
            PD: L.constexpr = L.SliceLayout(2, DR)
            partial_den = L.full((128, WG), 0.0, L.float32, layout=PD)
        else:
            den = L.full((128,), 0.0, L.float32, layout=R)
        O: L.constexpr = L.BlockedLayout([1, 256 // WG], [32, 1], [4, WG], [0, 1])
        if not WIDE:
            acc = L.full((128, D), 0.0, L.float32, layout=O)
        km = L.allocate_shared_memory(DT, [T, 256], TQ)
        vb = L.allocate_shared_memory(DT, [T, 256], TV)
        col = L.arange(0, T, layout=L.SliceLayout(1, X))
        t0 = start + col
        # Keep two cp.async groups outstanding, K then V. Refill each buffer
        # only after the MMA that reads it has signalled its mbarrier.
        pk0, pv0 = _tile_ptrs(
            K,
            V,
            Idx,
            NewK,
            NewV,
            t0,
            dim,
            h,
            base,
            length,
            end,
            first,
            KB,
            VB,
            NH // G,
            D,
            PREFILL,
        )
        _copy(km, pk0, t0[:, None] < end, ASYNC)
        _copy(vb, pv0, t0[:, None] < end, ASYNC)
        for pos in range(start, end, T):
            nxt_t = pos + col + T
            pk, pv = _tile_ptrs(
                K,
                V,
                Idx,
                NewK,
                NewV,
                nxt_t,
                dim,
                h,
                base,
                length,
                end,
                first,
                KB,
                VB,
                NH // G,
                D,
                PREFILL,
            )
            kb = km.permute((1, 0))
            _wait(ASYNC, True)
            bw.tcgen05_mma(qa, kb, st, use_acc=False, mbarriers=[bar])
            bw.mbarrier.wait(bar, 0, deps=[qa, kb])
            _copy(km, pk, nxt_t[:, None] < end, ASYNC)
            raw = L.convert_layout(st.load(LS), M)
            cols = pos + L.arange(0, T, layout=L.SliceLayout(0, M))
            if BATCH_DECODE:
                # Only the last tile of a split can be partial.
                score = raw * scale
                if pos + T > end:
                    score = L.where(cols[None, :] < end, score, -float("inf"))
            else:
                score = L.where(cols[None, :] < end, raw * scale, -float("inf"))
            if PREFILL:
                limit = length + s * 128 + L.arange(0, 128, layout=R)
                score = L.where(
                    cols[None, :] <= limit[:, None],
                    score,
                    -float("inf"),
                )
            l, r, meta = _top2(score, WG)
            if WIDE:
                # Top-2 always retains the maximum. Reduce scores independently
                # of the tournament to shorten the softmax dependency chain.
                nxt = L.maximum(mx, L.convert_layout(L.max(score, 1), R))
            else:
                nxt = L.maximum(mx, L.convert_layout(L.max(L.maximum(l, r), 1), R))
            corr = L.exp(mx - nxt)
            F: L.constexpr = L.BlockedLayout([1, 8], [32, 1], [4, WG], [0, 1])
            l = L.convert_layout(l, F)
            r = L.convert_layout(r, F)
            meta = L.convert_layout(meta, F)
            shift = L.convert_layout(nxt, L.SliceLayout(1, F))
            p = L.exp(l - shift[:, None])
            u = L.exp(r - shift[:, None])
            if BATCH_DECODE:
                local = L.sum(L.convert_layout(L.reshape(p + u, (128, WG, 8)), DR), 2)
                partial_den = (
                    partial_den * L.convert_layout(corr, L.SliceLayout(1, PD))[:, None]
                    + local
                )
            else:
                den = den * corr + L.convert_layout(L.sum(p + u, 1), R)
            words, e = _pack(p, u, meta, BF16, WG)
            if WIDE:
                # O stays in TMEM across tiles. The previous PV wait makes it
                # safe to rescale before issuing this tile's accumulating MMA.
                if pos > start:
                    ot.store(
                        ot.load(LO)
                        * L.convert_layout(corr, L.SliceLayout(1, LO))[:, None]
                    )
            pt = bw.allocate_tensor_memory(L.int32, [128, PW * 2], TP)
            # Sparse lowering consumes PW columns for P followed by MW for metadata.
            pt.slice(0, PW).store(L.convert_layout(words, LP))
            pt.slice(PW, MW).store(L.convert_layout(e, LE))
            pa = pt._reinterpret(DT, [128, T], TS)
            _wait(ASYNC, False)
            bw.tcgen05_mma(
                pa, vb, ot, use_acc=(pos > start) if WIDE else False, mbarriers=[bar]
            )
            bw.mbarrier.wait(bar, 1, deps=[vb])
            _copy(vb, pv, nxt_t[:, None] < end, ASYNC)
            if not WIDE:
                val = ot.load(LO)
                acc = acc * L.convert_layout(corr, L.SliceLayout(1, O))[
                    :, None
                ] + L.convert_layout(val, O)
            mx = nxt
        # Drain the two masked lookahead copies before releasing shared memory.
        if ASYNC:
            bw.async_copy.wait_group(0)
        bw.mbarrier.invalidate(bar)
        if BATCH_DECODE:
            den = L.convert_layout(L.sum(partial_den, 1), L.SliceLayout(1, O))
        else:
            den = L.convert_layout(den, L.SliceLayout(1, O))
        if WIDE:
            acc = L.convert_layout(ot.load(LO), O)
        mx = L.convert_layout(mx, L.SliceLayout(1, O))
        i = L.arange(0, 128, layout=L.SliceLayout(1, O))
        j = L.arange(0, D, layout=L.SliceLayout(0, O))
        if PREFILL:
            dest = ((first + s * 128 + i).to(L.int64) * NH + head) * D
            L.store(
                Out + dest[:, None] + j[None, :],
                acc * (vs / PSCALE) / den[:, None],
                (s * 128 + i[:, None]) < qlen,
            )
        else:
            off = (b.to(L.int64) * NH + h * G + i) * S + s
            L.store(
                Out + off[:, None] * D + j[None, :],
                acc / (PSCALE * den[:, None]),
                i[:, None] < G,
            )
            L.store(Lse + off, mx + L.log(den), i < G)


def stage(q, k, v, ptr, idx, out, lse, splits, scale, *, balanced=False, wide=False):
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
        ASYNC=can_async_copy(k, v),
        BATCH_DECODE=balanced or wide,
        WIDE=wide,
        num_warps=16 if wide else 8,
        num_stages=1,
        maxnreg=128 if wide else (255 if k.element_size() == 2 else 248),
    )
