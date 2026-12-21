"""Fused 2:4 selection, TMEM metadata packing and SM100 sparse P @ V."""

import cutlass
from cutlass import cute, Int32, Float32, const_expr
from cutlass._mlir.dialects import llvm
from flash_attn.cute import mma_sm100_desc as desc
from flash_attn.cute.blackwell_helpers import _tcgen05_mma_kind, i64_to_i32x2


@cute.jit
def compress(scores):
    # One thread owns 128 keys for a fixed query. Order retained values by
    # key index (not score) so the low two bits always encode the first.
    assert cute.size(scores) == 128
    packed = cute.make_rmem_tensor(64, Float32)
    meta = cute.make_rmem_tensor(4, Int32)
    for j in cutlass.range_constexpr(4):
        word = Int32(0)
        for i in cutlass.range_constexpr(8):
            g = 8 * j + i
            a, b, c, d = (
                scores[4 * g],
                scores[4 * g + 1],
                scores[4 * g + 2],
                scores[4 * g + 3],
            )
            x, y = cute.arch.fmax(a, b), cute.arch.fmax(c, d)
            left = -cute.arch.fmax(-a, -b) >= y
            right = -cute.arch.fmax(-c, -d) > x
            packed[2 * g] = a if left else (c if right else x)
            packed[2 * g + 1] = b if left else (d if right else y)
            # Build each selector directly in its destination nibble.
            # The mixed-pair choices encode (0,2), (1,2), (0,3), (1,3).
            shift = 4 * i
            m0 = Int32(9 << shift) if b > a else Int32(8 << shift)
            m1 = Int32(4 << shift) if d > c else Int32(0)
            mixed = m0 | m1
            nibble = (
                Int32(4 << shift) if left else (Int32(14 << shift) if right else mixed)
            )
            word = word | nibble
        meta[j] = word
    return packed, meta


@cute.jit
def write_meta(words, meta, width: cutlass.Constexpr):
    # Use the unoccupied upper half of the original P tile. Each metadata
    # address points to two 32-bit TMEM columns, with selector zero.
    bits = cute.make_tensor(cute.recast_ptr(words.iterator, dtype=Int32), words.layout)
    if const_expr(width == 16):
        # Lower 8 lanes take own.low and peer.low, upper 8 take
        # peer.high and own.high. PRMT indices run from LSB to MSB.
        sel = Int32(0x5410) if (cute.arch.lane_idx() & 8) == 0 else Int32(0x3276)
        for i in cutlass.range_constexpr(4):
            own = meta[i]
            peer = cute.arch.shuffle_sync_bfly(own, offset=8)
            bits[32 + 2 * i] = Int32(cute.arch.prmt(own, peer, sel))
            bits[33 + 2 * i] = Int32(0)
    else:
        for i in cutlass.range_constexpr(4):
            bits[16 + i] = meta[i]


@cute.jit
def sparse_pv(
    op,
    acc_tmem_addr,
    tCrA,
    tCrB,
    sA,
    sB,
    mbar_ptr=None,
    mbar_phase=None,
    split_arrive=None,
    zero_init=False,
    cta_group=1,
):
    # FA4 supplies the normal V descriptor layout. A sparse instruction
    # consumes two dense K steps of V and one packed K step of P.
    assert mbar_ptr is None
    idesc = const_expr(desc.mma_op_to_idesc(op) | 4)
    kind = _tcgen05_mma_kind(op)
    base = const_expr(
        desc.make_smem_desc_base(
            cute.recast_layout(128, op.b_dtype.width, sB.layout[0]),
            sB.iterator.type.swizzle_type,
            desc.Major.MN,
        )
    )
    lo, hi = i64_to_i32x2(base)
    start = Int32(
        const_expr(lo) | desc.make_smem_desc_start_addr(sB[None, None, 0].iterator)
    )
    addr = tCrA[None, None, 0].iterator.toint()
    steps = const_expr(cute.size(tCrA.shape[2]) // 2)
    offset_b = [
        cute.crd2idx((0, 0, k), tCrB.layout) for k in range(cute.size(tCrB.shape[2]))
    ]
    llvm.inline_asm(
        None,
        [
            Int32(cute.arch.make_warp_uniform(addr)).ir_value(),
            Int32(cute.arch.make_warp_uniform(start)).ir_value(),
            Int32(not zero_init).ir_value(),
            Int32(cute.arch.make_warp_uniform(acc_tmem_addr)).ir_value(),
        ],
        "{\n.reg .pred issue,acc;\n.reg .b32 low,high,ins,am,em;\n.reg .b64 bv;\n"
        "elect.sync _|issue, -1;\nsetp.ne.b32 acc,$2,0;\n"
        f"mov.b32 ins,{hex(idesc)};\nmov.b32 high,{hex(hi)};\n"
        + "".join(
            f"add.u32 low,$1,{hex(offset_b[2*i])};\nmov.b64 bv,{{low,high}};\n"
            f"add.u32 am,$0,{i*8};\nadd.u32 em,$0,{steps*8+2*i};\n"
            f"@issue tcgen05.mma.sp.cta_group::{cta_group}.kind::{kind} [$3], [am], bv, [em], ins, {'acc' if i==0 else '1'};\n"
            for i in range(steps)
        )
        + "}\n",
        "r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
