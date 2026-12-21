"""Fused SwiGLU, stable top-two selection, quantization and SM100 packing."""

import torch
import triton
import triton.language as tl
from .native import K, N


@triton.jit
def _pick(x):
    even, odd = tl.split(tl.reshape(x, (x.shape[0] // 4, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    ab = (a >= b).to(tl.int32)
    ac = (a >= c).to(tl.int32)
    ad = (a >= d).to(tl.int32)
    bc = (b >= c).to(tl.int32)
    bd = (b >= d).to(tl.int32)
    cd = (c >= d).to(tl.int32)
    ka = ab + ac + ad >= 2
    kb = 1 - ab + bc + bd >= 2
    kc = 2 - ac - bc + cd >= 2
    kd = 3 - ad - bd - cd >= 2
    idx0 = tl.where(ka, 0, tl.where(kb, 1, 2))
    idx1 = tl.where(kd, 3, tl.where(kc, 2, 1))
    return ka, kb, kc, kd, idx0 | (idx1 << 2)


@triton.jit
def _select(x, ka, kb, kc, kd):
    even, odd = tl.split(tl.reshape(x, (x.shape[0] // 4, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    v0 = tl.where(ka, a, tl.where(kb, b, c))
    v1 = tl.where(kd, d, tl.where(kc, c, b))
    return tl.reshape(tl.join(v0, v1), (x.shape[0] // 2,))


@triton.jit
def _nv_pair(a, b):
    return tl.inline_asm_elementwise(
        "{ .reg .b8 v; cvt.rn.satfinite.e2m1x2.f32 v, $2, $1; mov.b32 $0, {v, v, v, v}; }",
        constraints="=r,f,f",
        args=[a, b],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)


@triton.jit
def _sf_idx(r, c, WIDTH: tl.constexpr):
    return (
        (r // 128) * (WIDTH * 128)
        + (c // 4) * 512
        + (r % 32) * 16
        + ((r // 32) % 4) * 4
        + c % 4
    )


@triton.jit
def _fused(
    X, A, E, SA, Global, M, MP, K: tl.constexpr, BITS: tl.constexpr, B: tl.constexpr
):
    r = tl.program_id(0)
    t = tl.program_id(1)
    j = t * B + tl.arange(0, B)
    g = tl.load(X + r * (K * 2) + j, r < M, 0.0).to(tl.float32)
    u = tl.load(X + r * (K * 2) + j + K, r < M, 0.0).to(tl.float32)
    z = (g * tl.sigmoid(g) * u).to(tl.bfloat16).to(tl.float32)
    if BITS == 8:
        ka, kb, kc, kd, meta = _pick(tl.abs(z))
        v = _select(z, ka, kb, kc, kd)
        # One power-of-two scale per logical K128 as in SGLang DeepGEMM.
        # Sparse MXFP8 consumes it twice, once per K64.
        vmax = tl.max(tl.reshape(tl.abs(v), (B // 128, 64)), 1)
        sf = tl.maximum(vmax, 1.0e-10) * (1.0 / 448.0)
        exp = (sf.to(tl.int32, bitcast=True) + 0x7FFFFF) >> 23
        inv = ((254 - exp) << 23).to(tl.float32, bitcast=True)
        f8 = tl.reshape(tl.reshape(v, (B // 128, 64)) * inv[:, None], (B // 2,)).to(
            tl.float8e4nv
        )
        val = f8.to(tl.uint8, bitcast=True)
        si = t * (B // 128) + tl.arange(0, B // 128)
        tl.store(SA + _sf_idx(r, 2 * si, K // 64), exp)
        tl.store(SA + _sf_idx(r, 2 * si + 1, K // 64), exp)
    else:
        # SM100a NVFP4 keeps two adjacent pairs out of every four pairs.
        x, y = tl.split(tl.reshape(z, (B // 2, 2)))
        ka, kb, kc, kd, meta = _pick(x * x + y * y)
        left = _select(x, ka, kb, kc, kd)
        right = _select(y, ka, kb, kc, kd)
        mag = tl.maximum(tl.abs(left), tl.abs(right))
        vmax = tl.max(tl.reshape(mag, (B // 32, 8)), 1)
        glob = tl.load(Global)
        sf = tl.minimum(448.0, tl.maximum(vmax * glob * (1.0 / 6.0), 0.001953125)).to(
            tl.float8e4nv
        )
        inv = glob / sf.to(tl.float32)
        aa = tl.reshape(tl.reshape(left, (B // 32, 8)) * inv[:, None], (B // 4,))
        bb = tl.reshape(tl.reshape(right, (B // 32, 8)) * inv[:, None], (B // 4,))
        val = _nv_pair(aa, bb)
        si = t * (B // 32) + tl.arange(0, B // 32)
        tl.store(SA + _sf_idx(r, si, K // 32), sf.to(tl.uint8, bitcast=True))
    V: tl.constexpr = B * BITS // 16
    L: tl.constexpr = B * BITS // 64
    tl.store(A + r * (K * BITS // 16) + t * V + tl.arange(0, V), val)
    lo, hi = tl.split(tl.reshape(meta, (L, 2)))
    col = t * L + tl.arange(0, L)
    tl.store(E + (col // 16) * MP * 16 + r * 16 + col % 16, lo | (hi << 4))


def pack(x, bits, global_inv=None):
    m, n = x.shape
    if (
        n != K * 2
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or not 0 < m <= 65536
    ):
        raise ValueError("expected contiguous BF16 gate_up [1..65536,34816]")
    if bits not in (4, 8) or (
        bits == 4
        and (
            global_inv is None
            or global_inv.shape.numel() != 1
            or global_inv.device != x.device
            or global_inv.dtype != torch.float32
        )
    ):
        raise ValueError("invalid precision or NVFP4 input_scale_inv")
    mp = triton.cdiv(m, 128) * 128

    def buf(width):
        return torch.empty((mp, width), device=x.device, dtype=torch.uint8)

    a, e, s = (
        buf(K * bits // 16),
        buf(K * bits // 64),
        buf(K // (32 if bits == 4 else 64)),
    )
    _fused[(mp, K // 512)](x, a, e, s, global_inv, m, mp, K, bits, 512)
    return a, e, s


def swizzle(sf):
    n, k = sf.shape
    return (
        sf.reshape(n // 128, 4, 32, k // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(n, k)
    )


def unswizzle(sf):
    n, k = sf.shape
    return (
        sf.reshape(n // 128, k // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(n, k)
    )


def fp8_scales(sf):
    if sf.shape != (N, K // 512) or sf.dtype != torch.int32:
        raise ValueError(
            f"expected DeepGEMM UE8M0 [5120,34], got {sf.shape} {sf.dtype}"
        )
    return swizzle(sf.contiguous().view(torch.uint8).repeat_interleave(2, dim=1))


@triton.jit
def _decode4(code):
    mag = code & 7
    # E2M1 positives 0, .5, 1, 1.5, 2, 3, 4, 6.
    v = tl.where(
        mag < 5, mag * 0.5, tl.where(mag == 5, 3.0, tl.where(mag == 6, 4.0, 6.0))
    )
    return tl.where(code & 8 != 0, -v, v)


@triton.jit
def _repack(W, S, OUT, D, K: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0)
    t = tl.program_id(1)
    j = t * B + tl.arange(0, B)
    v = tl.load(W + r * (K // 2) + j).to(tl.int32)
    x = _decode4(v & 15)
    y = _decode4(v >> 4)
    c = t * (B // 8) + tl.arange(0, B // 8)
    old = tl.load(S + _sf_idx(r, c, K // 16)).to(tl.float32)
    # Preserve the larger group scale, re-encode the other group.
    merged = tl.max(tl.reshape(old, (B // 16, 2)), 1)
    inv = 1.0 / tl.maximum(merged, 0.001953125)
    ratio = tl.reshape(tl.reshape(old, (B // 16, 2)) * inv[:, None], (B // 8,))
    a = tl.reshape(tl.reshape(x, (B // 8, 8)) * ratio[:, None], (B,))
    b = tl.reshape(tl.reshape(y, (B // 8, 8)) * ratio[:, None], (B,))
    tl.store(OUT + r * (K // 2) + j, _nv_pair(a, b))
    i = t * (B // 16) + tl.arange(0, B // 16)
    tl.store(D + _sf_idx(r, i, K // 32), merged.to(tl.float8e4nv))


def fp4_weight(w, sf):
    if not (
        w.shape == (N, K // 2)
        and w.dtype == torch.uint8
        and sf.numel() == N * K // 16
        and sf.dtype == torch.float8_e4m3fn
        and sf.is_contiguous()
        and w.is_contiguous()
        and w.device == sf.device
    ):
        raise ValueError(
            f"unsupported NVFP4 weights {w.shape} {w.dtype}, {sf.shape} {sf.dtype}"
        )
    out = torch.empty_like(w)
    scales = sf.new_empty((N, K // 32))
    _repack[(N, K // 1024)](w, sf, out, scales, K, 512)
    return out, scales
