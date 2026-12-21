"""SM100a: static sparse W @ dynamically quantized dense X.T -> BF16 row-major Y."""

import torch
import triton
import triton.language as tl
from mlp_sparse.pack import _sf_idx, _pick, _select, _nv_pair, swizzle, unswizzle
from .compile_gemm import kernel


@triton.jit
def _compress(W, A, E, M, Kbytes: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0)
    t = tl.program_id(1)
    x = tl.load(W + r * Kbytes + t * B + tl.arange(0, B))
    # One byte is a single FP8 or a pair of adjacent E2M1 weights.
    ka, kb, kc, kd, meta = _pick((x != 0).to(tl.int32))
    chosen = _select(x, ka, kb, kc, kd)
    tl.store(A + r * (Kbytes // 2) + t * (B // 2) + tl.arange(0, B // 2), chosen)
    lo, hi = tl.split(tl.reshape(meta, (B // 8, 2)))
    c = t * (B // 8) + tl.arange(0, B // 8)
    tl.store(E + (c // 16) * M * 16 + r * 16 + c % 16, lo | (hi << 4))


@triton.jit
def _dense(X, Bout, S, Inv, N, K: tl.constexpr, BITS: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0)
    t = tl.program_id(1)
    j = t * B + tl.arange(0, B)
    z = tl.load(X + r * K + j, r < N, 0.0).to(tl.float32)
    if BITS == 8:
        v = tl.reshape(z, (B // 128, 128))
        sf = tl.maximum(tl.max(tl.abs(v), 1), 1.0e-10) * (1.0 / 448.0)
        exp = (sf.to(tl.int32, bitcast=True) + 0x7FFFFF) >> 23
        inv = ((254 - exp) << 23).to(tl.float32, bitcast=True)
        q = tl.reshape(v * inv[:, None], (B,)).to(tl.float8e4nv)
        tl.store(Bout + r * K + j, q.to(tl.uint8, bitcast=True))
        c = t * (B // 128) + tl.arange(0, B // 128)
        tl.store(S + _sf_idx(r, 2 * c, K // 64), exp)
        tl.store(S + _sf_idx(r, 2 * c + 1, K // 64), exp)
    else:
        v = tl.reshape(z, (B // 32, 32))
        glob = tl.load(Inv)
        sf = tl.minimum(
            448.0, tl.maximum(tl.max(tl.abs(v), 1) * glob * (1.0 / 6.0), 0.001953125)
        ).to(tl.float8e4nv)
        inv = glob / sf.to(tl.float32)
        left, right = tl.split(tl.reshape(v * inv[:, None], (B // 2, 2)))
        tl.store(
            Bout + r * (K // 2) + t * (B // 2) + tl.arange(0, B // 2),
            _nv_pair(left, right),
        )
        c = t * (B // 32) + tl.arange(0, B // 32)
        tl.store(S + _sf_idx(r, c, K // 32), sf.to(tl.uint8, bitcast=True))


def pack(raw, sf, bits, alpha=None, inv=None):
    # sf is [out,k/64] UE8M0 bytes or [out,k/32] E4M3 bytes, unswizzled.
    kernel(bits)
    assert raw.is_contiguous() and raw.is_cuda and raw.dtype == torch.uint8
    m, kb = raw.shape
    assert sf.dtype == torch.uint8 and sf.shape == (m, kb // (64 if bits == 8 else 16))
    assert m % 128 == 0 and kb % 512 == 0 and bits in (4, 8)
    # Remove signed zeros so a zero-valued pair cannot displace a nonzero pair.
    mask = 127 if bits == 8 else 119
    raw = raw.masked_fill((raw & mask) == 0, 0)
    if not (raw.reshape(-1, 4).count_nonzero(dim=1) <= 2).all().item():
        raise RuntimeError("MLP weights do not satisfy the SM100 hardware mask")
    a = raw.new_empty(m, kb // 2)
    e = raw.new_empty(m, kb // 8)
    _compress[(m, kb // 512)](raw, a, e, m, kb, 512)
    return a, e, swizzle(sf), alpha, inv, bits


def prepare(layer, bits):
    w = layer.weight.data
    m, kb = w.shape
    if bits == 8:
        assert w.dtype == torch.float8_e4m3fn
        sf = layer.weight_scale_inv
        assert sf.shape == (m, kb // 512) and sf.dtype == torch.int32, (
            sf.shape,
            sf.dtype,
        )
        return pack(
            w.view(torch.uint8),
            sf.contiguous().view(torch.uint8).repeat_interleave(2, dim=1),
            bits,
        )
    assert w.dtype == torch.uint8 and layer.quant_method.quant_mode == "w4a4"
    s = unswizzle(
        layer.weight_scale_interleaved.contiguous().view(torch.uint8).view(m, -1)
    )
    if not torch.equal(s[:, ::2], s[:, 1::2]):
        raise RuntimeError("NVFP4 checkpoint requires shared scales for each 32 values")
    return pack(w, s[:, ::2].contiguous(), bits, layer.alpha, layer.input_scale_inv)


def quantize(x, bits, inv):
    n, k = x.shape
    np = triton.cdiv(n, 128) * 128
    b = torch.empty((np, k * bits // 8), device=x.device, dtype=torch.uint8)
    sb = b.new_empty(np, k // (64 if bits == 8 else 32))
    _dense[(np, k // 512)](x, b, sb, inv, n, k, bits, 512)
    return b, sb


def gemm(state, b, sb, n):
    a, e, sa, alpha, inv, bits = state
    m = a.shape[0]
    k = b.shape[1] * 8 // bits
    assert a.shape[1] == k * bits // 16 and m in (34816, 5120)
    props = torch.cuda.get_device_properties(a.device)
    out = torch.empty((len(b), m), device=a.device, dtype=torch.bfloat16)
    args = (
        m,
        len(b),
        k,
        props.multi_processor_count,
        a.device.index,
        a.data_ptr(),
        b.data_ptr(),
        e.data_ptr(),
        sa.data_ptr(),
        sb.data_ptr(),
        alpha.data_ptr() if alpha is not None else None,
        out.data_ptr(),
    )
    op = kernel(bits)
    stream = torch.cuda.current_stream().cuda_stream
    size = op(*args, None, stream)
    if size < 0:
        raise RuntimeError(f"Invalid sparse GEMM {size}")
    ws = a.new_empty(max(size, 1))
    status = op(*args, ws.data_ptr(), stream)
    if status:
        raise RuntimeError(f"Failed sparse GEMM {status}")
    return out[:n]


def project(x, state):
    assert x.dtype == torch.bfloat16 and x.is_contiguous() and x.is_cuda
    return gemm(state, *quantize(x, state[5], state[4]), len(x))
