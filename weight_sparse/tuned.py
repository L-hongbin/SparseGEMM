"""Optional SM100 decode experiments. Use the same packed weights as low.py."""

import torch
import triton
import triton.language as tl
from mlp_sparse.pack import _sf_idx, _nv_pair
from .compile_tuned import kernel
from .compile_acc import kernel as acc_kernel


@triton.jit
def _project_input(
    X,
    Bout,
    S,
    Inv,
    N,
    MP,
    K: tl.constexpr,
    BITS: tl.constexpr,
    B: tl.constexpr,
    SPLITS: tl.constexpr,
    FUSE: tl.constexpr,
):
    r = tl.program_id(0)
    t = tl.program_id(1)
    j = t * B + tl.arange(0, B)
    split = tl.program_id(2)
    if FUSE:
        g = tl.load(X + r * (K * SPLITS * 2) + split * K + j, r < N, 0.0).to(tl.float32)
        u = tl.load(
            X + r * (K * SPLITS * 2) + K * SPLITS + split * K + j, r < N, 0.0
        ).to(tl.float32)
        z = (g * tl.sigmoid(g) * u).to(tl.bfloat16).to(tl.float32)
    else:
        z = tl.load(X + r * (K * SPLITS) + split * K + j, r < N, 0.0).to(tl.float32)
    Bout = Bout + split * MP * (K * BITS // 8)
    S = S + split * 128 * (K // (64 if BITS == 8 else 32))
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


@triton.jit
def _reduce(S, Y, N: tl.constexpr, L: tl.constexpr, B: tl.constexpr):
    j = tl.program_id(0) * B + tl.arange(0, B)
    acc = tl.load(S + j).to(tl.float32)
    for i in tl.static_range(1, L):
        acc += tl.load(S + i * N + j).to(tl.float32)
    tl.store(Y + j, acc)


def prepare(state, splits):
    a, e, sa, alpha, inv, bits = state
    m = len(a)
    k = a.shape[1] * 16 // bits
    assert splits in (1, 2, 4) and k % (splits * 256) == 0
    if splits != 1:
        a = a.view(m, splits, -1).transpose(0, 1).contiguous()
        sa = sa.view(m // 128, splits, -1).transpose(0, 1).contiguous()
    return a, e, sa, alpha, inv, bits, m, k, splits


def project(x, state, fuse=False, full=False, block=512, fp32=False):
    a, e, sa, alpha, inv, bits, m, total, l = state
    assert (
        x.is_contiguous() and x.shape[1] == (2 if fuse else 1) * total and len(x) <= 128
    )
    k = total // l
    n = len(x)
    mp = 128 if full else (n + 15) // 16 * 16
    b = a.new_empty((l, mp, k * bits // 8))
    sb = a.new_empty((l, 128, k // (64 if bits == 8 else 32)))
    if k % block:
        block = 256
    _project_input[(mp, k // block, l)](x, b, sb, inv, n, mp, k, bits, block, l, fuse)
    out = x.new_empty((l, mp, m), dtype=torch.float32 if fp32 else torch.bfloat16)
    args = (
        m,
        mp,
        k,
        l,
        torch.cuda.get_device_properties(x.device).multi_processor_count,
        a.device.index,
        a.data_ptr(),
        b.data_ptr(),
        e.data_ptr(),
        sa.data_ptr(),
        sb.data_ptr(),
        alpha.data_ptr() if alpha is not None else None,
        out.data_ptr(),
    )
    op = (acc_kernel if fp32 else kernel)(bits, 128)
    stream = torch.cuda.current_stream().cuda_stream
    size = op(*args, None, stream)
    if size < 0:
        raise RuntimeError(f"Invalid tuned sparse GEMM {size}")
    ws = a.new_empty(max(size, 1))
    status = op(*args, ws.data_ptr(), stream)
    if status:
        raise RuntimeError(f"Failed tuned sparse GEMM {status}")
    if l == 1:
        return out[0, :n]
    y = x.new_empty((mp, m))
    _reduce[(y.numel() // 1024,)](out, y, y.numel(), l, 1024)
    return y[:n]
