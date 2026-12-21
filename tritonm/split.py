"""Optional page-independent decode split policy for native GQA."""

import triton
import triton.language as tl


@triton.jit
def _combine(
    Partial,
    LSE,
    Ptr,
    Out,
    v_scale,
    OB: tl.constexpr,
    OH: tl.constexpr,
    NH: tl.constexpr,
    S: tl.constexpr,
    BLOCK: tl.constexpr,
):
    h = tl.program_id(0)
    b = h // NH
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    i = tl.arange(0, S)
    n = tl.load(Ptr + b + 1) - tl.load(Ptr + b)
    # Match the native kernel's 64-key tiling, skip unwritten launch slots.
    valid = i * (tl.cdiv(n, S * 64) * 64) < n
    if n > 0:
        l = tl.load(LSE + h * S + i, valid, -float("inf"))
        w = tl.exp(l - tl.max(l, 0))
        p = tl.load(
            Partial + ((h * S + i[:, None]) * 256 + d[None, :]), valid[:, None], 0.0
        )
        y = tl.sum(p.to(tl.float32) * w[:, None], 0) * (v_scale / tl.sum(w, 0))
    else:
        y = tl.full((BLOCK,), 0.0, tl.float32)
    tl.store(Out + b * OB + (h % NH) * OH + d, y)


def decode(stage, q, k, v, ptr, idx, out, partial, lse, scale, v_scale):
    b, h, d = q.shape
    # Keep parallelism for the longest request even when most of the
    # other requests are short. A graph replay can change every length.
    s = 32 if b == 1 else 16
    if partial.shape[2] != s:
        if partial.shape[2] > s:
            partial = partial.view(-1)[: b * h * s * d].view(b, h, s, d)
            lse = lse.view(-1)[: b * h * s].view(b, h, s)
        else:
            partial = partial.new_empty((b, h, s, d))
            lse = lse.new_empty((b, h, s))
    stage(q, k, v, ptr, idx, partial, lse, None, scale)
    _combine[(b * h, 4)](
        partial,
        lse,
        ptr,
        out,
        v_scale,
        out.stride(0),
        out.stride(1),
        h,
        s,
        64,
        num_warps=2,
    )
