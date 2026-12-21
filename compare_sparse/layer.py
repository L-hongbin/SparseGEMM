"""Input BF16 Q, KV already written to E4M3 or BF16 pages by the SGLang cache writer."""

import sys, torch
from fa4_sparse.compare_tritonm import times, fp8
from tritonm import backend as tr
from fa4_sparse.paged import paged

from tritonm.test import inputs


def measure(pre, b, n, s, dtype=fp8):
    P = 128
    assert n % P == 0
    m = n if pre else 1
    table = torch.randperm(b * (n // P), device="cuda", dtype=torch.int32).view(b, -1)
    idx = (
        table[:, :, None] * P + torch.arange(P, device="cuda", dtype=torch.int32)
    ).flatten()
    cu = torch.arange(b + 1, device="cuda", dtype=torch.int32) * m
    lengths = torch.full((b,), n, device="cuda", dtype=torch.int32)
    args = list(inputs([n] * b, [s] * b, s, kv_dtype=dtype))
    _, k, v = args[:3]
    q = torch.randn(b * m, 24, 256, device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(q)
    kb, vb = [x.view(-1, P, 4, 256) for x in (k, v)]

    def logical(x):
        return x.view(torch.uint8).index_select(0, idx).view(dtype).view(b, n, 4, 256)

    kk, vv = logical(k), logical(v)
    if pre:
        args = (
            q,
            kk.flatten(0, 1).bfloat16(),
            vv.flatten(0, 1).bfloat16(),
            out,
            k,
            v,
            cu,
            cu * 0,
            idx,
            None,
            True,
            None,
            m,
            1.0,
            1.0,
            1 / 16,
        )
    else:
        args[0], args[3], args[5] = q, out, idx
        args[-2:] = [1.0, 1.0]

    def cuda():
        return paged(q, kb, vb, table, lengths, cu, m, out=out)

    def sparse_triton():
        if pre:
            tr.extend_attention_fwd(*args, page_size=P)
        else:
            tr.decode_attention_fwd(*args, page_size=P)
        return out

    before = tr.calls + tr.prefills
    y = cuda().float()
    z = sparse_triton().float()
    assert tr.calls + tr.prefills == before + 1
    err = ((y - z).norm() / y.norm()).item()
    assert err < (0.012 if dtype == torch.bfloat16 else 0.06), err
    funcs = [sparse_triton, cuda]
    gt, gc = times(funcs, 4 if n >= 4096 else 10)
    et, ec = times(funcs, 1, True)
    print(
        "prefill" if pre else "decode",
        b,
        n,
        s,
        *[round(x, 3) for x in [et, ec, gt, gc, gt / gc]],
        round(err, 6),
        sep=",",
        flush=True
    )


if __name__ == "__main__":
    dtype = torch.bfloat16 if "--bf16" in sys.argv else fp8
    torch.manual_seed(42)
    assert tr.TILE == 128
    with torch.cuda.stream(torch.cuda.Stream()):
        print(
            "phase,batch,n,splits_triton,tritonm_eager_us,fa4_sparse_eager_us,tritonm_graph_us,fa4_sparse_graph_us,tritonm_over_fa4_graph,rel_l2",
            flush=True,
        )
        for n in [256, 1024, 2048, 4096, 8192]:
            measure(True, 1, n, 1, dtype)
        for b, n, s in [
            (1, 1024, 16),
            (1, 4096, 32),
            (1, 16384, 64),
            (1, 65536, 128),
            (8, 1024, 16),
            (8, 4096, 8),
            (16, 4096, 8),
            (64, 4096, 4),
        ]:
            measure(False, b, n, s, dtype)
