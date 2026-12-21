"""Input BF16 Q, KV already written to E4M3 pages by the SGLang cache writer."""

import sys, torch
from .compare_tritonm import adapters, times, fp8
from .paged import paged
from .online import attention
from tritonm.test import inputs


def measure(pre, b, n, s):
    P = 128
    assert n % P == 0
    m = n if pre else 1
    table = torch.randperm(b * (n // P), device="cuda", dtype=torch.int32).view(b, -1)
    idx = (
        table[:, :, None] * P + torch.arange(P, device="cuda", dtype=torch.int32)
    ).flatten()
    cu = torch.arange(b + 1, device="cuda", dtype=torch.int32) * m
    lengths = torch.full((b,), n, device="cuda", dtype=torch.int32)
    args = list(inputs([n] * b, [s] * b, s))
    _, k, v = args[:3]
    q = torch.randn(b * m, 24, 256, device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(q)
    kb, vb = [x.view(-1, P, 4, 256) for x in (k, v)]

    def logical(x):
        return x.view(torch.uint8).index_select(0, idx).view(fp8).view(b, n, 4, 256)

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

    def old():
        adapters[int(pre)](*args)
        return out

    def new():
        return paged(q, kb, vb, table, lengths, cu, m, out=out)

    def optional():
        return paged(q, kb, vb, table, lengths, cu, m, out=out, split=True)

    ref = (
        attention(q.view(b, m, 24, 256).to(fp8), kk, vv, causal=True)[0]
        .view_as(out)
        .float()
    )
    fns = [new, optional]
    errors = []
    for f in [old] + fns:
        err = ((f().float() - ref).norm() / ref.norm()).item()
        print("check", f.__name__, b, n, err, file=sys.stderr)
        assert err < (0.05 if f is optional else 0.005)
        errors.append(err)
    g = times(fns, 4 if n >= 4096 else 10)
    eager = times([old] + fns, 1, True)
    print(
        "prefill" if pre else "decode",
        b,
        n,
        *[round(v, 3) for v in (eager + g)],
        max(errors[:2]),
        errors[-1],
        sep=",",
        flush=True
    )


if __name__ == "__main__":
    torch.manual_seed(42)
    with torch.cuda.stream(torch.cuda.Stream()):
        print(
            "phase,batch,n,old_eager_us,paged_eager_us,optional_eager_us,paged_graph_us,optional_graph_us,paged_err,optional_err",
            flush=True,
        )
        for n in (256, 1024, 2048, 4096, 8192):
            measure(True, 1, n, 1)
        for b, n, s in [
            (1, 4096, 32),
            (1, 16384, 64),
            (1, 65536, 128),
            (16, 4096, 8),
            (64, 4096, 4),
        ]:
            measure(False, b, n, s)
