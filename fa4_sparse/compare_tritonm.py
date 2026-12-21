"""Same logical inputs, isolated CUDA graph time and eager paged adapter time."""

import statistics, time
import torch
from flash_attn.cute.interface import flash_attn_func
from .online import attention
from .sglang_adapter import wrap
from tritonm import backend as tr
from tritonm.test import inputs

fp8 = torch.float8_e4m3fn
adapters = [wrap(tr.dense, False), wrap(tr.dense_extend, True)]


def graph(fn):
    for _ in range(3):
        fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        result = fn()
    g.replay()
    return g, result


def times(fns, reps, eager=False):
    if not eager:
        captures = [graph(f) for f in fns]
        fns = [g.replay for g, out in captures]
    for f in fns:
        f()
    torch.cuda.synchronize()
    t = [[] for _ in fns]
    for r in range(14):
        for j in range(len(fns)):
            i = (r + j) % len(fns)
            if eager:
                a = time.perf_counter()
                for _ in range(reps):
                    fns[i]()
                torch.cuda.synchronize()
                dt = (time.perf_counter() - a) * 1e6
            else:
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                a.record()
                for _ in range(reps):
                    fns[i]()
                b.record()
                b.synchronize()
                dt = a.elapsed_time(b) * 1000
            t[i].append(dt / reps)
    return [statistics.median(a[2:]) for a in t]


def measure(pre, b, n, s):
    if pre:
        q, k, v = [
            torch.randn(n, h, 256, device="cuda", dtype=torch.bfloat16)
            for h in (24, 4, 4)
        ]
        ptr = torch.tensor([0, n], device="cuda", dtype=torch.int32)
        kb, vb = k.to(fp8), v.to(fp8)
        o = torch.empty_like(q)
        args = (
            q,
            k,
            v,
            o,
            kb,
            vb,
            ptr,
            ptr * 0,
            torch.arange(n, device="cuda", dtype=torch.int32),
            None,
            True,
            None,
            n,
            1.0,
            1.0,
            1 / 16,
        )
        dense, native = tr.dense_extend, tr.extend_attention_fwd
        qq, kk, vv = q.to(fp8)[None], kb[None], vb[None]
    else:
        args = inputs([n] * b, [s] * b, s)[:-2] + (1.0, 1.0)
        q, k, v, o, ptr, idx = args[:6]
        ids = idx.long()

        def gather():
            return tuple(
                x.view(torch.uint8).index_select(0, ids).view(fp8).view(b, n, 4, 256)
                for x in (k, v)
            )

        kk, vv = gather()
        qq = q.to(fp8)[:, None]
        dense, native = tr.dense, tr.decode_attention_fwd

    def stock():
        return flash_attn_func(qq, kk, vv, causal=True, pack_gqa=False, num_splits=1)[0]

    def sparse():
        return attention(qq, kk, vv, causal=True)[0]

    def prepared():
        if pre:
            aq, ak, av = (x.to(fp8)[None] for x in (q, k, v))
        else:
            aq = q.to(fp8)[:, None]
            ak, av = gather()
        return attention(aq, ak, av, causal=True)[0]

    def opt():
        native(*args)
        return o

    def bridge():
        adapters[int(pre)](*args)
        return o

    def baseline():
        dense(*args)
        return o

    y = sparse().float().reshape_as(o)
    torch.testing.assert_close(prepared().float().reshape_as(o), y, atol=0, rtol=0)
    z = opt().float()
    err = ((y - z).norm() / y.norm()).item()
    bridge_err = ((bridge().float() - y).norm() / y.norm()).item()
    assert err < 0.06 and bridge_err < 0.01, (err, bridge_err)
    reps = 3 if pre and n >= 4096 else 12
    vals = times(
        [stock, sparse, baseline, opt, prepared] + ([] if pre else [gather]), reps
    )
    if pre:
        vals.append(0.0)
    eager = times([opt, bridge], 1, True)
    print(
        "prefill" if pre else "decode",
        b,
        n,
        s,
        *[round(a, 3) for a in vals + eager],
        round(vals[0] / vals[1], 3),
        round(vals[3] / vals[1], 3),
        round(err, 6),
        round(bridge_err, 6),
        sep=",",
        flush=True
    )


if __name__ == "__main__":
    torch.manual_seed(14)
    assert tr.TILE == 128
    print(
        "phase,batch,seq,splits,stock_fa4_us,fa4_sparse_us,dense_triton_us,tritonm_us,fa4_sparse_with_prep_us,gather_us,eager_tritonm_us,eager_fa4_adapter_us,stock_over_sparse,tritonm_over_sparse,rel_l2,adapter_rel_l2",
        flush=True,
    )
    with torch.cuda.stream(torch.cuda.Stream()):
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
