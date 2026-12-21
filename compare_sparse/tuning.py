"""Search page-aligned split counts on a fixed-length batch. No service settings changed."""

import functools
import torch
import flashinfer
from fa4_sparse.compare_tritonm import times
from fa4_sparse.paged import paged, paged_forward
from fa4_sparse.split import split_decode
from tritonm import backend as tr
from tritonm.test import inputs

split_pack = functools.partial(split_decode, pack=True)


def measure(pre, b, n, default):
    q, k, v, _, ptr, idx, *_ = inputs([n] * b, [1] * b, 1)
    pages = torch.randperm(b * n // 128, device=q.device, dtype=torch.int32).view(b, -1)
    idx.copy_((pages[:, :, None] * 128 + torch.arange(128, device=q.device)).flatten())
    m = n if pre else 1
    q = torch.randn(b * m, 24, 256, device=q.device, dtype=q.dtype)
    out = torch.empty_like(q)
    cu = torch.arange(b + 1, device=q.device, dtype=torch.int32) * m
    lengths = torch.full((b,), n, dtype=torch.int32, device=q.device)
    kv = tuple(t.view(-1, 128, 4, 256) for t in (k, v))
    hnd = tuple(t.transpose(1, 2) for t in kv)

    def dense():
        a = (q.to(k.dtype), hnd, workspace, pages, lengths)
        if pre:
            return flashinfer.prefill.trtllm_batch_context_with_kv_cache(
                *a, m, n, 1 / 16, 1.0, b, cu, cu, out=out
            )
        return flashinfer.decode.trtllm_batch_decode_with_kv_cache(
            *a, n, 1 / 16, 1.0, out=out
        )

    fa = dict(
        unpacked=lambda: paged(q, *kv, pages, lengths, cu, m, out=out, pack=False)
    )
    tri = {}
    if pre:
        kk, vv = (
            t.view(torch.uint8).index_select(0, idx).view(k.dtype).bfloat16()
            for t in (k, v)
        )

        def native():
            tr.extend_attention_fwd(
                q,
                kk,
                vv,
                out,
                k,
                v,
                cu,
                empty,
                idx,
                None,
                True,
                None,
                m,
                1.0,
                1.0,
                1 / 16,
                page_size=128,
            )
            return out

        empty = cu * 0
        tri["base"] = native
    else:
        fa["packed"] = lambda: paged(q, *kv, pages, lengths, cu, m, out=out, pack=True)
        for s in [2, 4, 8, 16, 32, 64]:
            if s <= n // 128 and s * b <= 128:
                fa["s" + str(s)] = functools.partial(
                    split_decode, q, *kv, pages, lengths, s, out=out
                )
                fa["p" + str(s)] = functools.partial(
                    split_pack, q, *kv, pages, lengths, s, out=out
                )

        def native(s):
            tmp = torch.empty((b, 24, s, 256), device=q.device, dtype=torch.float32)
            lse = torch.empty((b, 24, s), device=q.device, dtype=torch.float32)
            splits = torch.full_like(lengths, s)

            def run():
                tr.decode_attention_fwd(
                    q,
                    k,
                    v,
                    out,
                    ptr,
                    idx,
                    tmp,
                    lse,
                    splits,
                    s,
                    1 / 16,
                    1.0,
                    1.0,
                    page_size=128,
                )
                return out

            return run

        for s in [1, 2, 4, 8, 16, 32, 64, 128]:
            if s == default or s * b <= 256 and s <= n // 64:
                tri[str(s)] = native(s)
    dense()
    assert torch.isfinite(out).all()
    cases = {("dense", "trtllm"): dense}
    errs = {("dense", "trtllm"): None}
    for group, funcs, ref in [
        ("fa4", fa, "packed" if not pre and b >= 8 else "unpacked"),
        ("tritonm", tri, str(default) if not pre else "base"),
    ]:
        y = funcs[ref]().float()
        for cfg, f in funcs.items():
            z = f().float()
            err = ((z - y).norm() / y.norm()).item()
            assert err < 0.06, (b, n, cfg, err)
            cases[group, cfg] = f
            errs[group, cfg] = err
    us = times(list(cases.values()), 4)
    for (group, cfg), t in zip(cases, us):
        print(
            "prefill" if pre else "decode",
            b,
            n,
            group,
            cfg,
            round(t, 3),
            round(errs[group, cfg], 6) if group != "dense" else "",
            sep=",",
            flush=True,
        )


if __name__ == "__main__":
    torch.manual_seed(42)
    print("phase,batch,tokens,backend,variant,graph_us,rel_l2_vs_default", flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        workspace = torch.zeros(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        for n in [1024, 4096, 8192]:
            measure(True, 1, n, 1)
        for b, n, s in [
            (1, 1024, 16),
            (1, 4096, 32),
            (1, 16384, 64),
            (1, 65536, 128),
            (8, 4096, 8),
            (16, 4096, 8),
            (64, 4096, 4),
        ]:
            measure(False, b, n, s)
