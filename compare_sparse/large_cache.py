"""Replay with identical E4M3 pages above and below the 2 GiB offset."""

import torch
from fa4_sparse.compare_tritonm import graph
from fa4_sparse.paged import paged
from tritonm import backend as tr


def exercise(k, v, ns, extend):
    b = len(ns)
    dev = {"device": "cuda", "dtype": torch.int32}
    lengths = torch.tensor(ns, **dev)
    ptr = torch.tensor([0] + ns, **dev).cumsum(0, dtype=torch.int32)
    cu = torch.arange(b + 1, **dev) * extend
    q = torch.randn(b * extend, 24, 256, device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(q)
    faout = torch.empty_like(q)
    nt = (max(ns) + 127) // 128
    table = torch.zeros((b, 2048), **dev)
    table[:, :nt] = torch.randperm(b * nt, **dev).view(b, nt)
    pos = torch.arange(nt * 128, **dev)
    ids = table[:, :nt].repeat_interleave(128, 1) * 128 + pos % 128
    idx = ids[pos[None, :] < lengths[:, None]].contiguous()
    kb, vb = (x.view(-1, 4, 256) for x in (k, v))
    if extend == 1:
        splits = 8
        tmp = torch.empty((b, 24, splits, 256), device="cuda")
        lse = torch.empty((b, 24, splits), device="cuda")
        counts = torch.full((b,), splits, **dev)

        def trfn():
            tr.decode_attention_fwd(
                q,
                kb,
                vb,
                out,
                ptr,
                idx,
                tmp,
                lse,
                counts,
                splits,
                1 / 16,
                1.0,
                1.0,
                page_size=128,
            )

    else:
        assert b == 1
        newk, newv = [
            x.view(torch.uint8).index_select(0, idx[-extend:]).view(x.dtype).bfloat16()
            for x in (kb, vb)
        ]
        ptr[-1] -= extend

        def trfn():
            tr.extend_attention_fwd(
                q,
                newk,
                newv,
                out,
                kb,
                vb,
                cu,
                ptr,
                idx,
                None,
                True,
                None,
                extend,
                1.0,
                1.0,
                1 / 16,
                page_size=128,
            )

    def fafn():
        return paged(q, k, v, table, lengths, cu, extend, out=faout, split="auto")

    graphs = [graph(f)[0] for f in (trfn, fafn)]
    ref = [x.clone() for x in (out, faout)]
    table[:, :nt] += 16384
    idx.add_(16384 * 128)
    for y in (out, faout):
        y.fill_(float("nan"))
    for g in graphs:
        g.replay()
    same = [torch.equal(x, y) for x, y in zip(ref, (out, faout))]
    rel = (
        (
            (out.float() - faout.float()).flatten(1).norm(dim=1)
            / out.float().flatten(1).norm(dim=1)
        )
        .max()
        .item()
    )
    print(b, max(ns), extend, *same, round(rel, 6), sep=",", flush=True)
    assert all(same) and rel < 0.07


if __name__ == "__main__":
    torch.manual_seed(38)
    tr.TUNE_DECODE = True
    print(
        "batch,max_length,q_length,tritonm_bit_equal,fa4_bit_equal,between_max_rel_l2"
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        k, v = [
            torch.empty(18432, 128, 4, 256, device="cuda", dtype=torch.float8_e4m3fn)
            for _ in range(2)
        ]
        for x in (k, v):
            x[:2048].copy_(
                torch.randn(x[:2048].shape, device="cuda", dtype=torch.bfloat16)
            )
            x[16384:].copy_(x[:2048])
        for ns, ext in [
            ([262143], 1),
            ([131071], 129),
            ([16384], 16384),
            ([32677, 1, 257, 121, 2053, 8123, 879, 138], 1),
            ([4096, 1029, 131, 1] * 16, 1),
        ]:
            exercise(k, v, ns, ext)
