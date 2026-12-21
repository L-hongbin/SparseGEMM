"""Replay fixed-capacity decode graphs with varying live lengths and physical pages."""

import torch
from fa4_sparse.compare_tritonm import graph, times
from fa4_sparse.paged import paged
from tritonm import backend as tr
from tritonm.test import inputs


def case(dtype, b, nmax, ss):
    q, k, v, o, ptr, idx, tmp, lse, splits, _, sm, _, _ = inputs(
        [nmax] * b, [ss] * b, ss, kv_dtype=dtype
    )
    p = nmax // 128
    pages = torch.ones((b, p), device=q.device, dtype=torch.int32)
    lengths = torch.full((b,), 1, device=q.device, dtype=torch.int32)
    cu = torch.arange(b + 1, device=q.device, dtype=torch.int32)
    kv = tuple(t.view(-1, 128, 4, 256) for t in (k, v))

    def fill(ns):
        q.normal_()
        pages.copy_(torch.randperm(b * p, device=q.device).view_as(pages))
        lengths.copy_(torch.tensor(ns, device=q.device))
        ptr[1:].copy_(lengths.cumsum(0))
        ids = (pages[:, :, None] * 128 + torch.arange(128, device=q.device)).reshape(
            b, -1
        )
        valid = torch.arange(nmax, device=q.device)[None, :] < lengths[:, None]
        live = ids[valid]
        idx[: len(live)].copy_(live)

    fill([nmax] * b)
    outputs = [torch.empty_like(q) for _ in range(4)]

    def tf(tune):
        tr.TUNE_DECODE = tune
        y = outputs[int(tune)]
        tr.decode_attention_fwd(
            q, k, v, y, ptr, idx, tmp, lse, splits, ss, sm, 1.0, 1.0, page_size=128
        )
        return y

    def ff(tune):
        return paged(
            q,
            *kv,
            pages,
            lengths,
            cu,
            1,
            out=outputs[2 + int(tune)],
            split="auto" if tune else False
        )

    ops = [lambda: tf(False), lambda: tf(True), lambda: ff(False), lambda: ff(True)]
    before = tr.calls
    gs = [graph(f)[0] for f in ops]
    assert tr.calls > before
    for n in [1, 128, 1024, 4096, 16384, 65536, "mixed"]:
        if n == "mixed":
            ns = [max(1, nmax // (i + 1) - 13 * i) for i in range(b)]
        elif n <= nmax:
            ns = [n] * b
        else:
            continue
        fill(ns)
        for g in gs:
            g.replay()
        errors = []
        for y, z in [(outputs[0], outputs[1]), (outputs[2], outputs[3])]:
            e = (
                (
                    (y.float() - z.float()).flatten(1).norm(dim=1)
                    / y.float().flatten(1).norm(dim=1)
                )
                .max()
                .item()
            )
            assert e < (0.009 if dtype == torch.bfloat16 else 0.05), (dtype, b, ns, e)
            errors.append(round(e, 6))
        # Replays already captured above. Report CUDA events, not host launch time.
        ts = [round(t, 3) for t in times(ops, 8)]
        print(dtype, b, nmax, n, ss, *ts, *errors, sep=",", flush=True)
    tr.TUNE_DECODE = False


if __name__ == "__main__":
    torch.manual_seed(8)
    print(
        "dtype,batch,capacity,n,base_splits,tritonm_us,tritonm_tuned_us,fa4_us,fa4_tuned_us,tritonm_max_l2,fa4_max_l2",
        flush=True,
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        for dtype in (torch.float8_e4m3fn, torch.bfloat16):
            for b, n, s in [(1, 65536, 128), (1, 8192, 8), (8, 8192, 8), (16, 8192, 8)]:
                case(dtype, b, n, s)
