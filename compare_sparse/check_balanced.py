"""Exercise graph replay, page boundaries, padded requests and large offsets on SM100."""

import sys
import torch
from fa4_sparse.balanced import decode
from fa4_sparse.paged import paged
from fa4_sparse.compare_tritonm import graph
from tritonm import backend as tr


def check(b, dtype, *, wide=False):
    dev = dict(device="cuda", dtype=torch.int32)
    lengths = torch.empty(b, **dev)
    widths = 2048
    tab = torch.zeros((b, 2051), **dev)[:, :widths]
    q = torch.empty((b, 26, 256), dtype=torch.bfloat16, device="cuda")[:, :24]
    k, v = [
        torch.empty((18432, 128, 4, 256), device="cuda", dtype=dtype) for _ in range(2)
    ]
    for t in (k, v):
        t[16384:].copy_(
            torch.randn(t[16384:].shape, device="cuda", dtype=torch.bfloat16)
        )
    kb, vb = [t.view(-1, 4, 256) for t in (k, v)]
    ptr = torch.zeros(b + 1, **dev)
    idx = torch.zeros(2**20, **dev)
    tmp = torch.empty(b, 24, 8, 256, device="cuda")
    lse = torch.empty(b, 24, 8, device="cuda")
    splits = torch.arange(b, **dev) % 8 + 1
    cu = torch.arange(b + 1, **dev)
    outputs = [
        torch.empty(q.shape, dtype=q.dtype, device="cuda")
        for _ in range(2 if wide else 4)
    ]

    def fill(ns):
        q.normal_()
        tab.copy_(torch.randint(16384, 18432, tab.shape, **dev))
        lengths.copy_(torch.tensor(ns, **dev))
        ptr[1:].copy_(lengths.cumsum(0))
        ids = tab[:, :, None] * 128 + torch.arange(128, **dev)[None, None, :]
        ids = ids.flatten(1)
        flat = ids[torch.arange(ids.shape[1], **dev)[None, :] < lengths[:, None]]
        idx[: len(flat)].copy_(flat)

    fill([128] * b)

    def kernel():
        for tune in (0, 1):
            tr.BALANCED = wide or bool(tune)
            tr.WIDE = wide and bool(tune)
            tr.decode_attention_fwd(
                q,
                kb,
                vb,
                outputs[tune],
                ptr,
                idx,
                tmp,
                lse,
                splits,
                8,
                1 / 16,
                1.0,
                1.0,
                page_size=128,
            )
        if wide:
            return
        paged(q, k, v, tab, lengths, cu, 1, out=outputs[2], split="auto")
        decode(q, k, v, tab, lengths, outputs[3])

    g = graph(kernel)[0]
    for name, ns in [
        (
            "boundary",
            ([1, 2, 3, 4, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257] * 4)[
                :b
            ],
        ),
        ("skew", [262143, 131072] + [1 + 73 * i for i in range(b - 2)]),
        ("changed", [i * 47 + 5 for i in range(b)]),
    ]:
        fill(ns)
        for o in outputs:
            o.fill_(float("nan"))
        g.replay()
        errors = []
        for ref, y in zip(outputs[::2], outputs[1::2]):
            e = (
                (
                    (ref.float() - y.float()).flatten(1).norm(dim=1)
                    / ref.float().flatten(1).norm(dim=1)
                )
                .max()
                .item()
            )
            errors.append(e)
        print(dtype, b, name, *[round(e, 7) for e in errors], sep=",", flush=True)
        if wide:
            assert errors[0] < (0.009 if dtype == torch.bfloat16 else 0.045)
            continue
        assert errors[0] < 0.001 and errors[1] < (
            0.009 if dtype == torch.bfloat16 else 0.055
        )
    if wide:
        return
    lengths[::2] = 0
    decode(q, k, v, tab, lengths, outputs[3])
    assert torch.count_nonzero(outputs[3][::2]) == 0
    assert torch.isfinite(outputs[3]).all()


if __name__ == "__main__":
    torch.manual_seed(19)
    wide = "--wide" in sys.argv
    print(
        "dtype,batch,case,tritonm_max_relative_l2"
        + ("" if wide else ",fa4_max_relative_l2")
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        for dtype in [torch.float8_e4m3fn, torch.bfloat16]:
            for b in (32, 47, 64):
                check(b, dtype, wide=wide)
