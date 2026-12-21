"""Bitwise replay checks against the existing balanced FA4 decode and sparse SASS audit."""

import os
import tempfile
from pathlib import Path

import torch


def check(b, dtype, width):
    from fa4_sparse.balanced import decode
    from fa4_sparse.compare_tritonm import graph

    opts = dict(device="cuda", dtype=torch.int32)
    ns = torch.empty(b, **opts)
    tab = torch.empty(b, width + 3, **opts)[:, :width]
    q = torch.empty((b, 26, 256), device="cuda", dtype=torch.bfloat16)[:, :24]
    # Only the last 2048 pages are needed, offset by at least 2 GiB.
    k, v = [
        torch.empty(18432, 128, 4, 256, device="cuda", dtype=dtype) for _ in range(2)
    ]
    for t in (k, v):
        t[16384:].copy_(
            torch.randn(t[16384:].shape, device="cuda", dtype=torch.bfloat16)
        )
    ys = [torch.empty(q.shape, device="cuda", dtype=q.dtype) for _ in range(2)]

    def call():
        for new, y in enumerate(ys):
            decode(q, k, v, tab, ns, y, scheduled=bool(new))

    ns.fill_(1)
    tab.fill_(16384)
    q.zero_()
    g = graph(call)[0]
    cap = width * 128
    edge = [
        0,
        1,
        2,
        3,
        4,
        5,
        7,
        31,
        32,
        63,
        64,
        127,
        128,
        129,
        255,
        256,
        257,
        511,
        512,
        513,
    ]
    tests = [[0] * b, (edge * 4)[:b], [cap] * b, [cap - 1, cap // 2] + [0] * (b - 2)]
    for div in (512, 128, 64, 32, 16, 4, 1):
        tests.append(torch.randint(0, cap // div + 1, (b,)).tolist())
    for idx, n in enumerate(tests):
        ns.copy_(torch.tensor(n, **opts))
        q.normal_()
        tab.random_(16384, 18432)
        for y in ys:
            y.fill_(float("nan"))
        g.replay()
        assert torch.isfinite(ys[1]).all()
        assert torch.count_nonzero(ys[1][ns == 0]) == 0
        assert torch.equal(ys[0].view(torch.int16), ys[1].view(torch.int16)), (
            dtype,
            b,
            idx,
            n,
        )
    print(dtype, b, width, len(tests), "bitwise_equal", flush=True)


def main():
    with tempfile.TemporaryDirectory() as dump:
        os.environ["CUTE_DSL_KEEP_CUBIN"] = "1"
        os.environ["CUTE_DSL_DUMP_DIR"] = dump
        from fa4_sparse.verify_sass import verify

        torch.manual_seed(381)
        with torch.cuda.stream(torch.cuda.Stream()):
            for dtype in (torch.float8_e4m3fn, torch.bfloat16):
                for b, width in ((32, 32), (47, 321), (64, 2048)):
                    check(b, dtype, width)
        ops = set()
        for f in Path(dump).rglob("*.cubin"):
            if "_ScheduledFlashAttentionForwardSm100" in f.name:
                ops.update(verify(f))
        assert all(
            any(x.startswith(kind) for x in ops) for kind in ("UTCQMMA", "UTCHMMA")
        ), ops


if __name__ == "__main__":
    main()
