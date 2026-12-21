"""64-way paged decode with live lengths refreshed between CUDA graph replays."""

import sys, torch
from functools import partial
from tritonm import backend as tr
from fa4_sparse.paged import paged
from fa4_sparse.split import split_decode
from fa4_sparse.compare_tritonm import graph
from sglang.kernels.ops.attention.metadata import get_num_kv_splits_triton
import statistics, flashinfer


def batch(
    b=64, cap=32768, dtype=torch.float8_e4m3fn, sweep=False, budgets=False, wide=False
):
    device = "cuda"
    fp8 = dtype == torch.float8_e4m3fn
    ids = dict(device=device, dtype=torch.int32)
    q = torch.randn((b, 24, 256), device=device, dtype=torch.bfloat16)
    k, v = [
        torch.randn(b * cap, 4, 256, device=device, dtype=torch.bfloat16).to(dtype)
        for _ in range(2)
    ]
    kv = tuple(x.view(-1, 128, 4, 256) for x in (k, v))
    lens = torch.full((b,), cap, **ids)
    cu = torch.arange(b + 1, **ids)
    table = torch.zeros((b, 2048), **ids)
    table[:, : cap // 128] = torch.randperm(b * cap // 128, **ids).view(b, -1)
    ptr = torch.zeros(b + 1, **ids)
    idx = torch.empty(b * cap, **ids)
    splits = torch.empty(b, **ids)
    tmp = torch.empty(b, 24, 8, 256, device=device)
    lse = torch.empty(b, 24, 8, device=device)

    def refresh(ns):
        lens.copy_(torch.tensor(ns, **ids))
        ptr[1:].copy_(lens.cumsum(0))
        pos = torch.arange(cap, **ids)
        allids = table[:, : cap // 128].repeat_interleave(128, 1) * 128 + pos % 128
        flat = allids[pos[None, :] < lens[:, None]]
        idx[: len(flat)].copy_(flat)
        get_num_kv_splits_triton[(1,)](
            splits,
            lens,
            b,
            1,
            24,
            4,
            8,
            torch.cuda.get_device_properties(0).multi_processor_count,
            MAX_NUM_SEQ=256,
        )

    refresh([cap] * b)
    tr.TUNE_DECODE = True
    tr.BALANCED = False
    tr.WIDE = False

    def native(o):
        tr.decode_attention_fwd(
            q, k, v, o, ptr, idx, tmp, lse, splits, 8, 1 / 16, 1.0, 1.0, page_size=128
        )

    def cuda(o):
        paged(q, *kv, table, lens, cu, 1, out=o, split="auto")

    ops = {"tritonm": native, "fa4": cuda}
    if fp8:
        ws = torch.zeros(256 * 1024 * 1024, dtype=torch.uint8, device=device)
        hnd = tuple(t.transpose(1, 2) for t in kv)

        def dense(o):
            flashinfer.decode.trtllm_batch_decode_with_kv_cache(
                q.to(dtype), hnd, ws, table, lens, 262144, 1 / 16, 1.0, out=o
            )

        ops["dense"] = dense
    if sweep and not wide:
        for s in (2, 4, 8, 16):

            def part(o, s=s):
                split_decode(q, *kv, table, lens, s, out=o, pack=True)

            ops["fa4_" + str(s)] = part
    else:
        from fa4_sparse.balanced import decode

        def opt_triton(o):
            tr.BALANCED = True
            try:
                native(o)
            finally:
                tr.BALANCED = False

        ops["tritonm_balanced"] = opt_triton
        if budgets:
            for budget in range(2, 10):
                ops[f"fa4_budget{budget}"] = lambda o, n=budget: decode(
                    q, *kv, table, lens, o, budget=n
                )
        else:
            ops["fa4_balanced"] = lambda o: decode(q, *kv, table, lens, o)
    if wide:

        def triton_wide(o):
            tr.WIDE = True
            try:
                native(o)
            finally:
                tr.WIDE = False

        ops = {
            "default": native,
            "balanced": opt_triton,
            "wide": triton_wide,
            "fa4_scheduled": lambda o: decode(q, *kv, table, lens, o, scheduled=True),
            **({"dense": dense} if fp8 else {}),
        }
    out = {n: torch.empty_like(q) for n in ops}
    gs = {n: graph(partial(f, out[n]))[0] for n, f in ops.items()}
    cols = list(ops)
    if not fp8:
        if wide:
            cols.append("dense")
        else:
            cols.insert(2, "dense")
    if wide:
        cols += ["reduction_vs_balanced_pct", "max_relative_l2_vs_balanced"]
    if fp8:
        print("dtype,batch,case,mean,max," + ",".join(cols), flush=True)
    tests = {
        "uniform4k": [4096] * b,
        "mix4k": [128 + ((i * 37) % b) * 8192 // b for i in range(b)],
        "tail4k": [
            cap if i % 16 == 0 else 1 + (i * 37 % b) * 4608 // b for i in range(b)
        ],
        "mix8k": [1 + (i * 37 % b) * 16384 // b for i in range(b)],
        "tail8k": [cap - i if i % 4 == 2 else 129 + i * 29 for i in range(b)],
        "uniform16k": [16384] * b,
    }
    if cap >= 65536:
        tests = {
            "mix16k": [1 + (i * 37 % b) * 32768 // b for i in range(b)],
            "tail16k": [
                65536 - i if i % 8 == 0 else 1 + (i * 37 % b) * 18432 // b
                for i in range(b)
            ],
            "tail32k": [
                65536 - i if i % 4 == 0 else 1 + (i * 37 % b) * 40960 // b
                for i in range(b)
            ],
            "uniform64k": [65536] * b,
        }
    if wide:
        from .bench_scheduled import lengths

        tests = lengths()
    for label, ns in tests.items():
        if wide and not fp8 and label.startswith("IFBench"):
            continue
        q.normal_()
        refresh(ns)
        for g in gs.values():
            g.replay()
        if wide:
            ref = out["balanced"].float()
            y = out["wide"].float()
            relative = (
                ((y - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1))
                .max()
                .item()
            )
            assert relative < (0.05 if fp8 else 0.009), (label, relative)
        else:
            for n, o in out.items():
                if n == "dense":
                    continue
                ref = out["fa4" if n.startswith("fa4") else "tritonm"].float()
                e = (
                    ((o.float() - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1))
                    .max()
                    .item()
                )
                assert e < (0.06 if fp8 else 0.009), (label, n, e)
                if not sweep:
                    print(label, n, round(e, 6), file=sys.stderr)
        ts = {n: [] for n in ops}
        for r in range(18 if wide else 10):
            for j in range(len(gs)):
                n = list(gs)[(r + j) % len(gs)]
                a, z = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                a.record()
                for _ in range(1 if wide else 4):
                    gs[n].replay()
                z.record()
                z.synchronize()
                ts[n].append(a.elapsed_time(z) * (1000 if wide else 250))
        if wide:
            med = {k: statistics.median(vals[3:]) for k, vals in ts.items()}
            med["reduction_vs_balanced_pct"] = 100 * (1 - med["wide"] / med["balanced"])
            med["max_relative_l2_vs_balanced"] = relative
            print(
                "FP8" if fp8 else "BF16",
                b,
                label,
                round(sum(ns) / b),
                max(ns),
                *[
                    (
                        round(med[k], 7 if k.startswith("max_relative") else 2)
                        if k in med
                        else ""
                    )
                    for k in cols
                ],
                sep=",",
                flush=True,
            )
            continue
        print(
            dtype,
            b,
            label,
            round(sum(ns) / b),
            max(ns),
            *[round(statistics.median(ts[k][2:]), 2) if k in ts else "" for k in cols],
            sep=",",
            flush=True,
        )


if __name__ == "__main__":
    torch.manual_seed(42)
    with torch.cuda.stream(torch.cuda.Stream()):
        for dtype in (
            [torch.float8_e4m3fn]
            if "--fp8" in sys.argv
            else [torch.float8_e4m3fn, torch.bfloat16]
        ):
            batch(
                dtype=dtype,
                cap=65536 if "--long" in sys.argv or "--wide" in sys.argv else 32768,
                wide="--wide" in sys.argv,
                sweep="--sweep" in sys.argv,
                budgets="--budgets" in sys.argv,
            )
