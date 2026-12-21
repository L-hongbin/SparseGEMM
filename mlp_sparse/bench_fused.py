"""B200 isolated projection timing. Compare identical data under graph replay."""

import csv
from statistics import median
import sys

import torch
from . import backend, fused, pack
from .native import K, N
from .probe import graph


def state(kind):
    if kind == "nvfp4":
        w = torch.randint(256, (N, K // 2), dtype=torch.uint8, device="cuda")
        sf = pack.swizzle(torch.rand(N, K // 16, device="cuda").to(torch.float8_e4m3fn))
        return (
            *pack.fp4_weight(w, sf),
            torch.tensor(0.125, device="cuda"),
            torch.tensor(7.125, device="cuda"),
        )
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    if kind == "bf16":
        return w, None, None, None
    sf = torch.randint(122, 130, (N, K // 128), dtype=torch.uint8, device="cuda")
    return w.to(torch.float8_e4m3fn), pack.fp8_scales(sf.view(torch.int32)), None, None


def check_launch(kind, weights):
    x = torch.randn(64, 2 * K, dtype=torch.bfloat16, device="cuda")
    fused.project(x, kind, weights)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        fused.project(x, kind, weights)
        torch.cuda.synchronize()
    kernels = [
        e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA
    ]
    print(
        kind,
        "CUDA events",
        len(kernels),
        [e.name[:60] for e in kernels],
        file=sys.stderr,
    )
    assert len(kernels) == 1 and "fused_down" in kernels[0].name


def bench(kind, rows, weights):
    x = torch.randn(rows, 2 * K, device="cuda", dtype=torch.bfloat16)
    x[0, :K] = 1
    x[0, K : K + 32] = 0
    x[0, K + 32 : K + 64] = -2

    def run(fn):
        for w in weights:
            y = fn(x, kind, w)
        return y

    a, ref = graph(lambda: run(backend.project))
    # Reproduce the original single-SM path even after adding clustered kernels.
    b, out = graph(lambda: run(lambda x, k, w: fused.project(x, k, w, mode="single")))
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    x.normal_()
    a.replay()
    b.replay()
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    torch.testing.assert_close(
        out, backend.project(x, kind, weights[-1]), rtol=0, atol=0
    )
    rounds = []
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for i in range(23):
        pair = [0.0, 0.0]
        for j in ([0, 1, 1, 0] if i % 2 == 0 else [1, 0, 0, 1]):
            start.record()
            (a, b)[j].replay()
            end.record()
            end.synchronize()
            pair[j] += start.elapsed_time(end) * 500 / len(weights)
        if i >= 3:
            rounds.append(pair)
    old, new = map(median, zip(*rounds))
    return [
        kind,
        rows,
        round(old, 2),
        round(new, 2),
        round(100 * (1 - new / old), 2),
        sum(y < x for x, y in rounds),
        True,
    ]


if __name__ == "__main__":
    torch.manual_seed(38)
    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "dtype",
            "rows",
            "previous_us",
            "one_kernel_us",
            "reduction_pct",
            "faster_rounds_of_20",
            "exact_replay",
        ]
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        for kind in ("bf16", "fp8", "nvfp4"):
            weights = [state(kind) for _ in range(6)]
            if "--profile" in sys.argv:
                check_launch(kind, weights[-1])
                continue
            for m in [
                1,
                7,
                8,
                16,
                32,
                48,
                63,
                64,
                65,
                96,
                128,
                129,
                256,
                512,
                1024,
                2048,
                4096,
                8192,
                16384,
            ]:
                writer.writerow(bench(kind, m, weights))
                sys.stdout.flush()
