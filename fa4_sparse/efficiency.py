"""Kernel-only FA4 A/B comparison with CUDA Graphs. Run on an idle GPU."""

import argparse
import csv
import statistics
import sys
import torch
from .online import attention
from flash_attn.cute.interface import flash_attn_func


def measure(d, m, n, dtype=torch.bfloat16, masked_baseline=False, stock=False):
    q, k, v = [
        torch.randn(1, length, heads, d, device="cuda", dtype=torch.bfloat16).to(dtype)
        for length, heads in [(m, 24), (n, 4), (n, 4)]
    ]

    def call(native):
        if stock and not native:
            return flash_attn_func(q, k, v, causal=True, pack_gqa=False, num_splits=1)[
                0
            ]
        return attention(
            q, k, v, causal=True, sparse=native or masked_baseline, native=native
        )[0]

    graphs, outputs = [], []
    for native in (False, True):
        for _ in range(5):
            call(native)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs.append(call(native))
        graphs.append(graph)
        for _ in range(5):
            graph.replay()
    torch.cuda.synchronize()
    base, pruned = [x.float() for x in outputs]
    relative = ((base - pruned).norm() / base.norm()).item()
    repeats = 40 if m <= 1024 else (8 if m <= 4096 else 3)
    samples = [[], []]
    for r in range(12):
        for i in (r % 2, 1 - r % 2):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            a.record()
            for _ in range(repeats):
                graphs[i].replay()
            b.record()
            b.synchronize()
            samples[i].append(a.elapsed_time(b) * 1000 / repeats)
    dense, sparse = map(statistics.median, samples)
    return [
        d,
        m,
        n,
        repeats,
        round(dense, 3),
        round(sparse, 3),
        round(dense / sparse, 4),
        round(100 * (sparse / dense - 1), 2),
        round(relative, 5),
        *[round(statistics.pstdev(x) / statistics.mean(x) * 100, 2) for x in samples],
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    formats = {
        "bf16": torch.bfloat16,
        "e4m3": torch.float8_e4m3fn,
        "e5m2": torch.float8_e5m2,
    }
    parser.add_argument("--dtype", choices=formats, default="bf16")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--stock", action="store_true", help="Use unmodified FA4 as dense baseline"
    )
    group.add_argument(
        "--masked-baseline",
        action="store_true",
        help="Compare masked dense PV to native sparse PV",
    )
    args = parser.parse_args()
    dtype = formats[args.dtype]
    torch.manual_seed(42)
    writer = csv.writer(sys.stdout)
    writer.writerow(
        "dim,q_len,kv_len,replays,dense_us,sparse_us,speedup,overhead_pct,relative_l2,dense_cv_pct,sparse_cv_pct".replace(
            "dense_", "masked_" if args.masked_baseline else "dense_"
        ).split(
            ","
        )
    )
    with torch.cuda.stream(torch.cuda.Stream()), torch.inference_mode():
        for d in (256, 128):
            for n in (1024, 2048, 4096, 8192, 16384):
                writer.writerow(
                    measure(d, n, n, dtype, args.masked_baseline, args.stock)
                )
                sys.stdout.flush()
            for n in (4096, 16384, 65536):
                writer.writerow(
                    measure(d, 1, n, dtype, args.masked_baseline, args.stock)
                )
                sys.stdout.flush()
