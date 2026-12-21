"""B200 BF16 full MLP, projection timing, graph replay and kernel count checks."""

import argparse
import csv
import importlib.util
from pathlib import Path
from statistics import median
import sys

import torch
from . import backend, fused
from .bench_tuned import compare, state
from .native import K
from .layer import weights
from .probe import graph, swiglu

SIZES = (
    1,
    7,
    8,
    16,
    24,
    32,
    40,
    48,
    56,
    64,
    69,
    70,
    80,
    96,
    128,
    129,
    192,
    255,
    256,
    257,
    320,
    384,
    385,
    512,
    513,
    768,
    769,
    896,
    1024,
    1025,
    1280,
    1281,
    1792,
    1793,
    2048,
    2049,
    4096,
)


def full_layer(m, gu, w, previous):
    x = torch.randn(m, 5120, device="cuda", dtype=torch.bfloat16)
    prepared = (w, None, None, None)
    paths = [
        lambda: swiglu(x @ gu.T, False) @ w.T,
        lambda: backend.project(x @ gu.T, "bf16", prepared),
        lambda: previous(x @ gu.T, "bf16", prepared),
        lambda: fused.project(x @ gu.T, "bf16", prepared),
    ]
    graphs, outputs = zip(*(graph(path) for path in paths))
    for _ in range(2):
        for out in outputs[2:]:
            torch.testing.assert_close(outputs[1], out, atol=0, rtol=0)
        x.normal_()
        for g in graphs:
            g.replay()
    torch.testing.assert_close(outputs[-1], paths[-1](), atol=0, rtol=0)
    torch.testing.assert_close(outputs[1], outputs[-1], atol=0, rtol=0)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    timings = []
    for i in range(28):
        order = [(i + j) % 4 for j in range(4)]
        elapsed = [0.0] * 4
        for j in order + order[::-1]:
            start.record()
            graphs[j].replay()
            end.record()
            end.synchronize()
            elapsed[j] += start.elapsed_time(end) * 500
        if i >= 4:
            timings.append(elapsed)
    times = list(map(median, zip(*timings)))
    return [
        m,
        fused.choose_mode("bf16", m),
        *(round(t, 2) for t in times),
        *(round(100 * (1 - times[3] / t), 2) for t in times[:3]),
        *(sum(t[3] < t[j] for t in timings) for j in range(3)),
    ]


def check_edges():
    torch.manual_seed(384)
    w = state("bf16")
    x = torch.randn((2049, 2 * K), device="cuda", dtype=torch.bfloat16)
    x[0, :K] = 1
    x[0, K:] = torch.randint(-2, 3, (K,), device="cuda")
    sizes = list(range(1, 258)) + [
        319,
        384,
        511,
        512,
        513,
        767,
        768,
        769,
        1023,
        1024,
        1025,
        1279,
        1280,
        1281,
        1791,
        1792,
        1793,
        2047,
        2048,
        2049,
    ]
    for m in sizes:
        assert backend.use_fused("auto", "bf16", m)
        y = fused.project(x[:m], "bf16", w)
        ref = backend.project(x[:m], "bf16", w)
        torch.testing.assert_close(y, ref, atol=0, rtol=0)
    print(
        "BF16 V4 vs legacy exact matches",
        len(sizes),
        "of",
        len(sizes),
        "including every size 1..257 and dispatch boundaries",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "v3", type=Path, help="Directory containing V3 mlp_sparse/fused.py and fused.cu"
    )
    parser.add_argument("--model", type=Path, default=Path("../model/Qwen3.8-27B"))
    parser.add_argument(
        "--test", choices=("layer", "projection", "profile", "edges"), default="layer"
    )
    args = parser.parse_args()
    if args.test == "edges":
        return check_edges()
    spec = importlib.util.spec_from_file_location(
        "mlp_sparse._v3", args.v3 / "mlp_sparse/fused.py"
    )
    v3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v3)

    def previous(x, kind, prepared, **kwargs):
        # Re-run V3's own dispatch even when V4 chooses a new tile.
        return v3.project(x, kind, prepared)

    torch.manual_seed(38)
    writer = csv.writer(sys.stdout)
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.test == "profile":
            s = [state("bf16")]
            for m in (16, 128, 256, 512, 640, 1024, 2048):
                compare(
                    "bf16", m, s, fused.choose_mode("bf16", m), True, baseline=previous
                )
            return
        if args.test == "layer":
            gu, w = weights(args.model)
            writer.writerow(
                "rows,mode,dense_us,legacy_us,v3_us,v4_us,vs_dense_pct,vs_legacy_pct,vs_v3_pct,wins_dense_24,wins_legacy_24,wins_v3_24".split(
                    ","
                )
            )
        else:
            states = [state("bf16") for _ in range(6)]
            writer.writerow(
                "dtype,rows,mode,v3_us,v4_us,vs_v3_pct,wins_v3_20,max_rel_l2".split(",")
            )
        for m in SIZES:
            if args.test == "layer":
                row = full_layer(m, gu, w, previous)
            else:
                row = compare(
                    "bf16", m, states, fused.choose_mode("bf16", m), baseline=previous
                )
            writer.writerow(row)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
