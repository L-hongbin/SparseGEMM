"""Paired single-launch timings, graph replay validation and optional checkpoint tests."""

import csv
import sys
from pathlib import Path
from statistics import median

import torch

from . import backend, fused, pack
from .bench_fused import state
from .native import K, N
from .probe import graph


def checkpoint(kind, root):
    from safetensors import safe_open
    from .nvfp4_error import load

    if kind == "nvfp4":
        w, s, gs, gw = load(root / "Qwen3.8-27B-NVFP4")
        return (*pack.fp4_weight(w, pack.swizzle(s)), gs * gw, 1.0 / gs)
    with safe_open(root / "Qwen3.8-27B-FP8/layers-32.safetensors", framework="pt") as f:
        prefix = "model.language_model.layers.32.mlp.down_proj."
        w = f.get_tensor(prefix + "weight").cuda()
        sf = f.get_tensor(prefix + "weight_scale_inv").cuda().float()
    # Round block scales up to UE8M0. Each 128x128 block shares one scale.
    exps = sf.log2().ceil()
    scales = (exps + 127).to(torch.uint8).repeat_interleave(128, 0)
    ratio = sf / torch.exp2(exps)
    w = (
        (w.view(N // 128, 128, K // 128, 128).float() * ratio[:, None, :, None])
        .reshape(N, K)
        .to(w.dtype)
    )
    return w, pack.fp8_scales(scales.view(torch.int32)), None, None


def error(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-20))


def compare(kind, rows, states, mode, profile=False, *, baseline=None):
    x = torch.randn(rows, 2 * K, device="cuda", dtype=torch.bfloat16)
    x[0, :K] = 1
    x[0, K : K + 32] = 0
    x[0, K + 32 : K + 64] = -2
    scales = [fused.split_scales(w[1]) if mode == "split" else None for w in states]

    def run(variant, project=fused.project):
        for w, scale in zip(states, scales):
            y = project(x, kind, w, mode=variant, split_sb=scale)
        return y

    if baseline is None:
        a, ref = graph(lambda: run("single"))
    else:
        a, ref = graph(lambda: run(mode, baseline))
    b, out = graph(lambda: run(mode))
    if profile:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            run(mode)
            torch.cuda.synchronize()
        events = [
            e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA
        ]
        assert len(events) == 1 and "fused_down" in events[0].name
        print(kind, rows, mode, len(events), "CUDA kernel", flush=True)
        return
    errors = []
    for repeat in range(3):
        if repeat:
            x.normal_()
            a.replay()
            b.replay()
        original = backend.project(x, kind, states[-1])
        if mode == "split" and baseline is not None:
            assert error(ref, original) < 0.001
        else:
            torch.testing.assert_close(ref, original, atol=0, rtol=0)
        assert torch.isfinite(out).all()
        err = error(out, ref)
        errors.append(err)
        if mode != "split" or baseline is not None:
            torch.testing.assert_close(out, ref, atol=0, rtol=0)
        else:
            assert err < 0.001, err
        again = fused.project(x, kind, states[-1], mode=mode, split_sb=scales[-1])
        torch.testing.assert_close(out, again, atol=0, rtol=0)
    if len(states) == 1:
        print(
            kind,
            rows,
            mode,
            "max_rel_l2",
            max(errors),
            "last_mismatch_pct",
            100 * float((ref != out).float().mean()),
            flush=True,
        )
        return
    rounds = []
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for i in range(23):
        pair = [0.0, 0.0]
        for j in ([0, 1, 1, 0] if i % 2 == 0 else [1, 0, 0, 1]):
            start.record()
            (a, b)[j].replay()
            end.record()
            end.synchronize()
            pair[j] += start.elapsed_time(end) * 500 / len(states)
        if i >= 3:
            rounds.append(pair)
    old, new = map(median, zip(*rounds))
    return [
        kind,
        rows,
        mode,
        round(old, 2),
        round(new, 2),
        round(100 * (1 - new / old), 2),
        sum(v < u for u, v in rounds),
        round(max(errors), 9),
    ]


if __name__ == "__main__":
    torch.manual_seed(38)
    profile = "--profile" in sys.argv
    real = "--checkpoint" in sys.argv
    writer = csv.writer(sys.stdout)
    if not profile and not real:
        writer.writerow(
            [
                "dtype",
                "rows",
                "variant",
                "single_sm_us",
                "tuned_us",
                "reduction_pct",
                "wins_of_20",
                "max_rel_l2",
            ]
        )
    with torch.cuda.stream(torch.cuda.Stream()):
        for kind in ("bf16", "fp8", "nvfp4"):
            if real and kind == "bf16":
                continue
            states = (
                [checkpoint(kind, Path("../model"))]
                if real
                else [state(kind) for _ in range(1 if profile else 6)]
            )
            cases = []
            if kind != "bf16":
                cases += [
                    ("split", m)
                    for m in (
                        [64] if profile else [1, 7, 8, 16, 32, 48, 63, 64, 65, 96, 128]
                    )
                ]
            if not real:
                cases += [
                    ("cluster", m)
                    for m in (
                        [512]
                        if profile
                        else [
                            385,
                            512,
                            513,
                            768,
                            769,
                            1024,
                            1280,
                            1536,
                            2048,
                            4096,
                            8192,
                            16384,
                        ]
                    )
                ]
            for mode, m in cases:
                row = compare(kind, m, states, mode, profile)
                if row:
                    writer.writerow(row)
                    sys.stdout.flush()
