"""Measure two revisions of fused.cu with identical inputs, modes and weights."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

from . import fused
from .bench_tuned import checkpoint, compare, state


def verify(baseline, root):
    """Check graph replay against a prior build on real layer 32 down-projection weights."""
    with torch.cuda.stream(torch.cuda.Stream()):
        for kind in ("bf16", "fp8", "nvfp4"):
            if kind == "bf16":
                directory = root / "Qwen3.8-27B"
                key = "model.language_model.layers.32.mlp.down_proj.weight"
                index = json.loads(
                    (directory / "model.safetensors.index.json").read_text()
                )
                with safe_open(
                    directory / index["weight_map"][key], framework="pt"
                ) as f:
                    weights = (f.get_tensor(key).cuda(), None, None, None)
            else:
                weights = checkpoint(kind, root)
            for m in [1, 64, 128, 385, 769, 1024, 4096]:
                for mode in dict.fromkeys(
                    fused.choose_mode(kind, m, flag) for flag in [False, True]
                ):
                    compare(kind, m, [weights], mode, baseline=baseline)
            for mode, m in [("single", 64), ("cluster", 512), ("split", 64)]:
                if mode == "split" and kind == "bf16":
                    continue
                compare(kind, m, [weights], mode, profile=True, baseline=baseline)


def main(old_dir):
    spec = importlib.util.spec_from_file_location(
        "mlp_sparse._v2", old_dir / "mlp_sparse" / "fused.py"
    )
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    # V2 lacks the later BF16 cluster widths. Use its original dispatch.

    def original(x, kind, prepared, *, mode, split_sb):
        if kind == "bf16":
            mode = baseline.choose_mode(kind, len(x))
        return baseline.project(x, kind, prepared, mode=mode, split_sb=split_sb)

    torch.manual_seed(38)
    if "--check" in sys.argv:
        return verify(original, Path("../model"))
    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "dtype",
            "rows",
            "variant",
            "baseline_us",
            "current_us",
            "reduction_pct",
            "wins_of_20",
            "max_rel_l2_vs_baseline",
        ]
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        for kind in ("bf16", "fp8", "nvfp4"):
            states = [state(kind) for _ in range(6)]
            sizes = [
                1,
                7,
                16,
                64,
                128,
                129,
                256,
                384,
                385,
                512,
                513,
                768,
                769,
                896,
                897,
                1024,
                1536,
                2048,
                4096,
                8192,
                16384,
            ]
            modes = [(m, fused.choose_mode(kind, m)) for m in sizes]
            modes.extend(
                (m, "split")
                for m in [1, 7, 16, 64, 128]
                if fused.choose_mode(kind, m, True) == "split"
            )
            for rows, mode in modes:
                writer.writerow(compare(kind, rows, states, mode, baseline=original))
                sys.stdout.flush()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
