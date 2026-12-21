"""Single BF16 language MLP with checkpoint weights and synthetic hidden states."""

import csv
import json
from pathlib import Path
from statistics import median
import sys
import torch
from safetensors import safe_open
from .probe import pack, swiglu, graph


def weights(root):
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def get(name):
        key = f"model.language_model.layers.32.mlp.{name}_proj.weight"
        with safe_open(root / index[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key).to("cuda")

    return torch.cat([get("gate"), get("up")]), get("down")


def bench(m, gu, w):
    x = torch.randn(m, 5120, device="cuda", dtype=torch.bfloat16)

    def dense():
        return swiglu(x @ gu.T, False) @ w.T

    def sparse():
        return torch._cslt_sparse_mm(pack(x @ gu.T), w.T)

    ga, a = graph(dense)
    gb, b = graph(sparse)
    masked = swiglu(x @ gu.T, True)
    torch.testing.assert_close(
        torch._cslt_sparse_mm(torch._cslt_compress(masked), w.T), b, atol=0, rtol=0
    )
    ref = (masked @ w.T).float()
    err = ((b.float() - ref).norm() / ref.norm()).item()
    assert err < 0.01, err
    # Synthetic-input distortion only, not a model quality metric.
    diff = ((b.float() - a.float()).norm() / a.float().norm()).item()
    torch.cuda.synchronize()
    rows = []
    for i in range(27):
        pair = [0.0, 0.0]
        for j in [0, 1, 1, 0] if i % 2 == 0 else [1, 0, 0, 1]:
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            (ga, gb)[j].replay()
            end.record()
            end.synchronize()
            pair[j] += start.elapsed_time(end) * 500
        if i >= 3:
            rows.append(pair)
    old, new = map(median, zip(*rows))
    return [
        m,
        round(old, 2),
        round(new, 2),
        round(100 * (1 - new / old), 2),
        sum(y < x for x, y in rows),
        round(err, 6),
        round(diff, 5),
    ]


if __name__ == "__main__":
    torch.manual_seed(38)
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../model/Qwen3.8-27B")
    with torch.cuda.stream(torch.cuda.Stream()):
        gu, w = weights(root)
        writer = csv.writer(sys.stdout)
        writer.writerow(
            "tokens,dense_mlp_us,fused_sparse_mlp_us,reduction_pct,faster_rounds_of_24,rel_l2_vs_masked,synthetic_rel_l2_vs_dense".split(
                ","
            )
        )
        for m in [64, 128, 512, 1024, 2048, 4096, 8192]:
            writer.writerow(bench(m, gu, w))
            sys.stdout.flush()
