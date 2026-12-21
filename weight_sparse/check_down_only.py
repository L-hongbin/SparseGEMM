"""Validate and benchmark a checkpoint with only MLP down_proj pruned."""

import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from backend import compress, project


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "model/Qwen3.8-27B"
DEST = SOURCE.with_name(SOURCE.name + "-BF16-MLP-Down-SparseGPT-2of4")
INDEX = json.loads((DEST / "model.safetensors.index.json").read_text())["weight_map"]
PREFIX = "model.language_model."


def load(i, name, root):
    key = f"{PREFIX}layers.{i}.mlp.{name}_proj.weight"
    with safe_open(root / INDEX[key], framework="pt") as f:
        return f.get_tensor(key).cuda()


def time_ms(fn, warmup=10, rounds=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    values = []
    for _ in range(rounds):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        values.append(a.elapsed_time(b) * 1000)
    return statistics.median(values[2:])


def main():
    changed = 0
    unchanged = 0
    groups = []
    for i in range(64):
        for name in ("gate", "up", "down"):
            key = f"{PREFIX}layers.{i}.mlp.{name}_proj.weight"
            with safe_open(SOURCE / INDEX[key], framework="pt") as src, safe_open(
                DEST / INDEX[key], framework="pt"
            ) as dst:
                a, b = src.get_tensor(key), dst.get_tensor(key)
            if name == "down":
                assert not torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                assert b.view(-1, 4).count_nonzero(1).max().item() <= 2
                groups.extend(b.view(-1, 4).count_nonzero(1).tolist())
                changed += 1
            else:
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                unchanged += 1
    assert changed == 64 and unchanged == 128

    report = {"changed_down_proj": changed, "unchanged_gate_up_proj": unchanged}
    for n in (1, 64, 257):
        x = torch.randn(n, 5120, device="cuda", dtype=torch.bfloat16)
        gate, up, down = (load(0, p, DEST) for p in ("gate", "up", "down"))
        dense_mid = F.silu(F.linear(x, gate)) * F.linear(x, up)
        # The packed down path is the exact path used by weight_sparse.backend.
        packed = compress(down)
        dense = lambda: F.linear(dense_mid, down)
        sparse = lambda: project(dense_mid.contiguous(), packed)
        dense_y, sparse_y = dense(), sparse()
        rel = (sparse_y.float() - dense_y.float()).norm() / dense_y.float().norm()
        dense_us = time_ms(dense)
        sparse_us = time_ms(sparse)
        report[str(n)] = dict(
            dense_down_us=dense_us,
            sparse_down_us=sparse_us,
            speedup=dense_us / sparse_us,
            relative_l2=float(rel),
        )
    report["groups_by_nnz"] = {
        str(k): groups.count(k) for k in sorted(set(groups))
    }
    print(json.dumps(report, indent=2))
    (ROOT / "weight_sparse/check_down_only.json").write_text(
        json.dumps(report, indent=2)
    )


if __name__ == "__main__":
    torch.manual_seed(38)
    main()
