"""Numerical gate for decode implementations, same inputs for all paths."""

import torch, json
from .bench_tuned import load, silu_and_mul
from .paths import ROOT
from . import low, tuned


def check(kind):
    results = []
    for layer in range(64):
        gate, down = load(kind, layer)
        gs = tuned.prepare(gate, 1)
        ds = tuned.prepare(down, 2)
        for n in [1, 17, 64]:
            x = torch.randn((n, 5120), device="cuda", dtype=torch.bfloat16)
            gu = low.project(x, gate)
            actual = tuned.project(x, gs)
            assert torch.equal(actual, gu), (kind, n, layer)
            ref = low.project(silu_and_mul(gu), down)
            z = tuned.project(actual, ds, fuse=True, fp32=True)
            err = ((z.float() - ref.float()).norm() / ref.float().norm()).item()
            assert err < 0.01, (kind, n, layer, err)
            results.append(dict(layer=layer, rows=n, relative_l2=err))
        if layer % 16 == 15:
            print(kind, layer + 1, max(r["relative_l2"] for r in results), flush=True)
    (ROOT / f"weight_sparse/checks_tuned_{kind}.json").write_text(
        json.dumps(results, indent=2)
    )


if __name__ == "__main__":
    torch.manual_seed(38)
    for kind in ("fp8", "nvfp4"):
        check(kind)
