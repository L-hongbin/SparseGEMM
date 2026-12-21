"""Replay each sparse projection with different values at fixed addresses."""

import torch
from .native import K, N
from .backend import project
from .pack import fp8_scales, fp4_weight, swizzle
from .probe import graph


def check(kind):
    if kind == "fp8":
        w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16).to(
            torch.float8_e4m3fn
        )
        scale = torch.randint(122, 129, (N, K // 128), dtype=torch.uint8, device="cuda")
        state = w, fp8_scales(scale.view(torch.int32)), None, None
    elif kind == "nvfp4":
        w = torch.randint(256, (N, K // 2), dtype=torch.uint8, device="cuda")
        sf = swizzle(torch.rand(N, K // 16, device="cuda").to(torch.float8_e4m3fn))
        state = (
            *fp4_weight(w, sf),
            torch.tensor(0.125, device="cuda"),
            torch.tensor(8.0, device="cuda"),
        )
    else:
        state = torch.randn(N, K, device="cuda", dtype=torch.bfloat16), None, None, None
    for m in [1, 64, 129, 2048]:
        x = torch.randn(m, 2 * K, dtype=torch.bfloat16, device="cuda")
        g, y = graph(lambda: project(x, kind, state))
        orig = y.clone()
        x.normal_()
        g.replay()
        assert not torch.equal(orig, y)
        assert y.isfinite().all() and y.shape == (m, N)
        torch.testing.assert_close(y, project(x, kind, state), rtol=0, atol=0)
        print(kind, m, "ok", flush=True)


if __name__ == "__main__":
    torch.manual_seed(38)
    with torch.cuda.stream(torch.cuda.Stream()):
        for kind in ["bf16", "fp8", "nvfp4"]:
            check(kind)
