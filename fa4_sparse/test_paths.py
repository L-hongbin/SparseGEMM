"""Compare hardware PV with the original masked dense path across many tiles."""

import torch
from .online import FP8, attention


def test_paths():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        import unittest

        raise unittest.SkipTest("requires SM100")
    torch.manual_seed(847)
    print("dtype,dim,q_len,kv_len,max_abs_lse,relative_l2")
    for dtype in (torch.bfloat16, torch.float16, *FP8):
        for d in (256, 128):
            for m, n in [(1025, 4099), (1, 65535)]:
                q, k, v = [
                    torch.randn(1, l, h, d, device="cuda", dtype=torch.bfloat16).to(
                        dtype
                    )
                    for l, h in [(m, 24), (n, 4), (n, 4)]
                ]
                out, lse = attention(q, k, v, causal=True, return_lse=True)
                ref, logs = attention(
                    q, k, v, causal=True, native=False, return_lse=True
                )
                rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
                print(
                    dtype,
                    d,
                    m,
                    n,
                    (lse - logs).abs().max().item(),
                    rel,
                    sep=",",
                    flush=True,
                )
                torch.testing.assert_close(lse, logs, atol=0.001, rtol=0.0002)
                assert rel < 0.01


if __name__ == "__main__":
    test_paths()
