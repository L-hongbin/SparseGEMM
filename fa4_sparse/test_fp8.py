"""FP8 error relative to FP32 attention on the same dequantized inputs."""

import torch
from .online import attention, FP8
from .test_online import reference


def run(d, dtype, m, n, g, causal, scaled, sparse):
    batch = 2 if scaled else 1
    h = 2 if scaled else 4
    q, k, v = [
        torch.randn(batch, length, heads, d, device="cuda").to(dtype)
        for length, heads in [(m, h * g), (n, h), (n, h)]
    ]
    args = {}
    ref = [q.float(), k.float(), v.float()]
    if scaled:
        for i, name in enumerate(("q_descale", "k_descale", "v_descale")):
            descale = torch.rand(batch, h, device="cuda") + 0.5
            args[name] = descale
            if i == 0:
                descale = descale.repeat_interleave(g, 1)
            ref[i] *= descale[:, None, :, None]
    out, lse = attention(q, k, v, causal=causal, sparse=sparse, return_lse=True, **args)
    expected, logs = reference(*ref, causal, sparse)
    rel = ((out.float() - expected).norm() / expected.norm()).item()
    err = (lse - logs).nan_to_num().abs().max().item()
    print(d, dtype, m, n, g, causal, scaled, sparse, rel, err, sep=",", flush=True)
    assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()
    assert rel < (0.04 if dtype == FP8[0] else 0.08)
    torch.testing.assert_close(lse, logs, rtol=1e-4, atol=3e-4)


def test_fp8():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        import unittest

        raise unittest.SkipTest("requires SM100")
    torch.manual_seed(44)
    print("dim,dtype,q_len,kv_len,gqa,causal,scaled,sparse,relative_l2,max_abs_lse")
    for dtype in FP8:
        for d in (256, 128, 64):
            run(d, dtype, 257, 389, 2, True, True, True)
            run(d, dtype, 39, 133, 2, False, True, True)
        for sparse in (True, False):
            run(256, dtype, 1, 4097, 6, True, False, sparse)
            run(256, dtype, 259, 129, 2, True, True, sparse)


if __name__ == "__main__":
    test_fp8()
