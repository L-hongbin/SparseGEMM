import torch
from .online import attention


def reference(q, k, v, causal, sparse=True):
    q, k, v = [x.transpose(1, 2).float() for x in (q, k, v)]
    g = q.shape[1] // k.shape[1]
    k, v = [x.repeat_interleave(g, 1) for x in (k, v)]
    m, n = q.shape[2], k.shape[2]
    s = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
    if causal:
        mask = torch.ones(m, n, device=q.device, dtype=torch.bool).triu(n - m + 1)
        s.masked_fill_(mask, -torch.inf)
    if not sparse:
        return (s.softmax(-1).nan_to_num() @ v).transpose(1, 2), s.logsumexp(-1)
    groups = torch.nn.functional.pad(s, (0, -n % 4), value=-torch.inf).unflatten(
        -1, (-1, 4)
    )
    idx = groups.argsort(dim=-1, descending=True, stable=True)[..., :2]
    keep = torch.full_like(groups, -torch.inf).scatter_(-1, idx, groups.gather(-1, idx))
    s = keep.flatten(-2)[..., :n]
    return (s.softmax(-1).nan_to_num() @ v).transpose(1, 2), s.logsumexp(-1)


def check(m, n, d, causal, g=1, ties=False, dtype=torch.bfloat16):
    q, k, v = [
        torch.randn(1, l, h, d, dtype=dtype, device="cuda")
        for l, h in [(m, 2 * g), (n, 2), (n, 2)]
    ]
    if ties:
        q.zero_()
    out, lse = attention(q, k, v, causal=causal, return_lse=True)
    ref, logs = reference(q, k, v, causal)
    print(
        m,
        n,
        d,
        causal,
        g,
        ties,
        dtype,
        (out - ref).abs().max().item(),
        (lse - logs).nan_to_num().abs().max().item(),
        flush=True,
    )
    torch.testing.assert_close(lse, logs, atol=3e-4, rtol=1e-4)
    torch.testing.assert_close(out.float(), ref, atol=0.012, rtol=0.01)


def test_online():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        import unittest

        raise unittest.SkipTest("requires SM100")

    torch.manual_seed(123)
    check(129, 259, 256, True, 2)
    check(3, 7, 256, False, ties=True)
    check(129, 129, 64, True)
    check(3, 7, 64, False, ties=True)
    check(257, 389, 128, True, 4)
    check(19, 13, 128, True, 2)
    check(17, 513, 128, False, 2, dtype=torch.float16)
    check(1, 1, 64, True)
    check(35, 513, 256, True, 6)
    check(513, 519, 128, False, 1)
    check(1, 257, 256, True, 6, ties=True)
    # A dense call before and after sparse dispatch must be identical.
    for d in [64, 256]:
        q, k, v = torch.randn(3, 1, 33, 2, d, device="cuda", dtype=torch.bfloat16)
        a = attention(q, k, v, sparse=False)[0]
        b = attention(q, k, v)[0]
        c = attention(q, k, v, sparse=False)[0]
        assert torch.equal(a, c) and not torch.equal(a, b)

    # Each query produces one of the 256 possible four-key score patterns.
    # Identity V exposes both selected indices directly in the output.
    levels = torch.tensor([-2.0, -1.0, 0.0, 1.0], device="cuda", dtype=torch.bfloat16)
    q = torch.zeros(1, 256, 1, 256, device="cuda", dtype=levels.dtype)
    q[0, :, 0, :4] = torch.cartesian_prod(*([levels] * 4))
    k = torch.eye(4, 256, device="cuda", dtype=levels.dtype)[None, :, None, :]
    got = attention(q, k, k)[0]
    expected = reference(q, k, k, False)[0]
    assert torch.equal(got != 0, expected != 0)
    print("All 256 selection patterns passed.")


if __name__ == "__main__":
    test_online()
