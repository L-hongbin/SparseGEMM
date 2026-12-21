"""Check the sparse kernels independently against dense PyTorch arithmetic."""

import torch
from .pack import pack, swizzle, unswizzle, fp4_weight, fp8_scales
from .native import K, N, down
from .probe import swiglu


def decode4(p):
    table = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        device=p.device,
    )
    code = torch.stack([p & 15, p >> 4], dim=-1).flatten(-2)
    return table[code.long()]


def q4(x):
    # E2M1 ties go to the even code.
    t = x.abs()
    y = sum([t > 0.25, t >= 0.75, t > 1.25, t >= 1.75, t > 2.5, t >= 3.5, t > 5.0])
    return torch.where(x < 0, y + 8, y).to(torch.uint8)


def apply_mask(z, b):
    v = z.view(*z.shape[:-1], -1, 4, 8 // b)
    ids = (
        v.square()
        .sum(-1)
        .argsort(dim=-1, descending=True, stable=True)[..., :2]
        .sort()
        .values
    )
    mask = torch.zeros_like(v[..., 0]).scatter_(-1, ids, 1.0)
    return (v * mask[..., None]).view_as(z), ids


def check(b, m):
    x = torch.randn(m, K * 2, dtype=torch.bfloat16, device="cuda")
    x[0, :K] = 1.0
    x[0, K : K + 32] = 0.0
    x[0, K + 32 : K + 64] = -2.0
    z = swiglu(x, False).float()
    z, ids = apply_mask(z, b)
    inv = torch.tensor(17.0, device="cuda") if b == 4 else None
    a, e, sa = pack(x, b, inv)
    expected = (ids[..., 0] | (ids[..., 1] << 2)).view(m, -1, 2)
    meta = expected[..., 0] | (expected[..., 1] << 4)
    actual = e.view(-1, len(a), 16).transpose(0, 1).reshape(len(a), -1)[:m]
    assert torch.equal(meta, actual)
    assert not a[m:].count_nonzero()
    if b == 4:
        q = z.view(m, -1, 32)
        sc = (
            (q.abs().amax(-1) * inv * (1.0 / 6.0))
            .clamp(2**-9, 448)
            .to(torch.float8_e4m3fn)
            .float()
        )
        # Check both compressed values, allowing signed zeros.
        codes = q4(q * (inv / sc)[..., None])
        zr = decode4((codes[..., 0::2] | (codes[..., 1::2] << 4)).flatten(1)).view(
            m, -1, 32
        )
        zr = (zr * sc[..., None] / inv).flatten(1)
        alpha = torch.tensor(0.125, device="cuda") / inv
        w0 = torch.randint(256, (N, K // 2), dtype=torch.uint8, device="cuda")
        sc0 = torch.rand(N, K // 16, device="cuda").to(torch.float8_e4m3fn)
        w, sb = fp4_weight(w0, swizzle(sc0))
        w_pre = decode4(w0[:128]).view(128, -1, 16) * sc0[:128].float()[..., None]
        sc1 = sc0[:128].float().view(128, -1, 2).amax(-1)
        wr = decode4(w[:128]).view(128, -1, 32) * sc1[..., None]
        assert torch.equal(unswizzle(sb).float()[:128], sc1)
        ref = q4(w_pre.view_as(wr) * (1.0 / sc1.clamp_min(2**-9))[..., None])
        expected_w = (
            decode4((ref[..., 0::2] | (ref[..., 1::2] << 4)).flatten(1)).view_as(wr)
            * sc1[..., None]
        )
        torch.testing.assert_close(wr, expected_w, rtol=0, atol=0)
        wr = wr.flatten(1) * 0.125
    else:
        q = z.view(m, -1, 128)
        sc = torch.pow(
            2.0, torch.ceil(torch.log2(q.abs().amax(-1).clamp_min(1.0e-10) / 448.0))
        )
        zr = (
            (q / sc[..., None]).to(torch.float8_e4m3fn).float() * sc[..., None]
        ).flatten(1)
        sc = sc.repeat_interleave(2, dim=1)
        alpha = None
        w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16).to(
            torch.float8_e4m3fn
        )
        exp = torch.randint(123, 130, (N, K // 128), dtype=torch.uint8, device="cuda")
        sb = fp8_scales(exp.view(torch.int32).T.contiguous().T)
        wr = (
            w[:128].float().view(128, -1, 128)
            * torch.pow(2.0, exp[:128].float() - 127.0)[..., None]
        ).flatten(1)
    actual_s = unswizzle(sa)[:m]
    actual_s = (
        torch.pow(2.0, actual_s.float() - 127.0)
        if b == 8
        else actual_s.view(torch.float8_e4m3fn).float()
    )
    torch.testing.assert_close(actual_s, sc, rtol=0, atol=0)
    y = down((a, e, sa), w, sb, alpha, b, m)
    expected_y = zr @ wr.T
    err = (y[:, :128].float() - expected_y).norm() / expected_y.norm()
    assert torch.isfinite(y).all() and err < 0.004, err
    print(b, m, round(err.item(), 7), flush=True)


if __name__ == "__main__":
    torch.manual_seed(38)
    torch.backends.cuda.matmul.allow_tf32 = False
    for b in [8, 4]:
        for m in [1, 64, 129, 2048]:
            check(b, m)
