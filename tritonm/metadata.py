"""Verify all six position pairs in one tile with V as an identity matrix."""

import itertools
import torch
from .test import inputs
from .backend import stage


def check(kv_dtype=torch.float8_e4m3fn, *, wide=False):
    n = 128 if wide else 64
    torch.manual_seed(17)
    q, k, v, o, ptr, idx, tmp, lse, ns, *_ = inputs([n], [1], 1, kv_dtype=kv_dtype)
    q.zero_()
    q[:, :, :6] = torch.eye(6, device=q.device).repeat(4, 1)
    pattern = torch.full((n, 4, 256), -8.0, device=q.device)
    for h in range(4):
        for group in range(n // 4):
            for row, pair in enumerate(itertools.combinations(range(4), 2)):
                for i, j in enumerate(pair):
                    pattern[group * 4 + j, h, row] = i + (group + h) % 3
    k.copy_(pattern[idx.argsort()])
    eye = torch.eye(n, 256, device=q.device)
    v.copy_(eye[idx.argsort(), None, :].expand(-1, 4, -1))
    options = {"wide": True} if wide else {}
    stage(q, k, v, ptr, idx, tmp, lse, ns, 1.0, **options)
    scores = pattern[:, :, :6].permute(1, 2, 0).reshape(24, n)
    p = torch.where(scores >= 0, (scores - 3.0).exp(), 0.0)
    ref = (p * 256).to(k.dtype).float() / (256.0 * p.sum(-1, keepdim=True))
    torch.testing.assert_close(tmp[0, :, 0, :n], ref, atol=1e-6, rtol=1e-5)
    assert tmp[0, :, 0, n:].count_nonzero() == 0
    print(
        f"Verified 6 position pairs x 4 KV heads x {n//4} groups, identity V, shuffled slots."
    )


if __name__ == "__main__":
    check()
