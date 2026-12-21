"""Probe installed FA4 directly, without importing the local sparse dispatch."""

import sys
import torch
from flash_attn.cute.interface import flash_attn_func, _flash_attn_fwd

torch.manual_seed(42)
d = int(sys.argv[1])
for dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
    q, k, v = [
        torch.randn(1, n, h, d, device="cuda").to(dtype)
        for n, h in [(257, 4), (389, 2), (389, 2)]
    ]
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.float().transpose(1, 2),
        k.float().transpose(1, 2).repeat_interleave(2, 1),
        v.float().transpose(1, 2).repeat_interleave(2, 1),
        attn_mask=torch.ones(257, 389, dtype=torch.bool, device="cuda").tril(132),
    ).transpose(1, 2)
    for scale in (False, True):
        try:
            kw = dict(causal=True, pack_gqa=False, num_splits=1)
            if scale:
                s = torch.ones(1, 2, device="cuda")
                o = _flash_attn_fwd(
                    q, k, v, q_descale=s, k_descale=s, v_descale=s, **kw
                )[0]
            else:
                o = flash_attn_func(q, k, v, **kw)[0]
            print(
                d,
                dtype,
                "descale",
                scale,
                "output",
                o.dtype,
                "rel_l2",
                ((o.float() - ref).norm() / ref.norm()).item(),
                flush=True,
            )
        except Exception as e:
            print(
                d, dtype, "descale", scale, type(e).__name__, str(e)[:250], flush=True
            )
