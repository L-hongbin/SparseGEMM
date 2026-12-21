import torch
from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_with_kvcache

for dtype in (torch.bfloat16, torch.float8_e4m3fn):
    for n in (1, 32):
        q = torch.zeros(n, 24, 256, device="cuda", dtype=dtype)
        kv = torch.zeros(2, 128, 4, 256, device="cuda", dtype=dtype)

        def ints(x):
            return torch.tensor(x, dtype=torch.int32, device="cuda")

        try:
            flash_attn_with_kvcache(
                q,
                kv,
                kv,
                cache_seqlens=ints([77]),
                page_table=ints([[0]]),
                cu_seqlens_q=ints([0, n]),
                max_seqlen_q=n,
                causal=True,
            )
            torch.cuda.synchronize()
            print(dtype, n, "ok")
        except Exception as e:
            print(dtype, n, type(e).__name__, str(e)[:175])
