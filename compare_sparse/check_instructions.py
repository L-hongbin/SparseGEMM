"""Check final balanced decode binaries and compare live-row packing to full packing."""

import os, tempfile
from pathlib import Path
import torch


def main():
    with tempfile.TemporaryDirectory() as path:
        os.environ["CUTE_DSL_KEEP_CUBIN"] = "1"
        os.environ["CUTE_DSL_DUMP_DIR"] = path
        from tritonm.test import inputs, sass
        from tritonm.native import stage
        from fa4_sparse.paged import paged_forward
        from fa4_sparse.verify_sass import verify

        torch.manual_seed(30)
        for dtype in (torch.float8_e4m3fn, torch.bfloat16):
            q, k, v, o, ptr, idx, tmp, lse, s, *_ = inputs(
                [4096] * 64, [4] * 64, 8, kv_dtype=dtype
            )
            print("tritonm", dtype, flush=True)
            sass(stage(q, k, v, ptr, idx, tmp, lse, s, 1 / 16, balanced=True))
            a = (
                q.to(dtype).unsqueeze(1),
                k.view(-1, 128, 4, 256),
                v.view(-1, 128, 4, 256),
            )
            ns = torch.randint(1, 4097, (64,), device="cuda", dtype=torch.int32)
            t = torch.randperm(len(k) // 128, device="cuda", dtype=torch.int32).view(
                64, 32
            )

            def call(compact):
                return paged_forward(dtype == torch.float8_e4m3fn, decode_only=compact)(
                    *a,
                    seqused_k=ns,
                    max_seqlen_q=1,
                    max_seqlen_k=4096,
                    page_table=t,
                    causal=False,
                    pack_gqa=True,
                    num_splits=1,
                    softmax_scale=1 / 16,
                    return_lse=True
                )[:2]

            ref = call(False)
            fast = call(True)
            assert all(torch.equal(x, y) for x, y in zip(ref, fast))
            print("FA4_sparse", dtype, "O and LSE bit equal", flush=True)
        ops = set()
        for file in Path(path).rglob("*.cubin"):
            if any(
                f"FlashAttentionForwardSm100_True_{fp8}_True_True_TrueFlashAttentionForwardSm100"
                in file.name
                for fp8 in (True, False)
            ):
                ops.update(verify(file))
        assert all(
            any(op.startswith(kind) for op in ops) for kind in ["UTCQMMA", "UTCHMMA"]
        ), ops


if __name__ == "__main__":
    main()
