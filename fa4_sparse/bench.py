"""Compare dense and online-pruned FA4 on the same Qwen-sized GQA tensors."""

import statistics
import torch
from .online import attention


def time_ms(fn):
    for _ in range(5):
        fn()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(31)]
    for event in events:
        event.record()
        fn()
    torch.cuda.synchronize()
    return statistics.median(a.elapsed_time(b) for a, b in zip(events, events[1:]))


if __name__ == "__main__":
    torch.manual_seed(42)
    print("sequence,dense_ms,sparse_ms,dense_over_sparse,relative_l2")
    for n in [1024, 4096, 8192]:
        q, k, v = [
            torch.randn(1, n, h, 256, device="cuda", dtype=torch.bfloat16)
            for h in [24, 4, 4]
        ]

        def run(sparse):
            return attention(q, k, v, causal=True, sparse=sparse)[0]

        a, b = run(False).float(), run(True).float()
        rel = (a - b).norm() / a.norm()
        dense = time_ms(lambda: run(False))
        sparse = time_ms(lambda: run(True))
        print(
            f"{n},{dense:.4f},{sparse:.4f},{dense/sparse:.3f},{rel.item():.4f}",
            flush=True,
        )
