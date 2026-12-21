"""PackGQA should preserve results at the same KV split boundaries, even for empty partitions."""

import torch
from .tuning import split_pack, split_decode
from fa4_sparse.paged import paged


def check(s, lengths):
    b = len(lengths)
    w = (max(lengths) + 127) // 128
    q = torch.randn(b, 24, 256, device="cuda", dtype=torch.bfloat16)
    k, v = [
        torch.randn(b * w, 128, 4, 256, device="cuda").to(torch.float8_e4m3fn)
        for _ in range(2)
    ]
    table = torch.randperm(b * w, device="cuda", dtype=torch.int32).view(b, w)
    n = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    args = (q, k, v, table, n)
    cu = torch.arange(b + 1, device="cuda", dtype=torch.int32)

    def run():
        return split_pack(*args, s)

    run()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        out = run()
    for replay in range(2):
        if replay:
            n.copy_(torch.clamp(n.roll(1) - 5, min=1))
            table.copy_(table.flip(1))
            q.normal_()
        g.replay()
        plain = split_decode(*args, s)
        ref = paged(*args, cu, 1).float()
        err = (
            ((out.float() - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1))
            .max()
            .item()
        )
        print(b, s, replay, torch.equal(out, plain), err, sep=",", flush=True)
        assert torch.equal(out, plain) and err < 0.06


if __name__ == "__main__":
    torch.manual_seed(17)
    print("batch,splits,replay,bit_equal_to_same_splits,max_relative_l2_vs_default")
    with torch.cuda.stream(torch.cuda.Stream()):
        check(32, [65536])
        check(32, [4097, 253, 129, 1])
        check(4, [4096, 1025, 120, 65, 313, 512, 129, 2])
        check(2, [4096, 771, 129, 127] * 4)
