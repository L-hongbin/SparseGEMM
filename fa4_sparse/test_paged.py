import torch
from .online import attention
from .paged import paged


def case(ms, ns, scaled, dtype=torch.float8_e4m3fn):
    print("paged", dtype)
    device = "cuda"

    def ints(x):
        return torch.tensor(x, device=device, dtype=torch.int32)

    cu = ints([0, *ms]).cumsum(0, dtype=torch.int32)
    lengths = ints(ns)
    b = len(ms)
    pages = (max(ns) + 127) // 128
    table = torch.randperm(b * pages, device=device, dtype=torch.int32).view(b, pages)
    q = torch.randn(sum(ms), 24, 256, device=device, dtype=torch.bfloat16)
    k, v = [
        torch.randn(b * pages, 128, 4, 256, device=device).to(dtype) for _ in range(2)
    ]
    ks, vs = [
        torch.rand(b, 4, device=device) * 0.4 + 0.65 if scaled else None
        for _ in range(2)
    ]
    o = torch.empty_like(q)
    r = paged(q, k, v, table, lengths, cu, max(ms), out=o, k_scale=ks, v_scale=vs)
    assert r.data_ptr() == o.data_ptr()
    for i, (m, n) in enumerate(zip(ms, ns)):

        def get(x):
            return (
                x.view(torch.uint8)[table[i].long()]
                .view(k.dtype)
                .view(1, -1, 4, 256)[:, :n]
            )

        a = sum(ms[:i])
        ref = attention(
            q[None, a : a + m].to(k.dtype),
            get(k),
            get(v),
            causal=True,
            k_descale=ks[i : i + 1] if scaled else None,
            v_descale=vs[i : i + 1] if scaled else None,
        )[0][0]
        err = (o[a : a + m].float() - ref.float()).norm() / ref.float().norm()
        print(m, n, scaled, err.item(), flush=True)
        assert err < 0.005


if __name__ == "__main__":
    torch.manual_seed(42)
    case([1, 1, 1], [1, 129, 4097], False)
    case([3, 147, 258], [99, 147, 541], True)
    case([129, 3], [261, 129], False, torch.bfloat16)
    case([1], [4096], False, torch.bfloat16)
    case([1] * 8, [1, 7, 127, 130, 212, 388, 511, 1024], False, torch.bfloat16)


def replay(b, split, dtype=torch.float8_e4m3fn):
    # Change the physical page mapping and sequence lengths between replays.
    dev = "cuda"
    q = torch.randn(b, 24, 256, device=dev, dtype=torch.bfloat16)
    k, v = [torch.randn(b * 32, 128, 4, 256, device=dev).to(dtype) for _ in range(2)]
    table = torch.arange(b * 32, device=dev, dtype=torch.int32).view(b, 32)
    lengths = torch.full((b,), 128, device=dev, dtype=torch.int32)
    cu = torch.arange(b + 1, device=dev, dtype=torch.int32)

    def run():
        return paged(q, k, v, table, lengths, cu, 1, split=split)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        y = run()
    for n in (1, 127, 129, 2051, 4096):
        q.normal_()
        table.copy_(table.flip(1))
        lengths.copy_(
            (n - torch.arange(b, device=dev, dtype=torch.int32) * 7).clamp_min(1)
        )
        graph.replay()
        ref = paged(q, k, v, table, lengths, cu, 1, pack=False)
        err = (
            (
                (y.float() - ref.float()).flatten(1).norm(dim=1)
                / ref.float().flatten(1).norm(dim=1)
            )
            .max()
            .item()
        )
        print("replay", dtype, b, n, split, err, flush=True)
        assert err < (0.05 if split else 0.005)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        replay(8, False)
        replay(4, True)
        replay(8, False, torch.bfloat16)
        replay(4, True, torch.bfloat16)
