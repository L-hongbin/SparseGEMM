import torch
from .paged import paged
from .split import split_decode
from .compare_tritonm import times


def case(ns, ss):
    b = len(ns)
    device = "cuda"
    w = (max(ns) + 127) // 128
    table = torch.randperm(b * w, device=device, dtype=torch.int32).view(b, w)
    n = torch.tensor(ns, device=device, dtype=torch.int32)
    q = torch.randn(b, 24, 256, device=device, dtype=torch.bfloat16)
    k, v = [
        torch.randn(b * w, 128, 4, 256, device=device).to(torch.float8_e4m3fn)
        for _ in range(2)
    ]
    cu = torch.arange(b + 1, device=device, dtype=torch.int32)
    ref = paged(q, k, v, table, n, cu, 1).float()
    fns = [lambda: paged(q, k, v, table, n, cu, 1)]
    for s in ss:
        f = lambda s=s: split_decode(q, k, v, table, n, s)
        err = (
            ((f().float() - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1))
            .max()
            .item()
        )
        print("err", ns, s, err, flush=True)
        assert err < 0.05
        fns.append(f)
    print("us", ns, [1] + ss, times(fns, 8), flush=True)


if __name__ == "__main__":
    torch.manual_seed(37)
    with torch.cuda.stream(torch.cuda.Stream()):
        for ns in (
            [1, 3, 129, 4101],
            [128],
            [4096],
            [16384],
            [65536],
            [4096] * 4,
            [4096] * 8,
        ):
            case(ns, [2, 4, 8, 16])
