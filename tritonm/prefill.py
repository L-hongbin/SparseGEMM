import torch
from . import backend


def case(lengths, prefixes, dtype=torch.bfloat16, kv_dtype=torch.float8_e4m3fn):
    ks, vs = (1.0, 1.0) if kv_dtype == torch.bfloat16 else (0.75, 1.25)
    n, prefix = sum(lengths), sum(prefixes)
    q = torch.randn(n, 24, 256, device="cuda", dtype=dtype)
    k, v = [torch.randn(n, 4, 256, device="cuda", dtype=q.dtype) for _ in range(2)]
    kb, vb = [
        torch.randn(prefix + 1, 4, 256, device="cuda").to(kv_dtype) for _ in range(2)
    ]
    o = torch.empty_like(q)

    def ptr(values):
        return torch.tensor([0, *values], device="cuda", dtype=torch.int32).cumsum(
            0, dtype=torch.int32
        )

    idx = torch.randperm(prefix, device="cuda", dtype=torch.int32)
    before = backend.prefills
    backend.extend_attention_fwd(
        q,
        k,
        v,
        o,
        kb,
        vb,
        ptr(lengths),
        ptr(prefixes),
        idx,
        None,
        True,
        None,
        max(lengths),
        ks,
        vs,
    )
    assert backend.prefills == before + 1

    for rows in zip(
        q.split(lengths),
        k.split(lengths),
        v.split(lengths),
        o.split(lengths),
        idx.split(prefixes),
        strict=True,
    ):
        check_reference(kb, vb, *rows, ks, vs)


def check_reference(kb, vb, q, k, v, o, idx, ks, vs):
    n, prefix = len(q), len(idx)

    def full(buf, x, s):
        a = buf.view(torch.uint8)[idx.long()].view(buf.dtype).float()
        b = (x.float() / s).to(buf.dtype).float()
        return torch.cat([a, b], 0).transpose(0, 1).repeat_interleave(6, 0) * s

    scores = (
        q.to(kb.dtype).float().transpose(0, 1) @ full(kb, k, ks).transpose(1, 2) / 16
    )
    scores.masked_fill_(
        torch.ones_like(scores, dtype=torch.bool).triu(prefix + 1), -torch.inf
    )
    x = torch.nn.functional.pad(
        scores, (0, (-(prefix + n)) % 4), value=-torch.inf
    ).reshape(24, n, -1, 4)
    keep = x.argsort(dim=-1, descending=True, stable=True)[..., :2]
    pruned = (
        torch.full_like(x, -torch.inf)
        .scatter_(-1, keep, x.gather(-1, keep))
        .reshape(24, n, -1)[..., : prefix + n]
    )
    ref = (pruned.softmax(-1) @ full(vb, v, vs)).transpose(0, 1)
    err = (o.float() - ref).norm() / ref.norm()
    print(n, prefix, err.item())
    assert err < (0.009 if kb.dtype == torch.bfloat16 else 0.04)


if __name__ == "__main__":
    torch.manual_seed(42)
    for n, p in [(1, 0), (17, 3), (64, 65), (129, 127), (257, 0)]:
        case([n], [p])
    for dtype in (torch.bfloat16, torch.float16):
        case([1, 191, 64, 257], [128, 0, 7, 129], dtype)
