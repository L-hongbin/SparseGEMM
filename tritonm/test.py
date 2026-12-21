import torch, tempfile, subprocess
from pathlib import Path
from . import backend
from .backend import stage


def inputs(lengths, splits, max_s=8, ties=False, kv_dtype=torch.float8_e4m3fn):
    b = len(lengths)

    def vec(*shape):
        return torch.tensor(shape, device="cuda", dtype=torch.int32)

    q = torch.randn(b, 24, 256, device="cuda", dtype=torch.bfloat16)
    k, v = [
        torch.randn(sum(lengths), 4, 256, device="cuda").to(kv_dtype) for _ in range(2)
    ]
    if ties:
        q.zero_()
    idx = torch.randperm(len(k), device="cuda", dtype=torch.int32)
    ptr = vec(0, *lengths).cumsum(0, dtype=torch.int32)
    tmp = torch.empty(b, 24, max_s, 256, device="cuda")
    lse = torch.empty(b, 24, max_s, device="cuda")
    return (
        q,
        k,
        v,
        torch.empty_like(q),
        ptr,
        idx,
        tmp,
        lse,
        vec(*splits),
        max_s,
        1 / 16,
        1.0 if kv_dtype == torch.bfloat16 else 0.75,
        1.0 if kv_dtype == torch.bfloat16 else 1.25,
    )


def check(lengths, splits, ties=False, kv_dtype=torch.float8_e4m3fn):
    args = inputs(lengths, splits, ties=ties, kv_dtype=kv_dtype)
    q, k, v, o, ptr, idx, tmp, lse, ns, S, sm, ks, vs = args
    before = backend.calls
    backend.decode_attention_fwd(*args, page_size=64)
    assert backend.calls == before + 1
    base = 0
    for b, n in enumerate(lengths):
        ids = idx[base : base + n].long()
        base += n
        # Read the same quantized inputs. Apply top-2 only inside each group.
        scores = q[b].to(k.dtype).float().view(4, 6, 256) @ k.view(torch.uint8)[
            ids
        ].view(k.dtype).float().permute(1, 2, 0)
        scores = scores * sm * ks
        x = torch.nn.functional.pad(scores, (0, (-n) % 4), value=-torch.inf).reshape(
            4, 6, -1, 4
        )
        keep = x.argsort(dim=-1, descending=True, stable=True)[..., :2]
        pruned = (
            torch.full_like(x, -torch.inf)
            .scatter_(-1, keep, x.gather(-1, keep))
            .reshape(4, 6, -1)[..., :n]
        )
        ref = (
            pruned.softmax(-1)
            @ v.view(torch.uint8)[ids].view(v.dtype).float().transpose(0, 1)
            * vs
        )
        err = (o[b].float() - ref.reshape(24, 256)).norm() / ref.norm()
        print(n, splits[b], ties, round(err.item(), 6), flush=True)
        assert err < (0.009 if kv_dtype == torch.bfloat16 else 0.045)
        part = ((n + splits[b] * 32 - 1) // (splits[b] * 32)) * 32
        for i, start in enumerate(range(0, n, part)):
            torch.testing.assert_close(
                lse[b, :, i],
                pruned[..., start : start + part].logsumexp(-1).flatten(),
                atol=2e-5,
                rtol=1e-5,
            )
    options = {}
    if backend.TILE == 128 and backend.WIDE and 32 <= len(q) <= 64:
        options["wide"] = True
    ker = stage(
        q,
        k,
        v,
        ptr,
        idx,
        tmp,
        lse,
        ns,
        sm * ks,
        **options,
    )
    return ker


def sass(ker, *, wide=False):
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "s.cubin"
        p.write_bytes(ker.asm["cubin"])
        asm = subprocess.check_output(["cuobjdump", "-sass", str(p)], text=True)
    native = "tcgen05.mma.sp" in ker.asm["ptx"]
    bf16 = "tcgen05.mma.sp.cta_group::1.kind::f16" in ker.asm["ptx"]
    instruction = "UTCHMMA" if bf16 else "UTCQMMA"
    if native:
        import re

        desc = "0x8410494" if bf16 else "0x8410014"
        regs = set(re.findall(r"UMOV (UR\d+), " + desc + " ", asm))
        sparse_ops = [
            l.strip()
            for l in asm.splitlines()
            if instruction + " tmem[" in l
            and any("idesc[" + r + "]" in l for r in regs)
        ]
        assert len(sparse_ops) == (2 if bf16 else 1) * (2 if wide else 1), (
            regs,
            sparse_ops,
        )
        assert "HMMA.SP" not in asm
        if bf16:
            assert "kind::f8f6f4" not in ker.asm["ptx"]
        print(desc, *sparse_ops, sep="\n")
    for code, mark in [
        (ker.asm["ptx"], "tcgen05.mma.sp" if native else "mma.sp.sync"),
        (asm, instruction if native else "HMMA.SP"),
    ]:
        hits = [line.strip() for line in code.splitlines() if mark in line]
        print(len(hits), hits[0])
    print("registers", ker.n_regs, "spills", ker.n_spills)


if __name__ == "__main__":
    torch.manual_seed(21)
    check([1, 2, 3, 4, 31, 32, 33, 63, 64, 65], [1, 1, 1, 1, 2, 2, 2, 3, 4, 1], True)
    sass(check([17, 67, 129, 511, 4097, 65535], [2, 3, 1, 4, 7, 8]))
