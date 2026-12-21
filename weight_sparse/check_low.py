"""Check compressed values, metadata, scale handling and actual B200 kernel launches."""

import sys, json, collections, torch, time
from pathlib import Path
from safetensors import safe_open
from . import low
from .paths import ROOT, quant_paths
from mlp_sparse.pack import unswizzle

F8 = torch.float8_e4m3fn
OUT = ROOT / "weight_sparse"


def decode(x, sf, bits, glob=None):
    m = len(x)
    if bits == 8:
        scale = (sf.int() << 23).view(torch.float32)
        return (x.view(F8).float().view(m, -1, 64) * scale[:, :, None]).view(m, -1)
    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        device=x.device,
    )
    code = torch.stack([x & 15, x >> 4], 2).long()
    return (lut[code].view(m, -1, 32) * sf.view(F8).float()[:, :, None] * glob).view(
        m, -1
    )


def validate(kind, smoke=False, optimized=False):
    from . import tuned

    torch.manual_seed(38)
    torch.set_float32_matmul_precision("highest")
    bits = 8 if kind == "fp8" else 4
    src, stage, dest = quant_paths(kind)
    root = stage if smoke and not dest.exists() else dest
    idx = "model.safetensors.index.json"
    assert (root / idx).read_bytes() == (src / idx).read_bytes()
    index = json.loads((root / idx).read_text())["weight_map"]

    def read(key):
        with safe_open(root / index[key], framework="pt") as f:
            return f.get_tensor(key).cuda()

    changed = unchanged = 0
    groups = collections.Counter()
    if not smoke:
        for name in sorted(set(index.values())):
            with safe_open(src / name, framework="pt") as f, safe_open(
                root / name, framework="pt"
            ) as g:
                assert f.keys() == g.keys()
                for key in f.keys():
                    a, b = f.get_tensor(key).cuda(), g.get_tensor(key).cuda()
                    assert a.shape == b.shape and a.dtype == b.dtype
                    if (
                        key.startswith("model.language_model.layers.")
                        and ".mlp." in key
                        and key.endswith(
                            (
                                ".weight",
                                ".weight_scale_inv",
                                ".weight_scale",
                                ".weight_scale_2",
                            )
                        )
                    ):
                        if key.endswith(".weight"):
                            changed += 1
                            nz = (
                                b.view(torch.uint8) & (127 if bits == 8 else 119)
                            ) != 0
                            assert nz.view(-1, 4).sum(1).max() <= 2
                            groups.update(
                                dict(
                                    enumerate(
                                        nz.view(-1, 4)
                                        .sum(1)
                                        .bincount(minlength=3)
                                        .tolist()
                                    )
                                )
                            )
                    else:
                        assert torch.equal(
                            a.reshape(-1).view(torch.uint8),
                            b.reshape(-1).view(torch.uint8),
                        ), key
                        unchanged += 1
        print(time.ctime(), changed, unchanged, groups, flush=True)
        assert changed == 192
    errors = []
    for i in range(1 if smoke else 64):
        for names in [("gate", "up"), ("down",)]:
            keys = [
                "model.language_model.layers." + str(i) + ".mlp." + p + "_proj."
                for p in names
            ]

            def cat(s):
                return torch.cat([read(k + s).view(torch.uint8) for k in keys])

            raw = cat("weight")
            if bits == 8:
                scale = torch.cat([read(k + "weight_scale_inv").float() for k in keys])
                sf = (
                    (scale.view(torch.int32) >> 23)
                    .byte()
                    .repeat_interleave(128, 0)
                    .repeat_interleave(2, 1)
                )
                assert torch.equal(
                    scale, (sf[::128, ::2].int() << 23).view(torch.float32)
                )
                inv = alpha = glob = None
            else:
                scale = cat("weight_scale")
                assert torch.equal(scale[:, ::2], scale[:, 1::2])
                sf = scale[:, ::2].contiguous()
                glob = read(keys[0] + "weight_scale_2")
                assert all(torch.equal(glob, read(k + "weight_scale_2")) for k in keys)
                xscale = torch.stack([read(k + "input_scale") for k in keys]).max()
                alpha = glob * xscale
                inv = xscale.reciprocal()
            state = low.pack(raw, sf, bits, alpha, inv)
            if optimized:
                split = names == ("down",)
                prepared = tuned.prepare(state, 2 if split else 1)
            w = decode(raw, sf, bits, glob)
            for n in [1, 64, 257]:
                x = torch.randn(n, w.shape[1], device="cuda", dtype=torch.bfloat16)
                b, sb = low.quantize(x, bits, inv)
                z = decode(b, unswizzle(sb), bits, None if bits == 8 else xscale)
                if optimized and n <= 64:
                    result = tuned.project(x, prepared, fp32=split)
                else:
                    result = low.gemm(state, b, sb, n)
                ref = torch.nn.functional.linear(z[:n], w).bfloat16()
                rel = (
                    (result.float() - ref.float()).norm() / ref.float().norm()
                ).item()
                if i == 0:
                    print(kind, i, n, names, rel, flush=True)
                assert rel < 0.005, (i, n, names, rel)
                errors.append(dict(layer=i, rows=n, projection=names, relative_l2=rel))
        if i % 8 == 7:
            print(time.ctime(), "verified", i + 1, flush=True)
    if not smoke:
        suffix = "_split2_acc" if optimized else ""
        (OUT / f"checks_{kind}{suffix}.json").write_text(
            json.dumps(
                dict(
                    kind=kind,
                    errors=errors,
                    groups=groups,
                    unchanged=unchanged,
                    changed=changed,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    validate(sys.argv[1], "--smoke" in sys.argv, "--optimized" in sys.argv)
