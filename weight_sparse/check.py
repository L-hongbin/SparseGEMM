"""Check the full saved checkpoint and profile real cuSPARSELt calls."""

import collections, json, re
import torch
from safetensors import safe_open
from paths import SOURCE, DEST
from backend import compress, project


def validate():
    assert (SOURCE / "model.safetensors.index.json").read_bytes() == (
        DEST / "model.safetensors.index.json"
    ).read_bytes()
    index = json.loads((DEST / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    prefix = "model.language_model.layers."
    keys = {
        f"{prefix}{i}.mlp.{p}_proj.weight"
        for i in range(64)
        for p in ("gate", "up", "down")
    }
    changed = set()
    unchanged = 0
    groups = collections.Counter()
    for shard in sorted(set(index.values())):
        with safe_open(SOURCE / shard, framework="pt") as src, safe_open(
            DEST / shard, framework="pt"
        ) as dst:
            assert src.keys() == dst.keys()
            for k in dst.keys():
                a, b = src.get_tensor(k).cuda(), dst.get_tensor(k).cuda()
                assert a.dtype == b.dtype and a.shape == b.shape
                if k in keys:
                    assert (
                        a.dtype == torch.bfloat16
                        and torch.isfinite(b).all()
                        and not torch.equal(a, b)
                    )
                    changed.add(k)
                    counts = b.view(-1, 4).count_nonzero(1)
                    assert counts.max() <= 2
                    groups.update(
                        dict(enumerate(counts.bincount(minlength=3).tolist()))
                    )
                else:
                    assert torch.equal(
                        a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)
                    ), k
                    unchanged += 1
    assert keys == changed and unchanged + len(keys) == len(index)
    print(
        "verified",
        len(keys),
        "changed,",
        unchanged,
        "unchanged, groups by nnz",
        groups,
        flush=True,
    )

    def load(i, p):
        k = f"{prefix}{i}.mlp.{p}_proj.weight"
        with safe_open(DEST / index[k], framework="pt") as f:
            return f.get_tensor(k).cuda()

    errors = []
    for i in range(64):
        matrices = [torch.cat((load(i, "gate"), load(i, "up"))), load(i, "down")]
        packed = [compress(w) for w in matrices]
        for name, w, c in zip(["gate_up", "down"], matrices, packed):
            for n in (1, 64, 257):
                x = torch.randn(n, w.shape[1], device="cuda", dtype=w.dtype)
                y = project(x, c)
                ref = torch.nn.functional.linear(x, w)
                rel = ((y.float() - ref.float()).norm() / ref.float().norm()).item()
                assert rel < 0.005, (i, name, n, rel)
                errors.append(dict(layer=i, projection=name, rows=n, relative_l2=rel))
        if i == 0:
            batches = [
                torch.randn(n, 5120, device="cuda", dtype=torch.bfloat16)
                for n in (1, 64, 257)
            ]
            torch.cuda.synchronize()
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as prof:
                for x in batches:
                    g, u = project(x, packed[0]).chunk(2, dim=-1)
                    project(torch.nn.functional.silu(g) * u, packed[1])
                torch.cuda.synchronize()
            gpu = collections.Counter(
                e.name
                for e in prof.events()
                if e.device_type == torch.autograd.DeviceType.CUDA
            )
            calls = sum(e.name == "aten::_cslt_sparse_mm" for e in prof.events())
            print(
                "cslt calls",
                calls,
                "GPU kernels",
                [(k[:105], v) for k, v in gpu.items()],
                flush=True,
            )
            assert calls == 6 and gpu
    report = dict(
        projections=len(keys),
        unchanged=unchanged,
        groups_by_nnz=groups,
        errors=errors,
        cslt_calls=calls,
        kernels=gpu,
    )
    print("max relative L2", max(e["relative_l2"] for e in errors), flush=True)
    with open("checks.json", "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    torch.manual_seed(38)
    validate()
