"""Replay four different real MLPs under CUDA graphs at a fixed batch size."""

import statistics, json
from safetensors import safe_open
import torch
from .paths import ROOT, quant_paths
from . import low


def load(kind, layer):
    bits = 8 if kind == "fp8" else 4
    model = quant_paths(kind)[2]
    index = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def read(key):
        with safe_open(model / index[key], framework="pt") as f:
            return f.get_tensor(key).cuda()

    records = []
    for names in [("gate", "up"), ("down",)]:
        keys = [
            f"model.language_model.layers.{layer}.mlp." + p + "_proj." for p in names
        ]

        def cat(name):
            return torch.cat([read(k + name).view(torch.uint8) for k in keys])

        w = cat("weight")
        if bits == 8:
            scale = torch.cat([read(k + "weight_scale_inv").float() for k in keys])
            sf = (
                (scale.view(torch.int32) >> 23)
                .byte()
                .repeat_interleave(128, 0)
                .repeat_interleave(2, 1)
            )
            alpha = inv = None
        else:
            sf = cat("weight_scale")[:, ::2].contiguous()
            xscale = torch.stack([read(k + "input_scale") for k in keys]).max()
            alpha = xscale * read(keys[0] + "weight_scale_2")
            inv = xscale.reciprocal()
        state = low.pack(w, sf, bits, alpha, inv)
        records.append(state)
    return records


from . import tuned
from sgl_kernel import silu_and_mul
from functools import partial
import random


def bench(kind, n=64):
    states = [load(kind, idx) for idx in [30, 31, 32, 33]]
    data = [torch.randn(n, 5120, device="cuda", dtype=torch.bfloat16) for _ in states]
    prepared = [
        (tuned.prepare(g, 1), {s: tuned.prepare(d, s) for s in [1, 2, 4]})
        for g, d in states
    ]

    def run(i, block=512, depth=1, fuse=True, full=False, fp32=False):
        if depth == 0:
            gu = low.project(data[i], states[i][0])
            return low.project(silu_and_mul(gu), states[i][1])
        gs, ds = prepared[i]
        gu = tuned.project(data[i], gs, full=full, block=block)
        return tuned.project(
            gu if fuse else silu_and_mul(gu),
            ds[depth],
            fuse=fuse,
            full=full,
            block=block,
            fp32=fp32,
        )

    ops = {
        "base": partial(run, depth=0),
        "compact": partial(run, fuse=False),
        "fused": run,
        "split2": partial(run, depth=2),
        "split4": partial(run, depth=4),
        "fused256": partial(run, block=256),
        "split2_256": partial(run, block=256, depth=2),
    }
    ops.update(
        split2_acc=partial(run, depth=2, fp32=True),
        split4_acc=partial(run, depth=4, fp32=True),
    )
    graphs = {}
    errors = {}
    for label, op in ops.items():
        try:
            err = []
            for i in range(len(states)):
                ref = ops["base"](i)
                y = op(i)
                err.append(
                    ((y.float() - ref.float()).norm() / ref.float().norm()).item()
                )
            print(kind, n, label, "error", max(err), flush=True)
            if not all(0 <= x < 0.02 for x in err):
                continue
            errors[label] = max(err)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                for _ in range(3):
                    for i in range(len(states)):
                        op(i)
            graphs[label] = g
        except Exception as ex:
            print(label, type(ex).__name__, str(ex)[:180], flush=True)
    times = {k: [] for k in graphs}
    order = list(graphs)
    for _ in range(23):
        random.shuffle(order)
        for k in order:
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            graphs[k].replay()
            b.record()
            b.synchronize()
            times[k].append(a.elapsed_time(b) * 1000 / (3 * len(states)))
    result = {
        k: dict(us=statistics.median(v[3:]), error=errors[k]) for k, v in times.items()
    }
    print(
        kind, n, "us", [(k, round(r["us"], 2)) for k, r in result.items()], flush=True
    )
    return result


if __name__ == "__main__":
    torch.manual_seed(38)
    random.seed(38)
    with torch.cuda.stream(torch.cuda.Stream()):
        report = {k: bench(k) for k in ["fp8", "nvfp4"]}
    (ROOT / "weight_sparse/bench_tuned.json").write_text(json.dumps(report, indent=2))
