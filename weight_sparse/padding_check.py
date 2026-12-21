"""Measure the current input quantizer + sparse projection at 64 and 128 tokens."""

import statistics, json
from safetensors import safe_open
import torch
from .paths import ROOT, quant_paths
from . import low


def check(kind):
    bits = 8 if kind == "fp8" else 4
    model = quant_paths(kind)[2]
    index = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def read(key):
        with safe_open(model / index[key], framework="pt") as f:
            return f.get_tensor(key).cuda()

    records = {}
    for names in [("gate", "up"), ("down",)]:
        keys = ["model.language_model.layers.32.mlp." + p + "_proj." for p in names]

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
        x = torch.randn(128, w.size(1) * 8 // bits, device="cuda", dtype=torch.bfloat16)
        graphs = {}
        errors = {}
        for n in [64, 128]:
            for _ in range(4):
                low.project(x[:n], state)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                for _ in range(32):
                    y = low.project(x[:n], state)
            graphs[n] = (g, y)
        times = {64: [], 128: []}
        for n in [64, 128, 128, 64] * 7:
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            graphs[n][0].replay()
            end.record()
            end.synchronize()
            times[n].append(start.elapsed_time(end) * 1000 / 32)
        assert torch.equal(graphs[64][1], graphs[128][1][:64])
        records["_".join(names)] = {
            n: statistics.median(v[2:]) for n, v in times.items()
        }
        print(kind, names, records["_".join(names)], flush=True)
    return records


if __name__ == "__main__":
    torch.manual_seed(38)
    with torch.cuda.stream(torch.cuda.Stream()):
        result = {kind: check(kind) for kind in ("fp8", "nvfp4")}
    (ROOT / "weight_sparse/padding_check.json").write_text(json.dumps(result, indent=2))
