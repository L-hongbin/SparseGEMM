"""Compare the current BF16 plan with the built-in cuSPARSELt plan search."""

import torch, json, statistics
from safetensors import safe_open
from .backend import compress
from .paths import ROOT, DEST


def run():
    index = json.loads((DEST / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def load(i, p):
        name = f"model.language_model.layers.{i}.mlp.{p}_proj.weight"
        with safe_open(DEST / index[name], framework="pt") as f:
            return f.get_tensor(name).cuda()

    out = {}
    for name, projs, k in (
        ("gate_up", ["gate", "up"], 5120),
        ("down", ["down"], 17408),
    ):
        weights = [
            compress(torch.cat([load(i, p) for p in projs])) for i in range(30, 34)
        ]
        x = torch.randn(64, k, dtype=torch.bfloat16, device="cuda")
        alg = torch._cslt_sparse_mm_search(weights[0], x.T, transpose_result=True)
        print(name, alg, flush=True)

        def op(w, idx):
            return torch._cslt_sparse_mm(w, x.T, transpose_result=True, alg_id=idx)

        err = max(
            float(
                (op(w, 0).float() - op(w, alg).float()).norm() / op(w, 0).float().norm()
            )
            for w in weights
        )
        graphs = []
        for a in (0, alg):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                for _ in range(6):
                    for w in weights:
                        op(w, a)
            graphs.append(g)
        times = [[], []]
        for i in [0, 1, 1, 0] * 9:
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            graphs[i].replay()
            b.record()
            b.synchronize()
            times[i].append(a.elapsed_time(b) * 1000 / 24)
        out[name] = dict(
            default=statistics.median(times[0][2:]),
            search=statistics.median(times[1][2:]),
            alg=alg,
            relative_l2=err,
        )
        print(out[name], flush=True)
    (ROOT / "weight_sparse/bench_bf16.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    torch.manual_seed(38)
    with torch.cuda.stream(torch.cuda.Stream()):
        run()
