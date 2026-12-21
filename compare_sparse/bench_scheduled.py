"""Alternate FP8/BF16 FA4 decode kernels on identical randomized KV pages."""

import csv
import json
import statistics
import sys
from pathlib import Path
import torch
import flashinfer
from fa4_sparse.balanced import decode
from fa4_sparse.compare_tritonm import graph

folder = Path(__file__).resolve().parent


def lengths():
    rows = {
        "uniform1k": [1024] * 64,
        "uniform4k": [4096] * 64,
        "mix4k": [128 + (i * 37 % 64) * 128 for i in range(64)],
        "tail4k": [32768 if i % 16 == 0 else 1 + (i * 37 % 64) * 72 for i in range(64)],
        "mix8k": [1 + (i * 37 % 64) * 256 for i in range(64)],
        "uniform16k": [16384] * 64,
        "mix16k": [1 + (i * 37 % 64) * 512 for i in range(64)],
        "tail16k": [
            65536 - i if i % 8 == 0 else 1 + (i * 37 % 64) * 288 for i in range(64)
        ],
        "tail32k": [
            65536 - i if i % 4 == 0 else 1 + (i * 37 % 64) * 640 for i in range(64)
        ],
        "uniform64k": [65536] * 64,
    }
    # Reconstruct continuous batching with equal token progress per request.
    # No prompts, answers, or model activations are stored here.
    path = folder / "scheduled_ifbench_lengths.json"
    if not path.exists():
        root = folder.parent / "eval38/results/fp8_fa4_sparse_xhigh/ifbench"
        usages = [
            json.loads((root / f"{i}.json").read_text())["usage"] for i in range(300)
        ]
        prompts = [u["prompt_tokens"] for u in usages]
        tokens = [u["completion_tokens"] for u in usages]
        start = [0] * 64
        ids = list(range(64))
        pos = 64
        tests = {}
        for t in range(2048, 65536, 2048):
            for j in range(64):
                while start[j] + tokens[ids[j]] <= t and pos < 300:
                    start[j] += tokens[ids[j]]
                    ids[j] = pos
                    pos += 1
            if min(start[j] + tokens[ids[j]] for j in range(64)) <= t:
                break
            tests[f"IFBench_step{t}"] = [
                prompts[ids[j]] + t - start[j] for j in range(64)
            ]
        path.write_text(json.dumps(tests, indent=2) + "\n")
    rows.update(json.loads(path.read_text()))
    return rows


def run(fp8, writer, tests, repeat=2, rounds=18):
    dt = torch.float8_e4m3fn if fp8 else torch.bfloat16
    opts = dict(device="cuda", dtype=torch.int32)
    q = torch.randn((64, 24, 256), device="cuda", dtype=torch.bfloat16)
    ns = torch.full((64,), 4096, **opts)
    table = torch.zeros((64, 2048), **opts)
    pages = 32768
    table[:, :512].copy_(torch.randperm(pages, **opts).view(64, -1))
    k, v = [
        torch.empty((pages, 128, 4, 256), device="cuda", dtype=dt) for _ in range(2)
    ]
    for t in k, v:
        for part in t.split(256):
            part.copy_(torch.randn(part.shape, device="cuda", dtype=torch.bfloat16))
    outputs = [torch.empty_like(q) for _ in range(3)]
    graphs = [
        graph(lambda: decode(q, k, v, table, ns, outputs[i], scheduled=bool(i)))[0]
        for i in range(2)
    ]
    if fp8:
        hnd = tuple(t.transpose(1, 2) for t in (k, v))
        ws = torch.zeros(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        graphs.append(
            graph(
                lambda: flashinfer.decode.trtllm_batch_decode_with_kv_cache(
                    q.to(dt), hnd, ws, table, ns, 262144, 1 / 16, 1.0, out=outputs[2]
                )
            )[0]
        )
    for label, n in tests.items():
        if not fp8 and label.startswith("IFBench"):
            continue
        assert max(n) <= 65536 and len(n) == 64
        ns.copy_(torch.tensor(n, **opts))
        table[:, :512].copy_(torch.randperm(pages, **opts).view(64, -1))
        q.normal_()
        for g in graphs:
            g.replay()
        if fp8 and label in ("uniform4k", "tail16k"):
            # TRTLLM's page table must be contiguous. Spot-check three
            # distinct rows against an independent dense QK/softmax/PV.
            for row in (0, 17, 63):
                ids = table[row, : (n[row] + 127) // 128]
                k0, v0 = [
                    t[:, :, 0]
                    .view(torch.uint8)[ids]
                    .view(dt)
                    .flatten(0, 1)[: n[row]]
                    .float()
                    for t in (k, v)
                ]
                q0 = q[row, :6].to(dt).float()
                expected = ((q0 @ k0.T) / 16).softmax(dim=1) @ v0
                err = (outputs[2][row, :6].float() - expected).norm() / expected.norm()
                assert err.item() < 0.08, (label, row, err)
        assert torch.isfinite(outputs[1]).all()
        assert torch.equal(
            outputs[0].view(torch.int16), outputs[1].view(torch.int16)
        ), label
        ts = [[] for _ in graphs]
        for i in range(rounds):
            for j in range(len(graphs)):
                ix = (i + j) % len(graphs)
                a, z = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                a.record()
                for _ in range(repeat):
                    graphs[ix].replay()
                z.record()
                z.synchronize()
                ts[ix].append(a.elapsed_time(z) * 1000 / repeat)
        rates = [statistics.median(t[3:]) for t in ts]
        old, new = rates[:2]
        writer.writerow(
            [
                "FP8" if fp8 else "BF16",
                label,
                round(statistics.mean(n)),
                max(n),
                round(old, 2),
                round(new, 2),
                round(100 * (1 - new / old), 2),
                round(rates[2], 2) if fp8 else "",
                round(100 * (new / rates[2] - 1), 2) if fp8 else "",
            ]
        )
        sys.stdout.flush()


if __name__ == "__main__":
    torch.manual_seed(38)
    tests = lengths()
    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "dtype",
            "case",
            "mean",
            "max",
            "balanced_us",
            "scheduled_us",
            "latency_reduction_pct",
            "dense_us",
            "scheduled_vs_dense_latency_pct",
        ]
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        if "--bf16-recheck" in sys.argv:
            run(False, writer, tests, repeat=1, rounds=39)
        else:
            for fp8 in (True, False):
                run(fp8, writer, tests)
