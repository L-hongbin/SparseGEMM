"""BF16 SM100 feasibility probe. TP=1. Gate/up projection excluded."""

import csv
import statistics
import sys
import torch
import triton
import triton.language as tl


@triton.jit
def _swiglu(X, Z, E, M_PAD, K: tl.constexpr, PRUNE: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    gate = tl.load(X + r * (2 * K) + j).to(tl.float32)
    up = tl.load(X + r * (2 * K) + K + j).to(tl.float32)
    z = (gate * tl.sigmoid(gate) * up).to(tl.bfloat16)
    if PRUNE:
        # Sort by magnitude only. Resolve ties in favour of earlier K indices.
        even, odd = tl.split(tl.reshape(tl.abs(z).to(tl.float32), (BLOCK // 4, 2, 2)))
        a, c = tl.split(even)
        b, d = tl.split(odd)
        ab = (a >= b).to(tl.int32)
        ac = (a >= c).to(tl.int32)
        ad = (a >= d).to(tl.int32)
        bc = (b >= c).to(tl.int32)
        bd = (b >= d).to(tl.int32)
        cd = (c >= d).to(tl.int32)
        ka = (ab + ac + ad) >= 2
        kb = (1 - ab + bc + bd) >= 2
        kc = (2 - ac - bc + cd) >= 2
        kd = (3 - ad - bd - cd) >= 2
        if E is not None:
            # Two signed values in increasing K order, four index bits per group.
            even_v, odd_v = tl.split(tl.reshape(z, (BLOCK // 4, 2, 2)))
            va, vc = tl.split(even_v)
            vb, vd = tl.split(odd_v)
            v0 = tl.where(ka, va, tl.where(kb, vb, vc))
            v1 = tl.where(kd, vd, tl.where(kc, vc, vb))
            i0 = tl.where(ka, 0, tl.where(kb, 1, 2))
            i1 = tl.where(kd, 3, tl.where(kc, 2, 1))
            vals = tl.reshape(tl.join(v0, v1), (BLOCK // 2,))
            tl.store(
                Z
                + r * (K // 2)
                + tl.program_id(1) * (BLOCK // 2)
                + tl.arange(0, BLOCK // 2),
                vals,
            )
            # Observed BF16 cuSPARSELt layout on SM100. Metadata row 3rd bit
            # exchanges with byte index bit 1 within a 16x16 byte tile.
            lo, hi = tl.split(tl.reshape(i0 | (i1 << 2), (BLOCK // 8, 2)))
            col = tl.program_id(1) * (BLOCK // 8) + tl.arange(0, BLOCK // 8)
            off = (
                (col // 16) * M_PAD * 16
                + (r & ~8) * 16
                + ((r & 8) >> 2)
                + ((col & 2) << 6)
                + (col & 13)
            )
            tl.store(E + off, lo | (hi << 4))
            return
        keep = tl.join(
            tl.join(ka.to(tl.int32), kc.to(tl.int32)),
            tl.join(kb.to(tl.int32), kd.to(tl.int32)),
        )
        z = tl.where(tl.reshape(keep, (BLOCK,)) != 0, z, 0.0)
    tl.store(Z + r * K + j, z)


def swiglu(x, prune):
    m, n = x.shape
    k = n // 2
    assert x.dtype == torch.bfloat16 and x.is_contiguous() and n == 34816
    z = x.new_empty((m, k))
    _swiglu[(m, k // 512)](x, z, None, 0, k, prune, 512)
    return z


def pack(x):
    """Experimental BF16 cuSPARSELt input. Check layout on each software stack."""
    m, n = x.shape
    assert x.is_contiguous() and x.dtype == torch.bfloat16 and n == 34816
    assert m == 64 or (m > 0 and m % 128 == 0 and m <= 16384)
    k = n // 2
    padded = max(m, 128)
    out = x.new_empty((m, k // 2 + (padded * k // 16) // m))
    e = out.view(torch.uint8).view(-1)[m * k :]
    _swiglu[(m, k // 512)](x, out, e, padded, k, True, 512)
    return out


def graph(fn):
    for _ in range(3):
        fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        y = fn()
    g.replay()
    return g, y


def benchmark(m, w):
    x = torch.randn(m, 34816, device="cuda", dtype=torch.bfloat16)
    # Include ties and both signs in the reference check.
    x[0, :16] = 1
    x[0, 17408:17424] = torch.tensor(
        [-4, 1, 4, 3, 1, 1, 1, 1, -1, -2, 3, 3, -3, -4, 1, 0], device="cuda"
    )
    full = swiglu(x, False)
    z = swiglu(x, True)
    t = full[: min(m, 128)].float().reshape(-1, 4)
    ids = t.abs().argsort(dim=1, descending=True, stable=True)[:, :2]
    ref = torch.zeros_like(t).scatter_(1, ids, t.gather(1, ids))
    assert torch.equal(ref, z[: min(m, 128)].float().reshape(-1, 4))
    packed = torch._cslt_compress(z)

    def sp(p):
        return torch._cslt_sparse_mm(p, w.T)

    fns = {
        "silu_mul": lambda: swiglu(x, False),
        "silu_mul_prune": lambda: swiglu(x, True),
        "fused_pack": lambda: pack(x),
        "fused_total": lambda: sp(pack(x)),
        "compress": lambda: torch._cslt_compress(z),
        "dense_mm": lambda: full @ w.T,
        "sparse_mm": lambda: sp(packed),
        "dense_total": lambda: swiglu(x, False) @ w.T,
        "sparse_total": lambda: sp(torch._cslt_compress(swiglu(x, True))),
    }
    gs = {key: graph(fn) for key, fn in fns.items()}
    torch.cuda.synchronize()
    ref = (z @ w.T).float()
    error = ((gs["sparse_total"][1].float() - ref).norm() / ref.norm()).item()
    assert error < 0.01, error
    fused_error = ((gs["fused_total"][1].float() - ref).norm() / ref.norm()).item()
    assert fused_error < 0.01, fused_error
    assert torch.equal(gs["fused_total"][1], gs["sparse_total"][1])
    times = {k: [] for k in gs}
    for i in range(24):
        keys = list(gs)
        for key in keys[i % len(keys) :] + keys[: i % len(keys)]:
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(4):
                gs[key][0].replay()
            b.record()
            b.synchronize()
            times[key].append(a.elapsed_time(b) * 250)
    med = {k: statistics.median(v[3:]) for k, v in times.items()}
    return dict(
        tokens=m,
        **{k + "_us": round(t, 2) for k, t in med.items()},
        mm_speedup=round(med["dense_mm"] / med["sparse_mm"], 3),
        total_speedup=round(med["dense_total"] / med["sparse_total"], 3),
        fused_speedup=round(med["dense_total"] / med["fused_total"], 3),
        rel_l2_vs_masked=round(fused_error, 6)
    )


if __name__ == "__main__":
    torch.manual_seed(38)
    with torch.cuda.stream(torch.cuda.Stream()):
        for i, m in enumerate([64, 128, 512, 2048, 4096, 8192]):
            row = benchmark(
                m, torch.randn(5120, 17408, device="cuda", dtype=torch.bfloat16)
            )
            if i == 0:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()
