"""Alternate captured graphs with a private copy of the pre-optimization kernel."""

import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from tritonm import backend as new
from tritonm.test import inputs


def baseline(root):
    path = Path(__file__).parent
    copy = root / "tritonm_before"
    copy.mkdir()
    for name in ["__init__.py", "backend.py", "native.py", "lowering.py"]:
        shutil.copy(path / name, copy)
    subprocess.run(
        ["patch", "-s", "-p0", "--batch"],
        cwd=copy,
        input=(path / "before.patch").read_bytes(),
        check=True,
    )
    sys.path.insert(0, str(root))
    try:
        from tritonm_before import backend

        return backend
    finally:
        sys.path.pop(0)


def bench(fns):
    graphs = []
    for f in fns:
        for _ in range(2):
            f()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            for i in range(5):
                f()
        graphs.append(g)
    times = [[], []]
    for r in range(10):
        for j in (r % 2, 1 - r % 2):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            a.record()
            graphs[j].replay()
            b.record()
            b.synchronize()
            times[j].append(a.elapsed_time(b) * 200)
    return [statistics.median(a[2:]) for a in times]


def measure(old, pre, b, n, s):
    q, k, v, o, p, idx, *more = inputs([n] * b, [s] * b, s)
    idx.copy_(
        (
            torch.randperm(n * b // 128, device="cuda")[:, None] * 128
            + torch.arange(128, device="cuda")
        ).flatten()
    )
    if pre:
        q = torch.randn(n, 24, 256, device="cuda", dtype=q.dtype)
        o = torch.empty_like(q)
        args = (
            q,
            k.bfloat16(),
            v.bfloat16(),
            o,
            k,
            v,
            p,
            p * 0,
            idx,
            None,
            True,
            None,
            n,
            1.0,
            1.0,
            1 / 16,
        )

        def call(imp):
            imp.extend_attention_fwd(*args, page_size=128)

    else:
        args = (q, k, v, o, p, idx, *more[:-2], 1.0, 1.0)

        def call(imp):
            imp.decode_attention_fwd(*args, page_size=128)

    hits = [imp.calls + imp.prefills for imp in (old, new)]
    call(old)
    ref = o.clone().float()
    call(new)
    assert [imp.calls + imp.prefills for imp in (old, new)] == [x + 1 for x in hits]
    err = ((o.float() - ref).norm() / ref.norm()).item()
    assert torch.equal(ref, o.float()), (n, b, err)
    t, u = bench((lambda: call(old), lambda: call(new)))
    print(
        "prefill" if pre else "decode",
        b,
        n,
        s,
        round(t, 3),
        round(u, 3),
        round(t / u, 3),
        err,
        sep=",",
        flush=True,
    )


if __name__ == "__main__":
    torch.manual_seed(42)
    print("phase,batch,n,splits,before_us,after_us,speedup,rel_l2", flush=True)
    with tempfile.TemporaryDirectory() as tmp, torch.cuda.stream(torch.cuda.Stream()):
        old = baseline(Path(tmp))
        for n in [256, 1024, 2048, 4096, 8192]:
            measure(old, True, 1, n, 1)
        for b, n, s in [
            (1, 1024, 16),
            (1, 4096, 32),
            (1, 16384, 64),
            (1, 65536, 128),
            (8, 1024, 16),
            (8, 4096, 8),
            (16, 4096, 8),
            (64, 4096, 4),
        ]:
            measure(old, False, b, n, s)
