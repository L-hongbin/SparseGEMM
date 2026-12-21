"""Interleaved CUDA graph timing, includes the native split reduction."""

import statistics
import torch
from . import backend, kernel, native
from .test import inputs


def bench(fn, other, args):
    graphs = []
    for f, impl, tile in [(fn, native, 128), (other, kernel, 16), (other, native, 128)]:
        backend._stage, backend.stage, backend.TILE = impl._stage, impl.stage, tile
        for _ in range(3):
            f(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for _ in range(10):
                f(*args)
        graphs.append(graph)
    times = [[], [], []]
    for r in range(14):
        for i in [(r + j) % 3 for j in range(3)]:
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            graphs[i].replay()
            b.record()
            b.synchronize()
            times[i].append(100 * a.elapsed_time(b))
    return [statistics.median(x[2:]) for x in times]


if __name__ == "__main__":
    torch.manual_seed(14)
    print(
        "phase,batch,seq,splits,dense_us,warp_us,native_us,dense_over_native,warp_over_native"
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        for batch, length, s in [
            (1, 4096, 32),
            (1, 16384, 64),
            (1, 65536, 128),
            (16, 4096, 8),
            (64, 4096, 4),
        ]:
            args = inputs([length] * batch, [s] * batch, s)
            a, w, b = bench(backend.dense, backend.decode_attention_fwd, args)
            print(
                f"decode,{batch},{length},{s},{a:.3f},{w:.3f},{b:.3f},{a/b:.3f},{w/b:.3f}",
                flush=True,
            )
        for n in (256, 1024, 4096):
            q = torch.randn(n, 24, 256, device="cuda", dtype=torch.bfloat16)
            k, v = [
                torch.randn(n, 4, 256, device="cuda", dtype=q.dtype) for _ in range(2)
            ]
            kb, vb = [x.to(torch.float8_e4m3fn) for x in (k, v)]
            ptr = torch.tensor([0, n], device="cuda", dtype=torch.int32)
            args = (
                q,
                k,
                v,
                torch.empty_like(q),
                kb,
                vb,
                ptr,
                ptr * 0,
                torch.arange(n, device="cuda", dtype=torch.int32),
                None,
                True,
                None,
                n,
                1.0,
                1.0,
                1 / 16,
            )
            a, w, b = bench(backend.dense_extend, backend.extend_attention_fwd, args)
            print(
                f"prefill,1,{n},1,{a:.3f},{w:.3f},{b:.3f},{a/b:.3f},{w/b:.3f}",
                flush=True,
            )
