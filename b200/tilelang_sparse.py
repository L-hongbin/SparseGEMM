"""Probe TileLang's 2:4 GEMM on the selected CUDA device."""
import argparse
import statistics
from pathlib import Path

import tilelang
import tilelang.language as T
import torch
from tilelang.utils.sparse import get_e_factor, torch_compress


@tilelang.jit(out_idx=[-1])
def sparse_gemm(m, n, k, dtype, meta_dtype, block_m, block_n, block_k, threads):
    e_factor = 64 if dtype == T.float4_e2m1fn else get_e_factor(dtype, meta_dtype)

    @T.prim_func
    def kernel(
        a: T.Tensor((m, k // 2), dtype),
        e: T.Tensor((m, k // e_factor), meta_dtype),
        b: T.Tensor((n, k), dtype),
        d: T.Tensor((m, n), T.bfloat16),
    ):
        with T.Kernel(T.ceildiv(n, block_n), T.ceildiv(m, block_m), threads=threads) as (bx, by):
            a_shared = T.alloc_shared((block_m, block_k // 2), dtype)
            e_shared = T.alloc_shared((block_m, block_k // e_factor), meta_dtype)
            b_shared = T.alloc_shared((block_n, block_k), dtype)
            accum = T.alloc_fragment((block_m, block_n), T.float32)
            T.clear(accum)
            for step in T.Pipelined(T.ceildiv(k, block_k), num_stages=2):
                T.copy(a[by * block_m, step * block_k // 2], a_shared)
                T.copy(e[by * block_m, step * block_k // e_factor], e_shared)
                T.copy(b[bx * block_n, step * block_k], b_shared)
                T.gemm_sp(a_shared, e_shared, b_shared, accum, transpose_B=True)
            T.copy(accum, d[by * block_m, bx * block_n])

    return kernel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("precision", choices=("fp16", "bf16", "fp8", "fp4"))
    parser.add_argument("m", type=int)
    parser.add_argument("n", type=int)
    parser.add_argument("k", type=int)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--block-m", type=int, default=128)
    parser.add_argument("--block-n", type=int, default=128)
    parser.add_argument("--block-k", type=int, default=128)
    args = parser.parse_args()
    m, n, k = args.m, args.n, args.k
    dtype = {"fp16": T.float16, "bf16": T.bfloat16, "fp8": T.float8_e4m3, "fp4": T.float4_e2m1fn}[args.precision]
    meta_dtype = T.int16 if args.precision in ("bf16", "fp16") else T.int32
    kernel = sparse_gemm(m, n, k, dtype, meta_dtype, args.block_m, args.block_n, args.block_k, 128)
    if args.source:
        args.source.write_text(kernel.get_kernel_source())
    if args.precision == "fp4":
        raise RuntimeError("FP4 probe compiled; this harness requires paired packing to run it")
    torch.manual_seed(2026)
    positions = torch.tensor([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], device="cuda")
    selected = positions[torch.randint(6, (m, k // 4), device="cuda")]
    a = torch.zeros(m, k // 4, 4, device="cuda", dtype=torch.bfloat16)
    values = torch.tensor([-1, -.5, .5, 1], device="cuda", dtype=torch.bfloat16)
    a.scatter_(-1, selected, values[torch.randint(4, selected.shape, device="cuda")])
    a = a.view(m, k)
    b = values[torch.randint(4, (n, k), device="cuda")]
    packed, metadata = torch_compress(a.to(dtype.as_torch()), meta_dtype.as_torch())
    b_low = b.to(dtype.as_torch())
    result = kernel(packed, metadata, b_low)
    expected = a @ b.T
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    for _ in range(5):
        kernel(packed, metadata, b_low)
    # Keep the long-running warp-level FP8 fallback practical at large sizes.
    calls, replays = (2, 5) if args.precision == "fp8" and k >= 16384 else (10, 10)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            result = kernel(packed, metadata, b_low)
    graph.replay()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = []
    for _ in range(5):
        start.record()
        for _ in range(replays):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / (calls * replays))
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    median = statistics.median(samples)
    peak = 9 if args.precision == "fp8" else 4.5
    peta = 2 * m * n * k / median / 1e12
    print(",".join(map(str, [f"{m}x{n}x{k}", args.precision, median, peta, 100 * peta / peak, *samples])))


if __name__ == "__main__":
    main()
