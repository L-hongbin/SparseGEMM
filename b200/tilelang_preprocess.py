"""Measure natural-order 2:4 packing in TileLang and PyTorch on a B200."""
import argparse
import statistics

import tilelang.language as T
import torch
from torch.sparse._semi_structured_conversions import sparse_semi_structured_to_dense_cutlass
from tilelang.utils.sparse import _compress_fn, torch_compress


def benchmark(operation):
    for _ in range(5):
        operation()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_output = operation()
    graph.replay()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = []
    for _ in range(5):
        start.record()
        for _ in range(30):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / 30)
    return samples, graph_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("precision", choices=("bf16", "fp8", "fp4"))
    parser.add_argument("m", type=int)
    parser.add_argument("k", type=int)
    parser.add_argument("--torch-native", action="store_true")
    args = parser.parse_args()
    m, k = args.m, args.k
    torch.manual_seed(2026)
    groups = k // (8 if args.precision == "fp4" else 4)
    pairs = torch.tensor([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], device="cuda")
    selected = pairs[torch.randint(6, (m, groups), device="cuda")]
    if args.precision == "bf16":
        codes = torch.tensor([-.5, .5, -1, 1], device="cuda", dtype=torch.bfloat16)
    elif args.precision == "fp8":
        codes = torch.tensor([0x30, 0x38, 0xB0, 0xB8], device="cuda", dtype=torch.uint8)
    else:
        codes = torch.tensor([0x12, 0xAB, 0xE3, 0x69], device="cuda", dtype=torch.uint8)
    values = codes[torch.randint(4, selected.shape, device="cuda")]
    dense = torch.zeros((m, groups, 4), device="cuda", dtype=codes.dtype)
    dense.scatter_(-1, selected, values)
    dense = dense.view(m, groups * 4)
    nibble = (selected[..., 0] | (selected[..., 1] << 2)).view(m, groups // 4, 4)
    metadata = (nibble << torch.tensor([0, 4, 8, 12], device="cuda")).sum(-1).to(torch.int16)
    expected_packed = values.view(m, groups * 2)

    def verify(output):
        packed, observed_metadata = output
        assert torch.equal(packed.view(expected_packed.dtype), expected_packed)
        assert torch.equal(observed_metadata, metadata)

    operations = {}
    torch_input = dense if args.precision == "bf16" else dense.view(torch.int8)
    if args.precision in ("bf16", "fp8"):
        tl_dtype = T.bfloat16 if args.precision == "bf16" else T.float8_e4m3
        input_tensor = dense.view(tl_dtype.as_torch())
        native = _compress_fn(k, tl_dtype, T.int16)
        operations["tilelang_compress"] = (lambda: native(input_tensor), verify)
    operations["pytorch_pack"] = (lambda: torch_compress(torch_input, torch.int16), verify)
    if args.torch_native and args.precision in ("bf16", "fp8"):
        rhs_ref = torch.randint(-2, 3, (128, k), device="cuda").to(torch.bfloat16)
        rhs = rhs_ref.to(input_tensor.dtype).T
        expected = input_tensor.to(torch.bfloat16) @ rhs_ref.T
        options = {}
        if args.precision == "fp8":
            options = {"out_dtype": torch.bfloat16, "alpha": torch.ones((), device="cuda")}

        def verify_cslt(packed):
            observed = torch._cslt_sparse_mm(packed, rhs, **options)
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)

        operations["pytorch_cslt_compress"] = (lambda: torch._cslt_compress(input_tensor), verify_cslt)

    if args.torch_native and args.precision == "bf16":
        unpruned = codes[torch.randint(4, (m, k), device="cuda")]

        def decode(packed, meta, rows):
            # Read the physical interleaved metadata order expected by the decoder.
            physical = meta.as_strided((meta.numel(),), (1,)).view(rows, -1)
            return sparse_semi_structured_to_dense_cutlass(packed, physical)

        def verify_fused(outputs):
            packed, meta, packed_t, meta_t, mask = outputs
            pruned = decode(packed, meta, m)
            pruned_t = decode(packed_t, meta_t, k)
            assert torch.equal(pruned, pruned_t.T)
            assert not ((pruned != 0) & (pruned != unpruned)).any().item()
            for matrix in (pruned, pruned_t):
                assert ((matrix != 0).reshape(matrix.shape[0], -1, 4).sum(-1) <= 2).all().item()
            assert mask.numel() == m * k // 8

        operations["pytorch_fused_tile"] = (lambda: torch._sparse_semi_structured_tile(unpruned), verify_fused)

    for name, (operation, check) in operations.items():
        check(operation())
        samples, result = benchmark(operation)
        check(result)
        outputs = (result,) if isinstance(result, torch.Tensor) else result
        packed_bytes = sum(t.numel() * t.element_size() for t in outputs)
        print(f"{m}x{k},{args.precision},{name},{statistics.median(samples):.9f},"
              f"{dense.numel() * dense.element_size()},{packed_bytes}," +
              ",".join(f"{s:.9f}" for s in samples))


if __name__ == "__main__":
    main()
