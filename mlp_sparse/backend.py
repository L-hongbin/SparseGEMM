"""Opt-in dense Qwen3.5/3.8-27B TP1 adapter. The gate/up path is unchanged."""

from functools import wraps
import os
import re
import sys
import torch
from . import fused, native, pack, probe


def _prepare(d, kind, impl="legacy"):
    w = d.weight
    if kind == "bf16":
        if (
            w.shape != (native.N, native.K)
            or w.dtype != torch.bfloat16
            or not w.is_contiguous()
        ):
            raise ValueError("expected BF16 [5120,17408] weight")
        return w, None, None, None
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up the sparse MLP before graph capture")
    if kind == "fp8":
        if impl != "fused":
            native.library(8)
        if (
            w.shape != (native.N, native.K)
            or w.dtype != torch.float8_e4m3fn
            or not w.is_contiguous()
        ):
            raise ValueError("expected E4M3 [5120,17408] weight")
        return w, pack.fp8_scales(d.weight_scale_inv), None, None
    from sglang.srt.layers.quantization.fp4_utils import get_fp4_gemm_runner_backend

    if (
        not get_fp4_gemm_runner_backend().is_flashinfer_cutedsl()
        or getattr(d.quant_method, "quant_mode", None) != "w4a4"
    ):
        raise ValueError("NVFP4 requires FlashInfer CuTe DSL W4A4")
    if impl == "legacy":
        native.library(4)
    b, s = pack.fp4_weight(w, d.weight_scale_interleaved)
    return b, s, d.alpha, d.input_scale_inv


def project(gu, kind, state):
    w, s, alpha, inv = state
    m = len(gu)
    if kind == "bf16":
        padded = 64 if m <= 64 else ((m + 127) // 128) * 128
        if padded != m:
            gu = torch.nn.functional.pad(gu, (0, 0, 0, padded - m))
        return torch._cslt_sparse_mm(probe.pack(gu), w.T)[:m]
    bits = 8 if kind == "fp8" else 4
    return native.down(pack.pack(gu, bits, inv), w, s, alpha, bits, m)


def use_fused(impl, kind, rows, split=False):
    if impl != "auto":
        return impl == "fused"
    if fused.choose_mode(kind, rows, split) != "single":
        return True
    return kind == "nvfp4" or rows <= (128 if kind == "bf16" else 64)


def install():
    from sglang.srt.models.qwen2_moe import Qwen2MoeMLP

    cls = Qwen2MoeMLP
    if getattr(cls.forward, "_sparse_mlp", False):
        return
    original = cls.forward
    minimum = int(os.getenv("MLP_SPARSE_MIN_TOKENS", "2048"))
    expected = os.getenv("MLP_SPARSE_REQUIRE", "")
    if minimum < 1 or expected not in ("", "bf16", "fp8", "nvfp4"):
        raise ValueError("invalid MLP_SPARSE settings")
    impl = os.getenv("MLP_SPARSE_IMPL", "legacy")
    if impl not in ("legacy", "fused", "auto"):
        raise ValueError("MLP_SPARSE_IMPL must be legacy, fused or auto")
    split = os.getenv("MLP_SPARSE_SPLIT_K", "1")
    if split not in ("1", "2"):
        raise ValueError("MLP_SPARSE_SPLIT_K must be 1 or 2")
    seen = set()

    @wraps(original)
    def forward(self, x):
        g = self.gate_up_proj
        d = self.down_proj
        if (
            getattr(g, "output_sizes", None) != [native.K, native.K]
            or getattr(d, "input_size", 0) != native.K
            or getattr(d, "output_size", 0) != native.N
            or not isinstance(x, torch.Tensor)
            or x.numel() == 0
        ):
            return original(self, x)
        if len(x) < minimum:
            return original(self, x)
        if (
            x.ndim != 2
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or x.shape[1] != native.N
            or len(x) > 16384
            or d.tp_size != 1
            or g.tp_size != 1
            or d.use_decode_attn_tp
            or d.bias is not None
            or torch.cuda.get_device_capability(x.device) != (10, 0)
        ):
            if expected:
                raise RuntimeError(
                    f"Unsupported Qwen sparse MLP {x.shape} {x.dtype}, TP={d.tp_size}"
                )
            return original(self, x)
        if not hasattr(self, "_q38_prepared"):
            layer = re.search(r"(?:^|\.)layers\.(\d+)\.mlp\.gate_up_proj$", g.prefix)
            if not layer:
                if expected:
                    raise RuntimeError(f"Unexpected gate_up prefix {g.prefix}")
                return original(self, x)
            number = int(layer[1])
            kind = {
                torch.bfloat16: "bf16",
                torch.float8_e4m3fn: "fp8",
                torch.uint8: "nvfp4",
            }.get(d.weight.dtype)
            if expected and expected != kind:
                raise RuntimeError(
                    f"Expected {expected}, got {d.weight.dtype} in layer {number}"
                )
            if kind is None:
                return original(self, x)
            state = _prepare(d, kind, impl)
            split_sb = None
            if impl != "legacy":
                bits = {"bf16": 16, "fp8": 8, "nvfp4": 4}[kind]
                fused.library(bits, "single")
                fused.library(bits, "cluster")
                if bits == 16:
                    for candidate, last in (
                        ("cluster96", 256),
                        ("cluster160", 1024),
                        ("cluster192", 2048),
                    ):
                        if minimum <= last:
                            fused.library(bits, candidate)
                if (
                    split == "2"
                    and fused.choose_mode(kind, minimum, True) in ("split", "split_grid")
                ):
                    # Prebuild both split variants because decode uses the
                    # reduced-grid kernel while larger prefill batches use
                    # the full-grid split kernel.
                    fused.library(bits, "split")
                    fused.library(bits, "split_grid")
                    split_sb = fused.split_scales(state[1])
            self._q38_prepared = (kind, number, state, split_sb)
        kind, number, state, split_sb = self._q38_prepared
        gu, _ = g(x)
        if use_fused(impl, kind, len(x), split_sb is not None):
            mode = fused.choose_mode(kind, len(x), split_sb is not None)
            y = fused.project(gu, kind, state, mode=mode, split_sb=split_sb)
        else:
            mode = "legacy"
            y = project(gu, kind, state)
        key = number, len(x) <= 64, mode
        if key not in seen:
            print(
                "Q38_MLP",
                kind,
                "layer",
                number,
                "rows",
                len(x),
                "sparse_down",
                "legacy" if mode == "legacy" else f"fused {mode}",
                flush=True,
                file=sys.stderr,
            )
            seen.add(key)
        return y

    forward._sparse_mlp = True
    cls.forward = forward
