"""Opt-in B200 cooperative CUDA sparse MLP after gate_up_proj."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import torch

from .native import K, N, build

BF16_CLUSTERS = {"cluster96": 96, "cluster160": 160, "cluster192": 192}


@lru_cache(None)
def library(bits, mode="single"):
    if bits not in (16, 8, 4):
        raise ValueError(bits)
    if mode in BF16_CLUSTERS:
        if bits != 16:
            raise ValueError((bits, mode))
    elif mode not in ("single", "split", "split_grid", "cluster") or (mode in ("split", "split_grid") and bits == 16):
        raise ValueError((mode, bits))
    src = Path(__file__).with_suffix(".cu")
    flags = [
        "-gencode=arch=compute_100a,code=sm_100a",
        f"-DQ38_DUAL_SM={int(mode.startswith('cluster'))}",
        f"-DQ38_SPLIT_K={2 if mode in ('split', 'split_grid') else 1}",
        f"-DQ38_DYNAMIC_GRID={int(mode == 'split_grid')}",
    ]
    if mode in BF16_CLUSTERS:
        flags.append(f"-DQ38_CLUSTER_N={BF16_CLUSTERS[mode]}")
    dest = build(src, bits, flags)
    fn = ct.CDLL(str(dest)).q38_fused_launch
    fn.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 11
    fn.restype = ct.c_int
    return fn


# The extra scale layout is static and prepared once per layer. Both K
# partitions address the original weight matrix without copying weights.
def split_scales(sb):
    return sb.view(N // 128, 2, -1).transpose(0, 1).contiguous()


def choose_mode(kind, rows, split=False):
    if kind == "bf16":
        # B200 has 74 resident 2-SM clusters. These widths avoid a
        # sparsely populated final wave without splitting the K reduction.
        if rows <= 128:
            return "single"
        if rows <= 256:
            return "cluster96"
        if rows <= 512 or 769 <= rows <= 1024:
            return "cluster160"
        if 1025 <= rows <= 1280 or 1793 <= rows <= 2048:
            return "cluster192"
        return "cluster"
    if split and rows <= {"fp8": 128, "nvfp4": 64}[kind]:
        # For decode-sized batches, use only the CTAs that own packing and
        # output tiles. Larger batches need all SMs for the packing pass.
        if rows <= {"fp8": 8, "nvfp4": 16}[kind]:
            return "split_grid"
        return "split"
    # At 769..896 rows, quantized 1-SM tiles still fit in two waves.
    if rows > 384 and not 769 <= rows <= 896:
        return "cluster"
    return "single"


def project(x, kind, state, *, mode=None, split_sb=None):
    bits = {"bf16": 16, "fp8": 8, "nvfp4": 4}[kind]
    w, sb, alpha, inv = state
    if not x.is_cuda or x.ndim != 2 or x.shape[1] != 2 * K or not 0 < len(x) <= 16384:
        raise ValueError("expected CUDA gate_up [1..16384, 34816]")
    m = len(x)
    mode = mode or choose_mode(kind, m, split_sb is not None)
    if mode in ("split", "split_grid"):
        if (
            bits == 16
            or m > 128
            or split_sb is None
            or split_sb.shape != (2, N // 128, 64 * K // (bits * 8))
        ):
            raise ValueError("split-K requires prepared scales and at most 128 rows")
        sb = split_sb
    mp = (m + 127) // 128 * 128

    def check(t, size, dtype, align=16):
        if not (
            isinstance(t, torch.Tensor)
            and t.device == x.device
            and t.dtype == dtype
            and t.is_contiguous()
            and t.numel() == size
            and t.data_ptr() % align == 0
        ):
            raise ValueError(
                f"Expected {size} contiguous {dtype} elements on {x.device}"
            )

    check(x, m * K * 2, torch.bfloat16)
    check(
        w,
        N * K // (2 if bits == 4 else 1),
        {16: torch.bfloat16, 8: torch.float8_e4m3fn, 4: torch.uint8}[bits],
    )
    if bits != 16:
        check(
            sb, N * K // (bits * 8), torch.uint8 if bits == 8 else torch.float8_e4m3fn
        )
    if bits == 4:
        check(alpha, 1, torch.float32, 4)
        check(inv, 1, torch.float32, 4)
    elif alpha is not None or inv is not None:
        raise ValueError("only NVFP4 takes global scales")
    with torch.cuda.device(x.device):
        props = torch.cuda.get_device_properties(x.device)
        if (props.major, props.minor) != (10, 0):
            raise ValueError("Requires SM100")
        fn = library(bits, mode)

        def buf(n):
            return x.new_empty(n, dtype=torch.uint8)

        a = buf(mp * K * bits // 16)
        e = buf(mp * K // (16 if bits == 4 else 8))
        sa = buf(mp * K // (bits * 8)) if bits != 16 else None
        y = x.new_empty((max(8, m), N))
        partials = (
            x.new_empty((2, m, N), dtype=torch.float32)
            if mode in ("split", "split_grid")
            else None
        )
        rc = fn(
            m,
            props.multi_processor_count,
            x.device.index,
            *(
                t.data_ptr() if t is not None else None
                for t in (x, a, w, e, sa, sb, alpha, inv, y, partials)
            ),
            torch.cuda.current_stream().cuda_stream,
        )
        if rc:
            raise RuntimeError(f"SM100 cooperative projection launch failed ({rc})")
        return y[:m]
