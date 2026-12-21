"""SM100a CUTLASS sparse GEMMs. Build once outside graph capture."""

import ctypes as ct
import fcntl
from functools import lru_cache
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import torch

K, N = 17408, 5120


@lru_cache(None)
def library(bits):
    if bits not in (4, 8):
        raise ValueError(bits)
    src = Path(__file__).with_name("down.cu")
    dest = build(src, bits, ["-arch=sm_100a"])
    fn = ct.CDLL(str(dest)).down
    fn.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 9
    fn.restype = ct.c_int64
    return fn


def build(src, bits, flags):
    nvcc = os.environ.get("NVCC", "nvcc")
    root = Path(
        os.environ.get("CUTLASS_PATH")
        or Path(importlib.util.find_spec("flashinfer").origin).parent / "data/cutlass"
    )
    version = (root / "include/cutlass/version.h").read_bytes()
    key = hashlib.sha256(
        src.read_bytes()
        + str(root).encode()
        + version
        + subprocess.check_output([nvcc, "--version"])
    ).hexdigest()[:16]
    if src.name != "down.cu":
        key += "_" + hashlib.sha256(repr(flags).encode()).hexdigest()[:12]
    folder = (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "q38_mlp_sparse"
    )
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"sm100a_{bits}_{key}.so"
    with dest.with_suffix(".lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        if not dest.exists():
            tmp = dest.with_suffix(".tmp.so")
            subprocess.run(
                [
                    nvcc,
                    "--shared",
                    "-Xcompiler=-fPIC",
                    "-std=c++20",
                    *flags,
                    "-O3",
                    "--expt-relaxed-constexpr",
                    f"-DBITS={bits}",
                    f"-I{root}/include",
                    f"-I{root}/tools/util/include",
                    str(src),
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            tmp.replace(dest)
    return dest


def down(x, weight, scales, alpha, bits, rows):
    a, e, sa = x
    if not (
        bits in (4, 8)
        and a.is_cuda
        and a.ndim == 2
        and a.shape[1] == K * bits // 16
        and 0 < rows <= len(a)
        and len(a) % 128 == 0
    ):
        raise ValueError("invalid packed shape")
    m = len(a)
    vec = 32 if bits == 4 else 64
    operands = (a, weight, e, sa, scales)
    for t, size in zip(
        operands,
        [
            m * K * bits // 16,
            N * K * bits // 8,
            m * K * bits // 64,
            m * K // vec,
            N * K // vec,
        ],
    ):
        if not (
            t.device == a.device
            and t.is_contiguous()
            and t.nbytes == size
            and t.data_ptr() % 16 == 0
        ):
            raise ValueError((t.shape, t.stride(), t.dtype, t.nbytes, size))
    if alpha is not None and (
        alpha.dtype != torch.float32 or alpha.numel() != 1 or alpha.device != a.device
    ):
        raise ValueError("alpha must be a device FP32 scalar")
    with torch.cuda.device(a.device):
        props = torch.cuda.get_device_properties(a.device)
        if (props.major, props.minor) != (10, 0):
            raise ValueError("requires SM100")
        out = torch.empty((m, N), device=a.device, dtype=torch.bfloat16)
        args = (
            m,
            props.multi_processor_count,
            a.device.index,
            *[x.data_ptr() for x in operands],
            alpha.data_ptr() if alpha is not None else None,
            out.data_ptr(),
        )
        fn = library(bits)
        stream = torch.cuda.current_stream().cuda_stream
        size = fn(*args, None, stream)
        if size < 0:
            raise RuntimeError(f"CUTLASS cannot implement sparse down ({size})")
        ws = a.new_empty(max(1, size), dtype=torch.uint8)
        status = fn(*args, ws.data_ptr(), stream)
        if status:
            raise RuntimeError(f"CUTLASS sparse down failed ({status})")
        return out[:rows]


if __name__ == "__main__":
    for bits in [8, 4]:
        print(library(bits).__name__, bits, flush=True)
