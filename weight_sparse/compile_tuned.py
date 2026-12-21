from pathlib import Path
from functools import lru_cache
import ctypes as ct
from mlp_sparse.native import build


@lru_cache(None)
def kernel(bits, tile):
    assert bits in (8, 4) and tile in (64, 128)
    path = build(
        Path(__file__).with_name("wgemm_tuned.cu"),
        bits,
        ["-arch=sm_100a", f"-DTILE_N={tile}"],
    )
    op = ct.CDLL(str(path)).wgemm
    op.argtypes = [ct.c_int] * 6 + [ct.c_void_p] * 9
    op.restype = ct.c_int64
    return op


if __name__ == "__main__":
    import sys

    print(kernel(*map(int, sys.argv[1:])))
