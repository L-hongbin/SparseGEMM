import ctypes as ct
from functools import lru_cache
from pathlib import Path
from mlp_sparse.native import build


@lru_cache(None)
def kernel(bits):
    assert bits in (4, 8)
    path = build(Path(__file__).with_name("wgemm.cu"), bits, ["-arch=sm_100a"])
    fn = ct.CDLL(str(path)).wgemm
    fn.argtypes = [ct.c_int] * 5 + [ct.c_void_p] * 9
    fn.restype = ct.c_int64
    return fn


if __name__ == "__main__":
    for b in (8, 4):
        print(b, kernel(b), flush=True)
