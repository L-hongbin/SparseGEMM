"""Exercise native BF16 2:4 selection in the two K32 halves."""

import torch
from . import test, prefill, metadata

if __name__ == "__main__":
    torch.manual_seed(21)
    dtype = torch.bfloat16
    metadata.check(dtype)
    test.check(
        [1, 2, 3, 4, 31, 32, 33, 63, 64, 65],
        [1, 1, 1, 1, 2, 2, 2, 3, 4, 1],
        True,
        dtype,
    )
    test.sass(
        test.check([17, 67, 129, 511, 4097, 65535], [2, 3, 1, 4, 7, 8], False, dtype)
    )
    for n, p in [(1, 0), (17, 3), (64, 65), (129, 127), (257, 0)]:
        prefill.case([n], [p], kv_dtype=dtype)
    prefill.case([1, 191, 64, 257], [128, 0, 7, 129], kv_dtype=dtype)
