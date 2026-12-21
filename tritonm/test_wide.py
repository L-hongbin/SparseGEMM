"""Check real sparse TC instructions, metadata ordering, masking and scaled outputs."""

import torch
from . import backend, metadata, test

if __name__ == "__main__":
    torch.manual_seed(38)
    backend.WIDE = True
    for dtype in (torch.float8_e4m3fn, torch.bfloat16):
        metadata.check(dtype, wide=True)
        lens = [
            1,
            2,
            3,
            4,
            5,
            31,
            32,
            33,
            63,
            64,
            65,
            95,
            96,
            97,
            127,
            128,
            129,
            130,
            131,
            132,
            159,
            160,
            161,
            191,
            192,
            193,
            255,
            256,
            257,
            511,
            512,
            513,
        ]
        test.check(lens, [1] * 32, True, dtype)
        kernel = test.check(
            lens + [1025, 4097, 32767, 65535],
            [1, 2, 3, 4, 5, 6, 7, 8] * 4 + [3, 5, 7, 8],
            False,
            dtype,
        )
        test.sass(kernel, wide=True)
