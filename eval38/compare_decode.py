"""Bucket 64-way decode logs by mean context length, even for in-flight jobs."""

from pathlib import Path
from statistics import median
import re
import sys


def rates(path):
    raw = path.read_text(errors="replace")
    return [
        (int(tokens) / 64, float(rate))
        for tokens, rate in re.findall(
            r"Decode batch, #running-req: 64, #full token: (\d+), .*?gen throughput \(token/s\): ([\d.]+)",
            raw,
        )
    ]


if __name__ == "__main__":
    for base in ("fp8", "nvfp4"):
        for backend in ("attn8", "tritonm", "fa4_sparse"):
            tag = f"{base}_{backend}_xhigh"
            path = Path(tag + ".server.log")
            if not path.exists():
                continue
            vals = rates(path)
            row = []
            for a, b in [
                (1024, 2048),
                (2048, 4096),
                (4096, 8192),
                (8192, 16384),
                (16384, 32768),
            ]:
                v = [r for n, r in vals if a <= n < b]
                if v:
                    row.append((a, b, len(v), round(median(v), 1)))
            print(tag, row)
