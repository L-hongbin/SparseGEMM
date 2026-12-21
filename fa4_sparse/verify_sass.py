"""Check sparse descriptors in cuobjdump output from a fresh FA4 JIT run."""

import re
import subprocess
import sys
from pathlib import Path


def verify(path):
    text = subprocess.check_output(["cuobjdump", "--dump-sass", str(path)], text=True)
    values = {}
    found = set()
    for raw in text.splitlines():
        line = raw.strip().split(" ;")[0]
        if "Function :" in line:
            values.clear()
        mov = re.search(r"UMOV (UR\d+), (0x[\da-f]+)", line)
        if mov:
            values[mov[1]] = mov[2]
        mma = re.search(r"(UTC[HQ]MMA\S*) tmem.*idesc\[(UR\d+)\]", line)
        if not mma or mma[2] not in values:
            continue
        register = mma[2]
        value = int(values[register], 16)
        if value & 4 and mma[1] not in found:
            found.add(mma[1])
            print(path.name, register, hex(value), "sparse_bit=1", line, sep="\n")
    return found


if __name__ == "__main__":
    ops = set()
    for path in sorted(Path(sys.argv[1]).rglob("*.cubin")):
        if "_True_TrueFlashAttentionForwardSm100" in path.name:
            ops.update(verify(path))
    if not all(
        any(op.startswith(expected) for op in ops)
        for expected in ["UTCHMMA", "UTCQMMA"]
    ):
        raise RuntimeError("Missing sparse BF16 or FP8 descriptor")
