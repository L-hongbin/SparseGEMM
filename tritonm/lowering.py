"""Private Gluon lowering for the TMEM/SMEM 128x256x{64,128} PV operation."""

import hashlib
import re
import types
from pathlib import Path
from triton.backends.nvidia.compiler import CUDABackend
from triton.experimental.gluon._runtime import GluonJITFunction

_KEY = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_OPS = {
    "f8f6f4": (2, 138477584),
    "f16": (4, 138478736),  # SM100 kind::f16 with BF16 A and B in the descriptor
}
_MMA = re.compile(
    r"(@%p\d+) tcgen05\.mma\.cta_group::1\.kind::(f8f6f4|f16) "
    r"\[ (%r\d+) \+ 0 \], \[ (%r\d+) \+ (\d+) \], (%rd\d+), (%r\d+), (%p\d+);"
)


def lower(ptx):
    # QK has two SMEM descriptors. Only PV has its A operand in TMEM.
    matches = list(_MMA.finditer(ptx))
    if not matches:
        raise RuntimeError("Missing TMEM/SMEM PV operation")
    pred, kind, d, a, _, _, desc, init = matches[0].groups()
    base_count, expected = _OPS[kind]
    count = len(matches)
    # Wide decode accumulates in TMEM iff the loop index exceeds the split
    # start. Retain that predicate on the first sparse instruction only.
    if count == base_count:
        reset = re.search(r"mov.pred\s+" + init + r", 0;", ptx)
    elif count == base_count * 2:
        reset = re.search(r"setp.gt.s32\s+" + init + r", %r\d+, %r\d+;", ptx)
    else:
        raise RuntimeError("Unexpected number of dense PV instructions")
    if not reset or not re.search(r"mov.b32\s+" + desc + f", {expected};", ptx):
        raise RuntimeError("Incompatible PV descriptor or reset mode")
    # Every two dense K steps consume one compressed 8-column A fragment.
    # Per 64 keys, FP8 uses one K64 and BF16 two K32 instructions.
    # Metadata starts after the compressed fragments, with a 2-column stride.
    pieces = []
    last = 0
    for i, m in enumerate(matches):
        opred, okind, od, oa, offset, b, odesc, use = m.groups()
        if (
            (opred, okind, od, oa, odesc) != (pred, kind, d, a, desc)
            or int(offset) != i * 8
            or (i and not re.search(r"mov.pred\s+" + use + r", (-1|1);", ptx))
        ):
            raise RuntimeError("Unexpected PV operand layout or accumulation predicate")
        pieces.append(ptx[last : m.start()])
        last = m.end()
        if i % 2:
            continue
        pieces.append(f"""{{ .reg .b32 sparse_desc, packed_addr, meta_addr;
    or.b32 sparse_desc, {desc}, 4;
    add.u32 packed_addr, {a}, {4*i};
    add.u32 meta_addr, {a}, {count*4+i};
    {pred} tcgen05.mma.sp.cta_group::1.kind::{kind} [{d}], [packed_addr], {b}, [meta_addr], sparse_desc, {use};
    }}""")
    pieces.append(ptx[last:])
    return "".join(pieces)


class SparseBackend(CUDABackend):
    def hash(self):
        return super().hash() + _KEY

    def make_ptx(self, *args, **kwargs):
        return lower(super().make_ptx(*args, **kwargs))


class SparseKernel(GluonJITFunction):
    def create_binder(self):
        result = super().create_binder()
        fn = self.compile
        self.compile = types.FunctionType(
            fn.__code__,
            dict(fn.__globals__, make_backend=SparseBackend),
            fn.__name__,
            fn.__defaults__,
            fn.__closure__,
        )
        self.compile.__kwdefaults__ = fn.__kwdefaults__
        return result
