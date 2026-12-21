"""SGLang with static sparse W for both MLP projections and dense FP8 attention."""

import os, re, sys, runpy
from functools import wraps
import torch
import eval38.fp8_attention
from weight_sparse import low, tuned
from sglang.srt.models.qwen2_moe import Qwen2MoeMLP


def install():
    bits = int(os.environ["Q38_WEIGHT_BITS"])
    if bits not in (4, 8):
        raise ValueError(bits)
    implementation = os.getenv("Q38_WEIGHT_IMPL", "split2_acc")
    assert implementation in ("baseline", "fused", "split2", "split2_acc")
    original = Qwen2MoeMLP.forward
    if getattr(original, "_weight_low", False):
        return
    seen = set()

    @wraps(original)
    def forward(self, x):
        if not hasattr(self, "_sparse_states"):
            g, d = self.gate_up_proj, self.down_proj
            match = re.search(r"(?:^|\.)layers\.(\d+)\.mlp\.gate_up_proj$", g.prefix)
            if (
                not match
                or g.tp_size != 1
                or d.tp_size != 1
                or g.bias is not None
                or d.bias is not None
            ):
                raise RuntimeError(f"Unsupported layer {g.prefix}")
            if g.weight.shape != (34816, 5120 * bits // 8) or d.weight.shape != (
                5120,
                17408 * bits // 8,
            ):
                raise RuntimeError(
                    f"Unexpected shapes {g.weight.shape} {d.weight.shape}"
                )
            gs = low.prepare(g, bits)
            ds = low.prepare(d, bits)
            self._sparse_states = (gs, ds, int(match[1]))
            if implementation != "baseline":
                self._short_states = (
                    tuned.prepare(gs, 1),
                    tuned.prepare(ds, 2 if implementation.startswith("split") else 1),
                )
            g.weight.data = gs[0]
            d.weight.data = ds[0]
        if (
            x.ndim != 2
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or x.size(1) != 5120
        ):
            raise RuntimeError(f"Unsupported input {x.shape} {x.dtype}")
        if x.shape[0] == 0:
            return x
        gs, ds, num = self._sparse_states
        path = implementation if len(x) <= 64 else "baseline"
        if path == "baseline":
            gu = low.project(x.contiguous(), gs)
            y = low.project(self.act_fn(gu), ds)
        else:
            gate, down = self._short_states
            gu = tuned.project(x.contiguous(), gate)
            y = tuned.project(gu, down, fuse=True, fp32=path == "split2_acc")
        key = (num, "small" if len(x) <= 64 else "large")
        if key not in seen:
            print(
                "Q38_WEIGHT_LOW",
                bits,
                num,
                key[1],
                len(x),
                "gate_up_proj down_proj CUTLASS",
                path,
                file=sys.stderr,
                flush=True,
            )
            seen.add(key)
        return y

    forward._weight_low = True
    Qwen2MoeMLP.forward = forward


install()
if __name__ == "__main__":
    runpy.run_module("sglang.launch_server", run_name="__main__")
