"""Test-only launcher. Alternate two full decode CUDA Graphs on one live KV cache."""

import os
import runpy
from collections import deque

import torch

if os.getenv("Q38_AB_BACKEND") == "tritonm":
    from tritonm import backend as target

    install = target.install
    attr, knob = "stage", "wide"
else:
    import fa4_sparse.balanced as target
    from fa4_sparse.sg_paged import install

    attr, knob = "decode", "scheduled"

from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
    FullCudaGraphBackend,
)

install()


def instrument():
    capture_one = FullCudaGraphBackend.capture_one
    replay = FullCudaGraphBackend.replay
    orig = getattr(target, attr)
    pairs = {}
    pending = deque()
    counter = 0

    def capture(self, shape_key, *args, **kwargs):
        if shape_key.size != 64:
            return capture_one(self, shape_key, *args, **kwargs)
        variants = []
        for new in (False, True):
            calls = 0

            def select(*a, **kw):
                nonlocal calls
                calls += 1
                kw[knob] = new
                return orig(*a, **kw)

            setattr(target, attr, select)
            try:
                capture_one(self, shape_key, *args, **kwargs)
            finally:
                setattr(target, attr, orig)
            assert calls > 0
            print("Q38_CAPTURE", shape_key.size, int(new), calls, flush=True)
            variants.append((self._graphs[shape_key], self._outputs[shape_key]))
        pairs[self, shape_key] = variants

    def timed(self, shape_key, *args, **kwargs):
        nonlocal counter
        variants = pairs.get((self, shape_key))
        if not variants:
            return replay(self, shape_key, *args, **kwargs)
        # ABBA in four-step groups. Only one forward writes the real KV
        # cache per step. Read events from older steps without host sync.
        phase = int((counter // 4) % 4 in (1, 2))
        self._graphs[shape_key], self._outputs[shape_key] = variants[phase]
        before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        before.record()
        out = replay(self, shape_key, *args, **kwargs)
        after.record()
        pending.append((counter, phase, before, after))
        counter += 1
        while len(pending) > 8 and pending[0][-1].query():
            n, mode, a, z = pending.popleft()
            print("Q38_GRAPH", n, mode, round(a.elapsed_time(z), 5), flush=True)
        return out

    FullCudaGraphBackend.capture_one = capture
    FullCudaGraphBackend.replay = timed


instrument()
if __name__ == "__main__":
    runpy.run_module("sglang.launch_server", run_name="__main__")
