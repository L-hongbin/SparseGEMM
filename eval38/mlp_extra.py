"""Matched xhigh runs for LiveCodeBench and OmniDocBench only."""

from mlp_xhigh import BASES, name
from sparse8 import COUNTS as ALL_COUNTS

COUNTS = {task: ALL_COUNTS[task] for task in ("lcb", "omni")}


def tag(base, sparse):
    assert base in BASES
    return (name(base) if sparse else base + "_xhigh") + "_extra"


GPU_JOBS = {
    0: [("bf16", True)],
    1: [("fp8_attn8", True), ("fp8_attn8", False)],
    2: [("nvfp4_attn8", True), ("nvfp4_attn8", False)],
    3: [("bf16", False)],
}
JOBS = [job for group in GPU_JOBS.values() for job in group]
MODELS = [tag(*job) for job in JOBS]
