"""Use python -m mlp_sparse.launch with standard SGLang arguments."""

import os
import runpy

if os.environ.get("MLP_CHECK_DENSE_FP8_ATTN") == "1":
    import eval38.fp8_attention  # Install the identical dense attention checks.
from mlp_sparse.backend import install

install()
if __name__ == "__main__":
    runpy.run_module("sglang.launch_server", run_name="__main__")
