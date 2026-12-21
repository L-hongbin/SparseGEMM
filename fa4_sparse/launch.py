"""Opt-in native SGLang FA4 paged sparse path, installed in spawned workers."""

from fa4_sparse.sg_paged import install

install()
if __name__ == "__main__":
    import runpy

    runpy.run_module("sglang.launch_server", run_name="__main__")
