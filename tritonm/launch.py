"""Run with python -m tritonm.launch so spawned workers install the same adapter."""

from tritonm.backend import install

install()

if __name__ == "__main__":
    import runpy

    runpy.run_module("sglang.launch_server", run_name="__main__")
