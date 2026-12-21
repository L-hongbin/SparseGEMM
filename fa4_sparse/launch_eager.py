from fa4_sparse.sglang_adapter import install

install()
if __name__ == "__main__":
    import runpy

    runpy.run_module("sglang.launch_server", run_name="__main__")
