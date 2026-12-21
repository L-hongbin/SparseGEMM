from concurrent.futures import ThreadPoolExecutor
import sys, os, time, traceback, fcntl, json
from pathlib import Path
from queue_sparse8 import wait_idle, start, stop, complete
from weight24 import service, worker, COUNTS, TAG, MODEL, SUFFIX, BASE, KIND
from sparse8 import ROOT
from xhigh import PORT
import requests


def generate(gpu):
    name = worker(gpu)
    for attempt in range(4):
        if complete(TAG, COUNTS):
            return
        while True:
            from queue_sparse8 import busy

            if not busy([gpu]):
                break
            if complete(TAG, COUNTS):
                return
            time.sleep(30)
        # Another replica can finish and release this GPU during the same poll.
        if complete(TAG, COUNTS):
            return
        args, env = service(gpu)
        log = Path(name + ".server.log")
        if log.exists():
            log.rename(f"{name}.server.{time.time_ns()}.log")
        proc = start(args, log, env, ROOT)
        client = None
        try:
            print(time.ctime(), name, "starting", proc.pid, flush=True)
            Path(name + ".server.pid").write_text(str(proc.pid))
            for _ in range(480):
                if proc.poll() is not None:
                    raise RuntimeError(f"{name} startup failed")
                if "ready to roll" in log.read_text(errors="replace"):
                    break
                time.sleep(3)
            else:
                raise TimeoutError(name)
            client = start(
                [sys.executable, "-u", "run.py", str(gpu), "xhigh", BASE, "weight24"],
                name + ".run.log",
                {"CUDA_VISIBLE_DEVICES": ""},
            )
            while client.poll() is None:
                if proc.poll() is not None:
                    raise RuntimeError(f"{name} service stopped")
                time.sleep(5)
            if client.returncode:
                raise RuntimeError(f"{name} worker failed")
            print(time.ctime(), name, "worker finished", flush=True)
            return
        except Exception:
            traceback.print_exc()
            if attempt == 3:
                raise
        finally:
            stop(client)
            stop(proc)
        time.sleep(30)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    with open(f".weight24{SUFFIX}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not (MODEL / "sparse_mlp.json").exists():
            time.sleep(10)
        with ThreadPoolExecutor(4) as pool:
            default_gpus = {"bf16": [1, 2, 3, 0], "fp8": [0, 1], "nvfp4": [2, 3]}[KIND]
            gpus = [int(x) for x in os.environ.get("Q38_GPUS", ",".join(map(str, default_gpus))).split(",")]
            list(pool.map(generate, gpus))
        assert complete(TAG, COUNTS)
        print(time.ctime(), "Generation complete", flush=True)
