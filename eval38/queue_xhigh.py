"""Keep one model per GPU and start the next when the previous one finishes."""

from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
from queue import Queue, Empty
import time, traceback
from queue_sparse8 import complete, run_once, wait_idle, start
from xhigh import BASES, COUNTS, service


def evaluate(gpu, jobs):
    failed = []
    while True:
        try:
            base = jobs.get_nowait()
        except Empty:
            return failed
        name = base + "_xhigh"
        for attempt in range(3):
            if complete(name, COUNTS):
                break
            wait_idle([gpu])
            try:
                print(
                    time.ctime(), "GPU", gpu, name, "attempt", attempt + 1, flush=True
                )
                run_once(
                    gpu,
                    name,
                    launch=service(gpu, base),
                    mode=("xhigh", base),
                    counts=COUNTS,
                )
                print(time.ctime(), name, "generated", flush=True)
                break
            except Exception:
                traceback.print_exc()
                if attempt == 2:
                    failed.append(name)
                else:
                    time.sleep(30)


def main():
    os.chdir(Path(__file__).resolve().parent)
    with open(".xhigh.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        Path("queue_xhigh.pid").write_text(str(os.getpid()))
        jobs = Queue()
        for base in BASES:
            if not complete(base + "_xhigh", COUNTS):
                jobs.put(base)
        with ThreadPoolExecutor(4) as pool:
            workers = [pool.submit(evaluate, gpu, jobs) for gpu in range(4)]
            failed = [name for worker in workers for name in worker.result()]
        print(time.ctime(), "Generation finished, failed groups", failed, flush=True)
        final = start(
            ["/tmp/ve38/bin/python", "-u", "score_xhigh.py", "--once"],
            "score_xhigh.log",
            {"CUDA_VISIBLE_DEVICES": ""},
        )
        if final.wait() or failed:
            raise RuntimeError("Check generation and score_xhigh.log")
        print(time.ctime(), "Completed", flush=True)


if __name__ == "__main__":
    main()
