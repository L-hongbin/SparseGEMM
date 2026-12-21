"""Run the two missing xhigh tasks without modifying the four-task logs."""

from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import time
import traceback

import mlp_xhigh
import xhigh
from mlp_extra import COUNTS, GPU_JOBS, MODELS, tag
from report_mlp_extra import export
from queue_sparse8 import complete, run_once, start, stop, wait_idle


def generate(gpu, jobs):
    failed = []
    for base, sparse in jobs:
        model = tag(base, sparse)
        for attempt in range(3):
            if complete(model, COUNTS):
                break
            wait_idle([gpu])
            try:
                print(
                    time.ctime(), "GPU", gpu, model, "attempt", attempt + 1, flush=True
                )
                launch = mlp_xhigh.service if sparse else xhigh.service
                mode = ("xhigh", base, "mlp_extra") + (("mlp_only",) if sparse else ())
                run_once(gpu, model, launch=launch(gpu, base), mode=mode, counts=COUNTS)
                print(time.ctime(), model, "generated", flush=True)
                break
            except Exception:
                traceback.print_exc()
                if attempt == 2:
                    failed.append(model)
                else:
                    time.sleep(45)
    return failed


def main():
    os.chdir(Path(__file__).resolve().parent)
    with open(".mlp_extra.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        Path("queue_mlp_extra.pid").write_text(str(os.getpid()))
        for task, n in COUNTS.items():
            items = json.loads(Path("/tmp/q38/inputs", task + ".json").read_text())
            assert len(items) == len({target for _, target in items}) == n
        scorers = {}
        attempts = {"lcb": 0, "score": 0}
        # Keep the two BF16 runs on dedicated devices. Each quantized model
        # runs its dense control on the same GPU after the sparse run.
        with ThreadPoolExecutor(4) as pool:
            workers = [
                pool.submit(generate, gpu, jobs) for gpu, jobs in GPU_JOBS.items()
            ]
            try:
                while True:
                    done = all(w.done() for w in workers)
                    if done:
                        failed = [m for w in workers for m in w.result()]
                        if failed or not all(complete(m, COUNTS) for m in MODELS):
                            raise RuntimeError(f"Incomplete generation {failed}")
                    for phase in attempts:
                        if phase in scorers and scorers[phase].poll() in (None, 0):
                            continue
                        if attempts[phase] == 3:
                            raise RuntimeError(f"Check {phase}.mlp_extra.log")
                        attempts[phase] += 1
                        scorers[phase] = start(
                            [
                                "/tmp/ve38/bin/python",
                                "-u",
                                "score.py",
                                "mlp_extra",
                                phase,
                            ],
                            f"{phase}.mlp_extra.log",
                            {"CUDA_VISIBLE_DEVICES": ""},
                        )
                    summary = Path("summary_mlp_extra.json")
                    if summary.exists():
                        export(json.loads(summary.read_text()))
                    if done and all(proc.poll() == 0 for proc in scorers.values()):
                        print(time.ctime(), "Completed", flush=True)
                        return
                    time.sleep(45)
            finally:
                for proc in scorers.values():
                    stop(proc)


if __name__ == "__main__":
    main()
