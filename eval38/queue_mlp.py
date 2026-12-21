"""Resume all MLP-only tasks and update grades as tasks complete."""

import os, time, sys, fcntl, traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from queue_sparse8 import wait_idle, complete, run_once, start
from mlp_xhigh import BASES, COUNTS, service, name


def evaluate(gpu, base):
    tag = name(base)
    for attempt in range(3):
        if complete(tag, COUNTS):
            return
        wait_idle([gpu])
        print(time.ctime(), "Starting", gpu, tag, attempt, flush=True)
        try:
            run_once(
                gpu,
                tag,
                launch=service(gpu, base),
                mode=("xhigh", base, "mlp_only"),
                counts=COUNTS,
            )
            print(time.ctime(), tag, "complete", flush=True)
            return
        except Exception:
            traceback.print_exc()
            if attempt == 2:
                raise
            time.sleep(45)


def main():
    os.chdir(Path(__file__).resolve().parent)
    with open(".mlp.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        Path("queue_mlp.pid").write_text(str(os.getpid()))
        with ThreadPoolExecutor(len(BASES)) as pool:
            runs = [pool.submit(evaluate, i, b) for i, b in enumerate(BASES)]
            while True:
                done = all(f.done() for f in runs)
                if Path("score_mlp.py").exists():
                    score = start(
                        ["/tmp/ve38/bin/python", "-u", "score_mlp.py"],
                        "score_mlp.log",
                        {"CUDA_VISIBLE_DEVICES": ""},
                    )
                    rc = score.wait()
                    if rc:
                        print(time.ctime(), "Check score_mlp.log", flush=True)
                else:
                    rc = 1
                if done:
                    for f in runs:
                        f.result()
                    if rc:
                        raise RuntimeError("final scoring failed")
                    print(time.ctime(), "Completed", flush=True)
                    return
                time.sleep(60)


if __name__ == "__main__":
    main()
