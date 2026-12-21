"""Start four independent sparse FP8 evaluations only after all prior scores exist."""

from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import socket
import subprocess as sp
import sys
import time
import traceback

from comparison_sparse8 import table
from sparse8 import COUNTS, PORT, ROOT, VARIANTS, service

PRIOR = {
    "summary.json": ("bf16", "fp8", "nvfp4"),
    "summary_attn8.json": ("fp8_attn8", "nvfp4_attn8"),
}
SPARSE = {"summary_sparse8.json": VARIANTS}


def pending(groups):
    missing = []
    for filename, variants in groups.items():
        path = Path(filename)
        rows = json.loads(path.read_text()) if path.exists() else {}
        for variant in variants:
            for task, n in COUNTS.items():
                row = rows.get(variant, {}).get(task, {})
                if (
                    row.get("total") != n
                    or row.get("generated") != n
                    or row.get("graded", n if task == "omni" else 0) != n
                    or not isinstance(row.get("score"), (int, float))
                    or not math.isfinite(row["score"])
                ):
                    missing.append(f"{variant}/{task}")
    return missing


def busy(gpus):
    usage = sp.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=30,
    )
    memory = dict(tuple(map(int, row.split(","))) for row in usage.splitlines())
    for gpu in gpus:
        if memory[gpu] >= 1024:
            return f"GPU {gpu} in use"
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", PORT + gpu))
            except OSError:
                return f"port {PORT + gpu} in use"
    return ""


def wait_idle(gpus):
    while True:
        try:
            reason = busy(gpus)
            if not reason:
                return
            print(time.ctime(), reason, flush=True)
        except (sp.SubprocessError, ValueError, KeyError) as e:
            print(time.ctime(), "GPU check failed", e, flush=True)
        time.sleep(60)


def complete(name, counts=COUNTS):
    return all(
        {p.stem for p in Path("results", name, t).glob("*.json")}
        == set(map(str, range(n)))
        for t, n in counts.items()
    )


def start(args, log, env=None, cwd=None):
    with open(log, "a") as f:
        return sp.Popen(
            args,
            stdin=sp.DEVNULL,
            stdout=f,
            stderr=sp.STDOUT,
            env={**os.environ, **(env or {})},
            cwd=cwd,
            start_new_session=True,
        )


def stop(proc):
    if proc is not None and proc.poll() is None:
        proc.terminate()
        proc.wait(timeout=180)


def run_once(gpu, name, *, launch=None, mode=("sparse8",), counts=COUNTS):
    args, env = launch if launch is not None else service(gpu)
    log = Path(name + ".server.log")
    if log.exists():
        log.rename(f"{name}.server.{time.time_ns()}.log")
    server = start(args, log, env, ROOT)
    worker = None
    try:
        Path(name + ".server.pid").write_text(str(server.pid))
        print(time.ctime(), name, "loading", server.pid, flush=True)
        for _ in range(480):
            if server.poll() is not None:
                raise RuntimeError(f"Service exited during load, see {log}")
            if "ready to roll" in log.read_text(errors="replace"):
                break
            time.sleep(3)
        else:
            raise TimeoutError(f"Startup timed out, see {log}")
        worker = start(
            [sys.executable, "-u", "run.py", str(gpu), *mode],
            name + ".run.log",
            {"CUDA_VISIBLE_DEVICES": ""},
        )
        while worker.poll() is None:
            if server.poll() is not None:
                raise RuntimeError(f"Service exited while generating, see {log}")
            time.sleep(5)
        if worker.returncode or not complete(name, counts):
            raise RuntimeError(
                f"Verification or generation incomplete, see {name}.run.log"
            )
    finally:
        stop(worker)
        stop(server)


def evaluate(gpu):
    name = VARIANTS[gpu]
    for attempt in range(3):
        if complete(name):
            return
        wait_idle([gpu])
        try:
            run_once(gpu, name)
            print(time.ctime(), name, "generated", flush=True)
            return
        except Exception:
            if attempt == 2:
                raise
            traceback.print_exc()
            time.sleep(60)


def main():
    os.chdir(Path(__file__).resolve().parent)
    if sys.argv[1:] == ["--check"]:
        print("Prior scores pending", pending(PRIOR))
        print("Sparse scores pending", len(pending(SPARSE)))
        return
    with open(".sparse8.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        Path("queue_sparse8.pid").write_text(str(os.getpid()))
        previous = None
        while missing := pending(PRIOR):
            if missing != previous:
                print(time.ctime(), "Waiting for scores", missing, flush=True)
                previous = missing
            time.sleep(60)
        jobs = [i for i, name in enumerate(VARIANTS) if not complete(name)]
        if jobs:
            wait_idle(jobs)
        print(time.ctime(), "Prior scores complete, starting", jobs, flush=True)
        scorers = {}
        try:
            with ThreadPoolExecutor(4) as pool:
                futures = [pool.submit(evaluate, gpu) for gpu in jobs]
                failures = {}
                while True:
                    for f in futures:
                        if f.done():
                            f.result()
                    if not pending(SPARSE) and all(f.done() for f in futures):
                        break
                    for phase in ("lcb", "score"):
                        if phase in scorers:
                            code = scorers[phase].poll()
                            if code is None or code == 0:
                                continue
                            failures[phase] = failures.get(phase, 0) + 1
                            if failures[phase] > 3:
                                raise RuntimeError(f"Check {phase}.sparse8.log")
                        scorers[phase] = start(
                            [
                                "/tmp/ve38/bin/python",
                                "-u",
                                "score.py",
                                "sparse8",
                                phase,
                            ],
                            f"{phase}.sparse8.log",
                            {"CUDA_VISIBLE_DEVICES": ""},
                        )
                    time.sleep(30)
        finally:
            for proc in scorers.values():
                stop(proc)
        with open("comparison_sparse8.csv", "w", newline="") as out:
            csv.writer(out).writerows(table())
        print(time.ctime(), "Complete, see comparison_sparse8.csv", flush=True)


if __name__ == "__main__":
    main()
