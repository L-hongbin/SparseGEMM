"""Supervise one FP8 attention replica. The first four GPUs are used in pairs."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import select
import signal
import subprocess as sp
import sys
import time

from verify_attn8 import prefix

os.chdir(Path(__file__).resolve().parent)
parser = argparse.ArgumentParser()
parser.add_argument("gpu", type=int, choices=range(4))
parser.add_argument("--after", nargs=2, type=int, metavar=("RUNNER", "SERVER"))
args = parser.parse_args()
gpu = args.gpu
tag = prefix(gpu)
name = tag.split(".")[0]
model = name.split("_")[0]
lock = open(f".{tag}.lock", "a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
counts = dict(ifbench=300, gpqa=198, realworldqa=765, erqa=400, lcb=1055, omni=1355)


def check_complete(key):
    for task, n in counts.items():
        if {f.stem for f in Path("results", key, task).glob("*.json")} != set(
            map(str, range(n))
        ):
            return False
    return True


def watch(pid, cmd):
    fd = os.pidfd_open(pid)
    actual = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    if cmd not in actual:
        raise RuntimeError(f"Process mismatch for {pid}")
    p = select.poll()
    p.register(fd, select.POLLIN)
    return fd, p


def stop(fd, poll):
    if not poll.poll(0):
        signal.pidfd_send_signal(fd, signal.SIGTERM)
        if not poll.poll(180000):
            raise RuntimeError("Server still running")
    os.close(fd)


def start(cmd, log, mode="a"):
    with open(log, mode) as f:
        return sp.Popen(cmd, stdout=f, stderr=sp.STDOUT, stdin=sp.DEVNULL)


if args.after:
    old_worker, old_server = args.after
    _, worker_poll = watch(old_worker, f"python run.py {gpu} ")
    old_fd, old_poll = watch(
        old_server,
        f"sglang.launch_server --model-path {Path('../../model').resolve()}/Qwen3.8-27B-{model.upper()} --port {31200+gpu} ",
    )
    print("Waiting for baseline", model, flush=True)
    worker_poll.poll()
    if not check_complete(model):
        raise RuntimeError("Baseline incomplete. Leaving original service untouched.")
    print("Baseline generation complete", flush=True)
    stop(old_fd, old_poll)
    time.sleep(12)

pidfile = Path(f"{tag}.server.pid")
logfile = Path(f"{tag}.server.log")
while not check_complete(name):
    server = None
    if (
        not pidfile.exists()
        or not Path(f"/proc/{pidfile.read_text().strip()}").exists()
    ):
        if logfile.exists():
            logfile.rename(f"{tag}.server.{int(time.time())}.log")
        server = start(["bash", "serve_fp8attn.sh", str(gpu)], logfile, "w")
        pidfile.write_text(str(server.pid))
        time.sleep(3)
    pid = int(pidfile.read_text())
    fd, poll = watch(
        pid,
        f"fp8_attention.py --model-path {Path('../../model').resolve()}/Qwen3.8-27B-{model.upper()} --port {31210+gpu} ",
    )
    print("Waiting for TRTLLM-GEN", pid, flush=True)
    for _ in range(360):
        if poll.poll(0):
            raise RuntimeError(f"Service {pid} exited during load, see {logfile}")
        if "ready to roll" in logfile.read_text(errors="replace"):
            break
        time.sleep(3)
    else:
        raise TimeoutError("Service startup")
    print("Checking service and running benchmark", time.ctime(), flush=True)
    worker = start(
        [sys.executable, "-u", "run.py", str(gpu), "attn8"], f"{tag}.run.log"
    )
    while worker.poll() is None and not poll.poll(5000):
        pass
    if poll.poll(0) and worker.poll() is None:
        print("Server exited during generation, resuming from files", flush=True)
        worker.terminate()
        worker.wait()
        os.close(fd)
        if server is not None:
            server.wait()
        time.sleep(20)
        continue
    if worker.wait() != 0:
        raise RuntimeError("Generation or verification failed. See run log.")
    stop(fd, poll)
    if server is not None:
        server.wait()
    print("Replica finished", time.ctime(), flush=True)
    # Another replica can still own the remaining tasks.
    break
