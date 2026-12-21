"""Resume xhigh attention generation without touching earlier four-task results."""

import fcntl
import json
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from attn_extra import VARIANTS, COUNTS, tag
from queue_sparse8 import complete, run_once, wait_idle
from xhigh import service


def generate(job):
    gpu, base = job
    name = tag(base)
    for attempt in range(1, 6):
        if complete(name, COUNTS):
            return
        wait_idle([gpu])
        print(time.ctime(), "GPU", gpu, name, "attempt", attempt, flush=True)
        try:
            run_once(
                gpu,
                name,
                launch=service(gpu, base),
                mode=("xhigh", base, "attn_extra"),
                counts=COUNTS,
            )
            print(time.ctime(), name, "generated", flush=True)
            return
        except Exception:
            traceback.print_exc()
            if attempt == 5:
                raise
            time.sleep(45)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    with open(".attn_extra.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for task, n in COUNTS.items():
            inputs = json.loads(Path("/tmp/q38/inputs", task + ".json").read_text())
            assert len(inputs) == len({t for _, t in inputs}) == n
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(generate, enumerate(VARIANTS)))
        print(time.ctime(), "All four generations complete", flush=True)
