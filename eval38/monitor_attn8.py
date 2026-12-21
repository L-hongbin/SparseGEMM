"""Wait for a new full score, process failure or timeout. Do not access GPU state."""

import json
from pathlib import Path
import sys
import time
from datetime import datetime, timezone


def summary():
    return {
        m: {task: info["score"] for task, info in d.items() if "score" in info}
        for m, d in json.loads(Path("summary_attn8.json").read_text()).items()
    }


def tail(f):
    with f.open("rb") as h:
        h.seek(max(0, f.stat().st_size - 3072))
        return h.read().decode(errors="replace")


def problems():
    for pattern in ["*.attn8.log", "*attn8*.server.log", "*attn8*.run.log"]:
        for path in Path(".").glob(pattern):
            log = tail(path)
            if any(
                s in log
                for s in [
                    "Traceback (most recent call last)",
                    "Scheduler hit an exception",
                    "Connection refused",
                    "Illegal memory access",
                    "CUDA out of memory",
                ]
            ):
                return str(path)
    return None


end = time.monotonic() + float(sys.argv[1])
prev = summary()
while time.monotonic() < end and sum(map(len, prev.values())) < 12:
    if summary() != prev or problems():
        break
    time.sleep(min(15, max(0, end - time.monotonic())))
print(datetime.now(timezone.utc).isoformat(), problems() or "no recent errors")
import report
