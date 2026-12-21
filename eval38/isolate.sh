#!/bin/bash
judge=(/judge.py)
if [[ "${1:-}" == --monitor-cpu ]]; then
    # Keep the supervisor inside the same unprivileged chroot. The judge
    # itself still sets its original CPU and per-test limits.
    judge=(-c '
import json, os, signal, sys
pid = os.fork()
if pid == 0:
    os.execv(sys.executable, [sys.executable, "-B", "/judge.py"])
_, status, usage = os.wait4(pid, 0)
code = os.waitstatus_to_exitcode(status)
cpu = usage.ru_utime + usage.ru_stime
if code == -signal.SIGKILL and cpu >= 90:
    print(json.dumps(dict(passed=False, timeout=True, cpu_seconds=cpu, signal=-code)))
elif code:
    sys.exit(f"judge exit {code}, CPU time {cpu}")
')
fi
exec env -i PATH=/usr/bin:/bin OPENBLAS_NUM_THREADS=1 /usr/bin/unshare --net --ipc --pid --fork --kill-child /usr/bin/setpriv --no-new-privs /usr/sbin/chroot --userspec=65534:65534 --groups=65534 /tmp/jail38 /usr/bin/python3.12 -B "${judge[@]}"
