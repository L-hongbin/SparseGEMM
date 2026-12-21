import sys, json, resource, os

for t, v in [
    (resource.RLIMIT_NPROC, 1),
    (resource.RLIMIT_FSIZE, 0),
    (resource.RLIMIT_NOFILE, 32),
    (resource.RLIMIT_CORE, 0),
    (resource.RLIMIT_AS, 4 << 30),
    (resource.RLIMIT_CPU, 90),
]:
    resource.setrlimit(t, (v, v))
from testing_util import run_test

data = json.load(sys.stdin)
r, m = run_test(data, test=data["code"], timeout=6)
print(json.dumps(dict(passed=bool(r) and all(bool(v > 0) for v in r), tested=len(r))))
