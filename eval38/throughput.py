"""Effective output rate per GPU second including decode tails and user-side waits."""

import re, statistics, datetime, csv, json, sys
from pathlib import Path


def read_log(name):
    logs = Path(name + ".server.log").read_text(errors="replace")
    t0 = re.search(
        r"\[(\d+-\d+-\d+ \d+:\d+:\d+)\] The server is fired up and ready to roll!", logs
    )[1]
    t0 = datetime.datetime.fromisoformat(t0)
    times = re.findall(
        r"^(\d\d:\d\d:\d\d)", Path(name + ".run.log").read_text(), flags=re.M
    )
    t1 = datetime.datetime.combine(t0.date(), datetime.time.fromisoformat(times[-1]))
    if t1 < t0:
        t1 += datetime.timedelta(days=1)
    rates = [
        (int(n), float(r))
        for b, n, r in re.findall(
            r"Decode batch, #running-req: (\d+), #full token: (\d+), .*?gen throughput \(token/s\): ([\d.]+)",
            logs,
        )
        if int(b) == 64
    ]
    return (t1 - t0).total_seconds(), rates


def stats(name, logs, expected):
    run = [read_log(log) for log in logs]
    seconds = sum(t for t, rat in run)
    rates = [row for t, rat in run for row in rat]
    paths = list(Path("results", name).glob("*/*.json"))
    assert len(paths) == expected
    tokens = sum(json.loads(p.read_text())["usage"]["completion_tokens"] for p in paths)
    row = [name, len(paths), int(seconds), tokens, round(tokens / seconds, 2)]
    for low, high in [(128, 256), (256, 512), (512, 1024), (1024, 1536)]:
        v = [r for n, r in rates if low * 1024 <= n < high * 1024]
        row.extend([len(v), round(statistics.median(v), 1) if v else ""])
    return row


if __name__ == "__main__":
    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "model",
            "samples",
            "gpu_seconds",
            "completion_tokens",
            "tokens_per_gpu_second",
        ]
        + [
            f"{k}_{n}k"
            for n in (128, 256, 512, 1024)
            for k in ("n_samples", "median_tps_bs64_from")
        ]
    )
    high = "xhigh" in sys.argv
    for weights in ("fp8", "nvfp4"):
        for backend in ("attn8", "tritonm", "fa4_sparse"):
            name = weights + "_" + backend + ("_xhigh" if high else "")
            logs = [name]
            if not high and backend == "attn8":
                logs.append(name + (".1" if weights == "fp8" else ".2"))
            if high and len(list(Path("results", name).glob("*/*.json"))) < 1663:
                continue
            writer.writerow(stats(name, logs, 1663 if high else 4073))
