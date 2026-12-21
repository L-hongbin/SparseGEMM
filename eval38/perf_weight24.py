"""Same xhigh service and fixed work as the matched dense baseline, plus a separate GPU trace."""

import collections, fcntl, gzip, json, statistics, time, sys
import requests
from queue_sparse8 import start, stop, busy
from sparse8 import ROOT
from weight24 import switch, verify_projections, MODEL, BITS, KIND, SUFFIX, IMPL, DOWN_ONLY
import perf_xhigh_final as bench

OUT = ROOT / "weight_sparse"
GPU = int(__import__("os").environ.get("Q38_GPU", "5"))
if IMPL != "baseline":
    assert BITS != 16 and IMPL in ("split2", "split2_acc", "fused")
    SUFFIX += "_" + IMPL


def trace(ids):
    folder = OUT / f"trace{SUFFIX}-{time.time_ns()}"
    folder.mkdir()
    r = requests.post(
        bench.URL + "/start_profile",
        json=dict(
            output_dir=str(folder),
            activities=["CPU", "GPU"],
            with_stack=False,
            record_shapes=True,
        ),
        timeout=120,
    )
    r.raise_for_status()
    try:
        bench.measure(ids[:1], 4)
    finally:
        requests.post(bench.URL + "/stop_profile", timeout=180).raise_for_status()
    path = next(folder.glob("*.trace.json.gz"))
    audit_trace(path)


def audit_trace(path):
    with gzip.open(path, "rt") as f:
        events = json.load(f)["traceEvents"]
    kernels = collections.Counter(e["name"] for e in events if e.get("cat") == "kernel")
    cslt = [e for e in events if e.get("name") == "aten::_cslt_sparse_mm"]
    calls = collections.Counter(str(e.get("args", {}).get("Input Dims")) for e in cslt)
    print("trace", path, "cslt ops", len(cslt), calls.most_common(3), flush=True)
    print("GPU kernels", [(k[:140], v) for k, v in kernels.most_common(17)], flush=True)
    launches = {
        e["args"]["correlation"] for e in events if e.get("name") == "cudaGraphLaunch"
    }
    stages = collections.defaultdict(collections.Counter)
    pending = None
    for e in sorted(events, key=lambda x: x.get("ts", 0)):
        if e.get("cat") != "kernel":
            continue
        if BITS != 16 and e["name"] in ("_dense", "_project_input"):
            assert pending is None
            pending = {10: "gate_up_proj", 34: "down_proj", 17: "down_proj"}[
                e["args"]["grid"][1]
            ]
            continue
        if BITS == 16 and "spgemm" not in e["name"]:
            continue
        if (
            BITS != 16
            and "BlockScaledSparse" not in e["name"]
            and "BlockScaledSm100" not in e["name"]
            and "SparseTensorOp" not in e["name"]
        ):
            continue
        args = e["args"]
        if args.get("graph id", 0):
            assert args["correlation"] in launches
            phase = f"decode_graph_{args['correlation']}"
        else:
            phase = "prefill"
        if BITS == 16:
            stages[phase][{136: "gate_up_proj", 20: "down_proj"}[args["grid"][1]]] += 1
        else:
            assert pending is not None
            stages[phase][pending] += 1
            pending = None
    assert pending is None
    assert len(launches) > 0 and len(stages) == len(launches) + 1
    expected = {"down_proj": 64} if DOWN_ONLY else {"gate_up_proj": 64, "down_proj": 64}
    assert all(counts == expected for counts in stages.values())
    (OUT / f"inference_trace{SUFFIX}.json").write_text(
        json.dumps(
            dict(
                path=str(path),
                cslt_ops=len(cslt),
                input_shapes=calls,
                kernels=kernels,
                sparse_dispatch=stages,
            ),
            indent=2,
        )
    )
    assert kernels and (BITS != 16 or len(cslt) >= (64 if DOWN_ONLY else 128))


def main():
    ids = bench.prompts()
    while busy([GPU]):
        time.sleep(10)
    args, env = bench.launch(KIND, "dense")
    env["CUDA_VISIBLE_DEVICES"] = str(GPU)
    args = switch(args, env)
    log = OUT / f"server{SUFFIX}.{time.time_ns()}.log"
    proc = start(args, log, env, ROOT)
    print(time.ctime(), "starting", proc.pid, log, flush=True)
    try:
        for _ in range(600):
            if proc.poll() is not None:
                raise RuntimeError("startup failed", log)
            if "ready to roll" in log.read_text(errors="replace"):
                break
            time.sleep(2)
        else:
            raise TimeoutError(log)
        info = requests.get(bench.URL + "/server_info", timeout=25).json()
        assert info["model_path"] == str(MODEL)
        bench.measure(ids, 128)
        text = log.read_text(errors="replace")
        bench.verify(KIND, "dense", text, info)
        verify_projections(text)
        if IMPL != "baseline":
            import re

            ids_seen = re.findall(
                rf"Q38_WEIGHT_LOW {BITS} (\d+) small 64 gate_up_proj down_proj CUTLASS {IMPL}\b",
                text,
            )
            assert set(map(int, ids_seen)) == set(range(64)), len(ids_seen)
        if "--trace-only" not in sys.argv:
            rows = []
            for _ in range(3):
                rows.append(bench.measure(ids, bench.LENGTH))
                print(time.ctime(), rows[-1], flush=True)
            orig = json.loads((bench.OUT / f"{KIND}_dense.json").read_text())
            assert orig["cmd"][1:] == bench.launch(KIND, "dense")[0][1:]
            assert (
                orig["prompt_tokens"] == sum(map(len, ids))
                and orig["length"] == bench.LENGTH
                and orig["batch"] == len(ids)
            )
            med = statistics.median(v["tps"] for v in rows)
            report = dict(
                model=str(MODEL),
                implementation=IMPL,
                log=log.name,
                cmd=args,
                batch=len(ids),
                length=bench.LENGTH,
                rounds=rows,
                tps=med,
                dense=orig["tps"],
                delta_pct=100 * (med / orig["tps"] - 1),
            )
            (OUT / f"performance{SUFFIX}.json").write_text(json.dumps(report, indent=2))
            print("throughput", med, "delta_pct", report["delta_pct"], flush=True)
        trace(ids)
    finally:
        stop(proc)


if __name__ == "__main__":
    with (bench.OUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
