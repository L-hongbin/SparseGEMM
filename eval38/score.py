import json, sys, re, time, subprocess, base64, zlib, pickle, io, concurrent.futures as cf, os
from pathlib import Path

sys.path.insert(0, "/tmp/if38")
import evaluation_lib as ev
from langdetect import DetectorFactory

DetectorFactory.seed = 0
inputs = ev.read_prompt_list("/tmp/if38/data/IFBench_test.jsonl")
models = ["bf16", "fp8", "nvfp4"]
if "attn8" in sys.argv:
    models = ["fp8_attn8", "nvfp4_attn8"]
summary = Path("summary_attn8.json" if "attn8" in sys.argv else "summary.json")
if "sparse8" in sys.argv:
    from sparse8 import VARIANTS

    models = VARIANTS
    summary = Path("summary_sparse8.json")
counts = dict(ifbench=300, gpqa=198, realworldqa=765, erqa=400, lcb=1055, omni=1355)


if "mlp_extra" in sys.argv:
    from mlp_extra import MODELS as models, COUNTS as counts

    summary = Path("summary_mlp_extra.json")
elif "attn_extra" in sys.argv:
    from attn_extra import MODELS as models, COUNTS as counts

    summary = Path("summary_attn_extra.json")


if "weight24" in sys.argv:
    from weight24 import TAG, SUFFIX

    models = [TAG]
    counts = {"lcb": 1055, "omni": 1355}
    summary = Path(f"summary_weight24{SUFFIX}_extra.json")


def norm(s):
    return re.sub(
        r"^(?:the )?(?:final )?answer(?: is|:)\s*",
        "",
        s.strip().lower().replace("**", ""),
    ).strip(" \n.()$")


def grade(task, i, d, *, strip_gpqa_heading=True):
    s = d["answer"]
    t = d["target"]
    if task == "ifbench":
        x = inputs[i]
        assert x.key == t
        return ev.test_instruction_following_strict(
            x, {x.prompt: s}
        ).follow_all_instructions
    last = s.strip().splitlines()[-1] if s.strip() else ""
    if task == "gpqa" and strip_gpqa_heading:
        # Markdown headings can wrap a stand-alone answer such as "## **D**".
        # Keep the last-line rule and never select a letter from the rationale.
        last = re.sub(r"^#{1,6}[ \t]+", "", last)
    a = norm(last)
    m = re.search(r"\\boxed\{([^{}]+)\}", a)
    if m:
        a = norm(m[1])
    if t in list("ABCDE") and re.match(r"^[a-e][.) :]", a):
        a = a[0]
    return a == norm(t)


class Strings(pickle.Unpickler):
    def find_class(self, *args):
        raise ValueError()


def code_grade(item, *, monitor_cpu=False):
    i, x = item
    todo = [
        (p, Path("grades", p.parent.parent.name, f"{i}.json"))
        for p in [Path("results", m, "lcb", f"{i}.json") for m in models]
        if p.exists()
    ]
    todo = [(p, out) for p, out in todo if not out.exists()]
    if not todo:
        return
    try:
        private = json.loads(x["private_test_cases"])
    except ValueError:
        private = json.loads(
            Strings(
                io.BytesIO(zlib.decompress(base64.b64decode(x["private_test_cases"])))
            ).load()
        )
    tests = json.loads(x["public_test_cases"]) + private
    sample = json.dumps(
        dict(
            inputs=[t["input"] for t in tests],
            outputs=[t["output"] for t in tests],
            fn_name=json.loads(x["metadata"]).get("func_name"),
        )
    )
    for p, out in todo:
        d = json.loads(p.read_text())
        assert d["target"] == str(x["question_id"])
        blocks = re.findall(
            r"```(?:python3?|py)?[ \t]*\n(.*?)```", d["answer"], re.S | re.I
        )
        code = blocks[-1] if blocks else d["answer"]
        try:
            r = subprocess.run(
                ["bash", "isolate.sh"] + (["--monitor-cpu"] if monitor_cpu else []),
                input=json.dumps(dict(code=code, input_output=sample)),
                text=True,
                capture_output=True,
                timeout=100,
            )
            if r.returncode:
                raise RuntimeError(f"{p} exit {r.returncode} {r.stderr[-400:]}")
            res = json.loads(r.stdout.strip().splitlines()[-1])
        except subprocess.TimeoutExpired:
            res = {"passed": False, "timeout": True}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".tmp").write_text(json.dumps(res))
        out.with_suffix(".tmp").replace(out)


def grade_pending(item):
    try:
        code_grade(item)
    except (RuntimeError, IndexError, json.JSONDecodeError) as exc:
        if "unshare: sigprocmask unblock failed" in str(exc):
            try:
                return code_grade(item, monitor_cpu=True)
            except (RuntimeError, IndexError, json.JSONDecodeError) as retry:
                exc = retry
        print(time.ctime(), "retry pending", item[0], exc, flush=True)


def cases():
    for f in sorted(Path("/tmp/q38/code_generation_lite").glob("test*.jsonl")):
        with f.open() as h:
            yield from map(json.loads, h)


def score(*, snapshot=False):
    rows = {}
    for m in models:
        rows[m] = {}
        for task, total in counts.items():
            files = list(Path("results", m, task).glob("*.json"))
            row = rows[m][task] = dict(generated=len(files), total=total)
            if not files:
                continue
            data = {int(f.stem): json.loads(f.read_text()) for f in files}
            row["length"] = sum(d["finish"] == "length" for d in data.values())
            row["mean_tokens"] = round(
                sum(d["usage"]["completion_tokens"] for d in data.values()) / len(data)
            )
            if task == "omni":
                if (
                    not snapshot
                    and len(files) == total
                    and not Path(m + ".metrics.json").exists()
                ):
                    dest = Path("/tmp/q38/md", m)
                    dest.mkdir(parents=True, exist_ok=True)
                    for d in data.values():
                        s = re.sub(
                            r"^\x60{3}(?:markdown|md)?\s*\n|\n\x60{3}$", "", d["answer"]
                        )
                        (dest / (d["target"] + ".md")).write_text(s)
                    with open(m + ".od.log", "w") as log:
                        subprocess.run(
                            ["bash", "omni.sh", m], stdout=log, stderr=log, check=True
                        )
                if Path(m + ".metrics.json").exists():
                    v = json.load(open(m + ".metrics.json"))
                    row["score"] = round(
                        100
                        * (
                            1
                            - v["text_block"]["all"]["Edit_dist"]["ALL_page_avg"]
                            + v["table"]["all"]["TEDS"]["all"]
                            + v["display_formula"]["all"]["CDM"]["all"]
                        )
                        / 3,
                        3,
                    )
                continue
            if task == "lcb":
                vals = [
                    json.loads(p.read_text())["passed"]
                    for p in Path("grades", m).glob("*.json")
                ]
            else:
                vals = [grade(task, i, d) for i, d in data.items()]
            row.update(graded=len(vals), correct=sum(vals))
            if len(vals) == total:
                row["score"] = round(100 * sum(vals) / total, 3)
    tmp = summary.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(rows, indent=2))
    tmp.replace(summary)
    return all("score" in r for m in rows.values() for r in m.values())


if __name__ == "__main__":
    if "--snapshot" in sys.argv:
        score(snapshot=True)
    elif "lcb" in sys.argv:
        last = 0
        while last < counts["lcb"] * len(models):
            n = sum(len(list(Path("results", m, "lcb").glob("*.json"))) for m in models)
            if n > last:
                with cf.ThreadPoolExecutor(5) as pool:
                    it = enumerate(cases())
                    import itertools

                    while batch := list(itertools.islice(it, 12)):
                        list(
                            pool.map(
                                (
                                    grade_pending
                                    if "mlp_extra" in sys.argv
                                    or "attn_extra" in sys.argv
                                    or "weight24" in sys.argv
                                    else code_grade
                                ),
                                batch,
                            )
                        )
                last = sum(len(list(Path("grades", m).glob("*.json"))) for m in models)
                print(time.ctime(), "LCB graded", last, "generated", n, flush=True)
            if last < counts["lcb"] * len(models):
                time.sleep(180)
    else:
        while not score():
            time.sleep(90)
