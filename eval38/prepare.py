from pathlib import Path
import csv, json, random, sys

root = Path("/tmp/q38")
data = root / "inputs"
data.mkdir(exist_ok=True)


def save(name, items):
    print(name, len(items), flush=True)
    (data / (name + ".json")).write_text(json.dumps(items))


def img(b):
    global n
    n += 1
    p = data / f"{n}.img"
    p.write_bytes(b)
    return {"image": str(p)}


n = 0
save(
    "ifbench",
    [
        ([x["prompt"]], x["key"])
        for x in map(json.loads, open("/tmp/if38/data/IFBench_test.jsonl"))
    ],
)
g = []
rng = random.Random(42)
for x in csv.DictReader(open(root / "dataset/gpqa_diamond.csv")):
    a = [x["Correct Answer"]] + [x[f"Incorrect Answer {j}"] for j in range(1, 4)]
    order = list(range(4))
    rng.shuffle(order)
    g.append(
        (
            [
                x["Question"]
                + "\n"
                + "\n".join(f"{c}. {a[k]}" for c, k in zip("ABCD", order))
                + "\nGive your final answer as a single letter (A, B, C or D)."
            ],
            "ABCD"[order.index(0)],
        )
    )
save("gpqa", g)
import pyarrow.parquet as pq

save(
    "realworldqa",
    [
        ([img(x["image"]["bytes"]), x["question"]], x["answer"])
        for f in sorted((root / "RealworldQA/data").glob("*parquet"))
        for b in pq.ParquetFile(f).iter_batches(16)
        for x in b.to_pylist()
    ],
)
sys.path.append("/tmp/ve38/lib/python3.12/site-packages")
from tfrecord.reader import tfrecord_loader

er = []
for x in tfrecord_loader("/tmp/er38/data/erqa.tfrecord", None):
    q = x["question"].decode()
    bs = x["image/encoded"]
    if isinstance(bs, bytes):
        bs = [bs]
    pieces = []
    prev = 0
    indices = list(x["visual_indices"]) or [0] * len(bs)
    assert len(indices) == len(bs)
    for i, b in zip(indices, bs):
        if i > prev:
            pieces.append(q[prev:i])
        pieces.append(img(b))
        prev = i
    pieces.append(q[prev:])
    er.append((pieces, x["answer"].decode()))
save("erqa", er)
od = []
for x in json.load(open(root / "od15.json")):
    p = root / "OmniDocBench/images" / x["page_info"]["image_path"]
    assert p.exists(), p
    od.append(
        (
            [
                {"image": str(p)},
                "Transcribe this document page in reading order into Markdown. Preserve the original text and language. Use HTML for tables and LaTeX for math with $ and $$ delimiters. Omit page headers, footers, page numbers and figures. Output only the Markdown without a wrapping code fence.",
            ],
            p.stem,
        )
    )
save("omni", od)
from types import SimpleNamespace

src = Path("/tmp/lcb38/lcb_runner/prompts/code_generation.py").read_text()
exec(
    src[src.index("class PromptConstants") : src.index("def get_oaireason")].replace(
        ": CodeGenerationProblem", ""
    )
)
lc = []
for f in sorted((root / "code_generation_lite").glob("test*.jsonl")):
    with open(f) as h:
        for x in map(json.loads, h):
            lc.append(
                (
                    [get_generic_question_template_answer(SimpleNamespace(**x))],
                    str(x["question_id"]),
                )
            )
save("lcb", lc)
