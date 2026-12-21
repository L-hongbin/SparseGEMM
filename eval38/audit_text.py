"""Offline consistency checks for GPQA Diamond and IFBench. Use /tmp/ve38/bin/python."""

import csv
import collections
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from score import ev, inputs, grade

base = Path("/tmp/q38")
gp = json.loads((base / "inputs/gpqa.json").read_text())
ip = json.loads((base / "inputs/ifbench.json").read_text())
assert ip == [[[q.prompt], q.key] for q in inputs]
with (base / "dataset/gpqa_diamond.csv").open() as f:
    original = list(csv.DictReader(f))
assert len(original) == len(gp) == 198 and len(ip) == 300
rng = random.Random(42)
for row, ([prompt], target) in zip(original, gp):
    choices = [row["Correct Answer"]] + [
        row[f"Incorrect Answer {i}"] for i in range(1, 4)
    ]
    rng.shuffle(choices)
    assert choices[ord(target) - 65] == row["Correct Answer"]
    assert (
        prompt
        == row["Question"]
        + "\n"
        + "\n".join(f"{c}. {a}" for c, a in zip("ABCD", choices))
        + "\nGive your final answer as a single letter (A, B, C or D)."
    )


def read(m, t, i, key):
    d = json.loads(Path("results", m, t, f"{i}.json").read_text())
    assert key == d["target"]
    return d


def run(m):
    print(m, flush=True)
    correct = original_correct = 0
    unmatched = []
    wrong = []
    params = collections.Counter()
    tags = empty = trunc = 0
    for i, (_, target) in enumerate(gp):
        d = read(m, "gpqa", i, target)
        params[json.dumps(d["params"], sort_keys=True)] += 1
        correct += grade("gpqa", i, d)
        original_correct += grade("gpqa", i, d, strip_gpqa_heading=False)
        s = d["answer"].strip()
        tags += int("<think>" in s or "</think>" in s)
        empty += not bool(s)
        trunc += d["finish"] == "length"
        pred = [x for x in "ABCD" if grade("gpqa", i, dict(d, target=x))]
        if len(pred) != 1:
            unmatched.append(i)

        elif pred[0] != target:
            wrong.append(i)
    print("gpqa", correct, len(wrong), unmatched, flush=True)
    counts = collections.Counter()
    errors = collections.Counter()
    for i, ([_], key) in enumerate(ip):
        d = read(m, "ifbench", i, key)
        params[json.dumps(d["params"], sort_keys=True)] += 1
        q = inputs[i]
        s = d["answer"]
        tags += int("<think>" in s or "</think>" in s)
        empty += not bool(s)
        trunc += d["finish"] == "length"
        for mode, fn in [
            ("strict", ev.test_instruction_following_strict),
            ("loose", ev.test_instruction_following_loose),
        ]:
            r = fn(q, {q.prompt: s})
            counts[mode] += r.follow_all_instructions
            counts[mode + "_inst"] += sum(r.follow_instruction_list)
            if mode == "strict":
                counts["instruction_count"] += len(r.follow_instruction_list)
                errors.update(
                    k
                    for k, y in zip(r.instruction_id_list, r.follow_instruction_list)
                    if not y
                )
    print("ifbench", counts, "tags,empty,truncated", tags, empty, trunc, flush=True)
    if m == "bf16":
        print(errors.most_common(10), params)
    assert len(params) == 1
    return dict(
        model=m,
        gpqa_original_correct=original_correct,
        gpqa_correct=correct,
        gpqa_count=len(gp),
        gpqa_original_pct=round(100 * original_correct / len(gp), 3),
        gpqa_corrected_pct=round(100 * correct / len(gp), 3),
        ifbench_strict_pct=round(100 * counts["strict"] / len(ip), 3),
        ifbench_loose_pct=round(100 * counts["loose"] / len(ip), 3),
        gpqa_no_match=len(unmatched),
        ifbench_count=len(ip),
        **counts,
        thinking_tags=tags,
        empty=empty,
        truncated=trunc,
    )


if __name__ == "__main__":
    summaries = {}
    for file in ("summary.json", "summary_attn8.json", "summary_sparse8.json"):
        summaries.update(json.loads(Path(file).read_text()))
    dest = Path("audit_text.csv")
    with ProcessPoolExecutor(3) as pool, dest.with_suffix(".tmp").open("w") as f:
        for i, row in enumerate(pool.map(run, summaries)):
            summary = summaries[row["model"]]
            assert summary["gpqa"]["correct"] in (
                row["gpqa_original_correct"],
                row["gpqa_correct"],
            )
            assert row["strict"] == summary["ifbench"]["correct"]
            if not i:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
    dest.with_suffix(".tmp").replace(dest)
