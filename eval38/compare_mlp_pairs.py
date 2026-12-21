"""Count paired outcomes and length stops on the same benchmark items."""

import csv
import json
from pathlib import Path
from mlp_xhigh import BASES, COUNTS, name
from score_xhigh import grade, ev, inputs


def outcomes(tag, task, count):
    out = []
    for i in range(count):
        row = json.loads(Path("results", tag, task, f"{i}.json").read_text())
        assert row["input_id"] == i
        # IFBench strict normalizes the per-instruction kwargs for loose.
        correct = grade(task, i, row)
        loose = False
        if task == "ifbench":
            ins = inputs[i]
            loose = ev.test_instruction_following_loose(
                ins, {ins.prompt: row["answer"]}
            ).follow_all_instructions
        out.append((correct, loose, row["finish"] == "length", row["target"]))
    return out


def compare():
    dense = json.loads(Path("summary_xhigh.json").read_text())
    sparse = json.loads(Path("summary_mlp.json").read_text())
    with Path("paired_mlp.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            "model,task,metric,n,both_correct,dense_only_correct,sparse_only_correct,both_incorrect,dense_truncated,sparse_truncated,neither_truncated,dense_correct_neither_truncated,sparse_correct_neither_truncated".split(
                ","
            )
        )
        for base in BASES:
            tag = name(base)
            for task, n in COUNTS.items():
                if "score" not in sparse[tag][task]:
                    continue
                a = outcomes(base + "_xhigh", task, n)
                b = outcomes(tag, task, n)
                assert all(x[3] == y[3] for x, y in zip(a, b))
                for j, metric in enumerate(
                    ["strict", "loose"] if task == "ifbench" else ["accuracy"]
                ):
                    col = "loose_correct" if j else "correct"
                    assert (
                        sum(bool(x[j]) for x in a) == dense[base + "_xhigh"][task][col]
                    )
                    assert sum(bool(x[j]) for x in b) == sparse[tag][task][col]
                    outcomes_count = [
                        sum(bool(x[j]) == u and bool(y[j]) == v for x, y in zip(a, b))
                        for u, v in [(1, 1), (1, 0), (0, 1), (0, 0)]
                    ]
                    keep = [(x, y) for x, y in zip(a, b) if not (x[2] or y[2])]
                    w.writerow(
                        [
                            tag,
                            task,
                            metric,
                            n,
                            *outcomes_count,
                            sum(x[2] for x in a),
                            sum(x[2] for x in b),
                            len(keep),
                            sum(bool(x[j]) for x, y in keep),
                            sum(bool(y[j]) for x, y in keep),
                        ]
                    )


if __name__ == "__main__":
    compare()
