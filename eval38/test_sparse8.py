"""Offline checks. Does not load models or send a request to any real service."""

import contextlib
import io
import json
import os
import runpy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import queue_sparse8 as queue
from sparse8 import BACKENDS, COUNTS, VARIANTS, service
from verify_attn8 import verify


class SparseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)

    def test_gate(self):
        self.assertEqual(len(queue.pending(queue.PRIOR)), 30)
        for file, models in queue.PRIOR.items():
            rows = {
                m: {
                    t: dict(
                        total=n,
                        generated=n,
                        score=0,
                        **({} if t == "omni" else dict(graded=n)),
                    )
                    for t, n in COUNTS.items()
                }
                for m in models
            }
            Path(file).write_text(json.dumps(rows))
        self.assertEqual(queue.pending(queue.PRIOR), [])
        rows["nvfp4_attn8"]["lcb"]["graded"] -= 1
        del rows["fp8_attn8"]["omni"]["score"]
        Path(file).write_text(json.dumps(rows))
        self.assertCountEqual(
            queue.pending(queue.PRIOR), ["nvfp4_attn8/lcb", "fp8_attn8/omni"]
        )
        self.assertEqual(len(queue.pending(queue.SPARSE)), 24)

    def test_request_and_resume(self):
        def local_path(first, *rest):
            if str(first).startswith("/tmp/q38/"):
                first = str(first).split("/tmp/q38/", 1)[1]
            return Path(first, *rest)

        script = str(Path(__file__).resolve().with_name("run.py"))
        Path("inputs").mkdir()
        for task in COUNTS:
            Path("inputs", task + ".json").write_text(
                json.dumps([[["prompt"], "answer"]])
            )
        for gpu, name in enumerate(VARIANTS):
            with patch("requests.get"), patch("requests.post") as post, patch(
                "verify_attn8.verify"
            ) as check, patch(
                "sys.argv", [script, str(gpu), "sparse8"]
            ), contextlib.redirect_stdout(
                io.StringIO()
            ):
                post.return_value.json.return_value = {
                    "choices": [
                        {"message": {"content": "answer"}, "finish_reason": "stop"}
                    ],
                    "usage": {"completion_tokens": 3},
                }
                with patch("pathlib.Path", local_path):
                    runpy.run_path(script)
                    runpy.run_path(script)
                self.assertEqual(check.call_count, 2)
                self.assertEqual(post.call_count, 6)
                for task in COUNTS:
                    row = json.loads(Path("results", name, task, "0.json").read_text())
                    self.assertEqual(row["attention"], name.split("_", 1)[1])
                    self.assertEqual(
                        row["params"]["max_tokens"], 131072 if task == "lcb" else 65536
                    )
                    self.assertEqual(row["params"]["reasoning_effort"], "medium")
                    self.assertEqual(row["kv"], "fp8_e4m3")
                    self.assertEqual(row["sparsity"], "P 2:4")

    def test_probes(self):
        for gpu, name in enumerate(VARIANTS):
            args, env = service(gpu)
            weights, kernel = name.split("_", 1)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], str(gpu))
            self.assertEqual(args[2], kernel + ".launch")
            info = dict(
                model_path="Qwen3.8-27B-" + weights.upper(),
                attention_backend=BACKENDS[kernel],
                page_size=128,
                kv_cache_dtype="fp8_e4m3",
            )
            logfile = Path(name + ".server.log")
            prefix = "fa4_sparse paged" if kernel == "fa4_sparse" else "tritonm sparse"
            logfile.write_text(
                "".join(
                    f"{prefix} {p} torch.Size([64, 24, 256]) torch.float8_e4m3fn\n"
                    for p in ["prefill", "decode"]
                )
            )
            Path(name + ".server.pid").write_text("1")
            with patch("requests.get") as get, patch("requests.post") as post, patch(
                "os.path.samefile", return_value=True
            ), patch(
                "pathlib.Path.read_bytes",
                return_value=b"\0".join(f"{k}={v}".encode() for k, v in env.items()),
            ), contextlib.redirect_stdout(
                io.StringIO()
            ):
                get.return_value.json.return_value = info
                post.return_value.json.return_value = {
                    "choices": [{"message": {"content": "7"}}]
                }
                verify(gpu, sparse=True)
                self.assertEqual(
                    json.loads(Path(name + ".config.json").read_text())["kernel"],
                    kernel,
                )
                logfile.write_text(
                    logfile.read_text().replace(
                        "torch.float8_e4m3fn", "torch.bfloat16", 1
                    )
                )
                with self.assertRaisesRegex(RuntimeError, "prefill FP8"):
                    verify(gpu, sparse=True)
                info["attention_backend"] = "trtllm_mha"
                with self.assertRaisesRegex(RuntimeError, "configuration"):
                    verify(gpu, sparse=True)


if __name__ == "__main__":
    unittest.main()
