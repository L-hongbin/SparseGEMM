"""Compare reported prompt lengths with the exact checkpoint chat template on CPU."""

from pathlib import Path
import json, collections
from tokenizers import Tokenizer
from transformers.utils.chat_template_utils import _compile_jinja_template

model = Path("../../model/Qwen3.8-27B")
tok = Tokenizer.from_file(str(model / "tokenizer.json"))
template = _compile_jinja_template((model / "chat_template.jinja").read_text())
for task in ("gpqa", "ifbench"):
    items = json.loads(Path("/tmp/q38/inputs", task + ".json").read_text())
    lengths = collections.Counter()
    leak = []
    for i, ([p], key) in enumerate(items):
        d = json.loads(Path("results/bf16", task, f"{i}.json").read_text())

        def render(e):
            return template.render(
                messages=[{"role": "user", "content": [{"type": "text", "text": p}]}],
                add_generation_prompt=True,
                enable_thinking=True,
                reasoning_effort=e,
            )

        def count(x):
            return len(tok.encode(x, add_special_tokens=False).ids)

        n = d["usage"]["prompt_tokens"]
        lengths[(n - count(render("medium")), n - count(render("xhigh")))] += 1
        s = d["answer"]
        remain = d["usage"]["completion_tokens"] - count(s)
        if remain < 8:
            leak.append((i, remain, len(s)))
    print(
        task,
        "prompt length differences (medium,xhigh)",
        lengths,
        "little or no reasoning removed",
        leak[:30],
    )
