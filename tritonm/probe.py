"""Minimal local request after launching smoke.sh."""

import requests
import json

url = "http://127.0.0.1:31205"
info = requests.get(url + "/server_info", timeout=10).json()
print({k: info[k] for k in ("model_path", "kv_cache_dtype", "attention_backend")})
assert info["kv_cache_dtype"] == "fp8_e4m3" and info["attention_backend"] == "triton"
for prompt in [
    "What is 3+4? Answer with a single number.",
    "What is 3+4? Answer with a single number. Then spell it in English.",
]:
    response = requests.post(
        url + "/v1/chat/completions",
        json=dict(
            model="q38",
            messages=[dict(role="user", content=prompt)],
            temperature=0,
            max_tokens=32,
            chat_template_kwargs=dict(enable_thinking=False),
        ),
        timeout=120,
    )
    response.raise_for_status()
    d = response.json()
    print(
        json.dumps(
            dict(answer=d["choices"][0]["message"]["content"], usage=d["usage"]),
            ensure_ascii=False,
        )
    )
