"""Exercise the 8-request decode graph and multiple KV pages."""

import concurrent.futures
import json
import threading
import requests

barrier = threading.Barrier(8)


def check(i):
    message = (
        "This is a test. " * (40 + i * 3)
    ) + f"\nRepeat this digit exactly 48 times without spaces or explanation: {i+1}"
    barrier.wait()
    r = requests.post(
        "http://127.0.0.1:31206/v1/chat/completions",
        json=dict(
            model="q38",
            messages=[dict(role="user", content=message)],
            temperature=0,
            max_tokens=64,
            chat_template_kwargs=dict(enable_thinking=False),
        ),
        timeout=180,
    )
    r.raise_for_status()
    d = r.json()
    text = d["choices"][0]["message"]["content"]
    return dict(
        digit=i + 1,
        answer=text,
        tokens=d["usage"]["completion_tokens"],
        prefix_ok=text.strip().startswith(str(i + 1) * 6),
    )


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for data in pool.map(check, range(8)):
            print(json.dumps(data))
