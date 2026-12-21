"""Small end-to-end E4M3 GQA smoke test with shared context and varied lengths."""

import concurrent.futures, requests, json, time

import os

port = int(os.getenv("Q38_PORT", "31206"))
url = f"http://127.0.0.1:{port}/v1/chat/completions"
context = "\n".join(f"记录{i}的编号是{20001+37*i}。" for i in range(190))


def query(i):
    prompt = context + f"\n记录{i}的编号是多少？只回答编号。"
    t = time.perf_counter()
    r = requests.post(
        url,
        json=dict(
            model="q38",
            messages=[dict(role="user", content=prompt)],
            temperature=0,
            max_tokens=32,
            chat_template_kwargs=dict(enable_thinking=False),
        ),
        timeout=180,
    )
    r.raise_for_status()
    d = r.json()
    a = d["choices"][0]["message"]["content"].strip()
    print(
        json.dumps(
            dict(
                i=i,
                answer=a,
                expected=str(20001 + i * 37),
                correct=a == str(20001 + i * 37),
                usage=d["usage"],
                seconds=round(time.perf_counter() - t, 3),
            ),
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    query(75)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(query, [0, 13, 116, 189]))
