import requests, time, json, base64, sys, concurrent.futures as cf
from pathlib import Path

gpu = int(sys.argv[1])
model = ["bf16", "fp8", "nvfp4", "bf16"][gpu]
sparse = "sparse8" in sys.argv
attn8 = "attn8" in sys.argv or sparse
mlp_only = "mlp_only" in sys.argv
high = "xhigh" in sys.argv
weight24 = "weight24" in sys.argv
extra = "mlp_extra" in sys.argv or "attn_extra" in sys.argv
if high:
    from xhigh import BASES, SPARSE, PORT, COUNTS

    base = sys.argv[3]
    assert base in BASES
    model = base + "_xhigh"
    if mlp_only:
        from mlp_xhigh import name as mlp_name

        model = mlp_name(base)
    if "attn_extra" in sys.argv:
        from attn_extra import COUNTS, tag

        assert not mlp_only and "mlp_extra" not in sys.argv
        model = tag(base)
    elif extra:
        from mlp_extra import COUNTS, tag

        model = tag(base, mlp_only)
    if weight24:
        from weight24 import TAG as model, COUNTS, KIND, BASE, GEMM, IMPL

        assert base == BASE and not mlp_only and not extra
    sparse = base in SPARSE
    attn8 = base != "bf16"
elif sparse:
    from sparse8 import VARIANTS, PORT

    model = VARIANTS[gpu]
elif attn8:
    model = "fp8_attn8" if gpu in (0, 1) else "nvfp4_attn8"
url = f"http://127.0.0.1:{(PORT if sparse or high else 31210 if attn8 else 31200)+gpu}"
root = Path("/tmp/q38/inputs")


def call(job):
    if not (attn8 or weight24):
        return request(job)
    # Each auxiliary replica may join after its previous run finishes.
    # Hold a per-item lock for the full generation, including any retries.
    import fcntl

    name, i = job[:2]
    if Path("results", model, name, f"{i}.json").exists():
        return
    with (locks / f"{name}-{i}").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        return request(job)


def request(job):
    name, i, pieces, target = job
    path = Path("results", model, name, f"{i}.json")
    if path.is_file():
        return
    content = []
    for x in pieces:
        if isinstance(x, str):
            content.append(dict(type="text", text=x))
        else:
            raw = Path(x["image"]).read_bytes()
            fmt = "png" if raw.startswith(b"\x89PNG") else "jpeg"
            content.append(
                dict(
                    type="image_url",
                    image_url=dict(
                        url=f"data:image/{fmt};base64," + base64.b64encode(raw).decode()
                    ),
                )
            )
    msgs = [dict(role="user", content=content)]
    if name == "lcb":
        msgs.insert(
            0,
            dict(
                role="system",
                content="You are an expert Python programmer. You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests.",
            ),
        )
    params = dict(
        model="q38",
        messages=msgs,
        max_tokens=131072 if name == "lcb" else 65536,
        reasoning_effort="xhigh" if high else "medium",
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        chat_template_kwargs=dict(enable_thinking=True),
    )
    for attempt in range(4):
        try:
            r = requests.post(url + "/v1/chat/completions", json=params, timeout=14400)
            if not r.ok:
                raise ValueError((r.status_code, r.text[:350]))
            d = r.json()
            c = d["choices"][0]
            s = c["message"]["content"] or ""
            if c["finish_reason"] not in ("stop", "length"):
                raise ValueError(c["finish_reason"])
            answer = (
                s.rsplit("</think>", 1)[-1].strip()
                if "</think>" in s or c["finish_reason"] == "stop"
                else ""
            )
            stored_params = {k: v for k, v in params.items() if k != "messages"}
            path.with_suffix(".tmp").write_text(
                json.dumps(
                    dict(
                        target=target,
                        answer=answer,
                        usage=d["usage"],
                        finish=c["finish_reason"],
                        gpu=gpu,
                        **(
                            {
                                "think_closed": "</think>" in s,
                                "stop_reason": c.get("matched_stop"),
                                "input_id": i,
                            }
                            if high
                            else {}
                        ),
                        **(
                            {
                                "attention": (
                                    (base if high else model).split("_", 1)[1]
                                    if sparse
                                    else "trtllm_mha"
                                ),
                                **({"sparsity": "P 2:4"} if sparse else {}),
                                "kv": "fp8_e4m3",
                                "prefill_qkv": "fp8_e4m3",
                                "decode_qkv": "fp8_e4m3",
                            }
                            if attn8
                            else {}
                        ),
                        **(
                            {
                                "mlp": "sparse",
                                "mlp_dtype": KIND,
                                "mlp_sparse_operand": "weight",
                                "gemm": GEMM,
                                "weight_implementation": IMPL,
                            }
                            if weight24
                            else (
                                {"mlp": "sparse", "mlp_dtype": base.split("_")[0]}
                                if mlp_only
                                else {}
                            )
                        ),
                        params=stored_params,
                    ),
                    ensure_ascii=False,
                )
            )
            path.with_suffix(".tmp").replace(path)
            print(
                time.strftime("%T"),
                name,
                i,
                d["usage"]["completion_tokens"],
                c["finish_reason"],
                flush=True,
            )
            return
        except Exception as e:
            print(name, i, str(e)[:400], flush=True)
            time.sleep(15 * (1 + attempt))


while True:
    try:
        if requests.get(url + "/v1/models", timeout=5).ok:
            break
    except requests.RequestException:
        pass
    time.sleep(5)
if attn8 or high:
    from verify_attn8 import verify

    verify(
        gpu,
        sparse=sparse,
        high_base=base if high else None,
        mlp_only=mlp_only,
        extra=extra,
        weight24=weight24,
    )
    locks = Path("/tmp/q38/locks", model)
    locks.mkdir(exist_ok=True, parents=True)
jobs = []
for name in (
    COUNTS if high else ["ifbench", "gpqa", "realworldqa", "erqa", "lcb", "omni"]
):
    Path("results", model, name).mkdir(exist_ok=True, parents=True)
    for i, (pieces, target) in enumerate(
        json.loads((root / (name + ".json")).read_text())
    ):
        if model != "bf16" or i % 2 == gpu // 3:
            jobs.append((name, i, pieces, target))
if weight24:
    # Spread the long code cases across replicas, and avoid a long tail.
    import random

    random.Random(38).shuffle(jobs)
    pages = [j for j in jobs if j[0] == "omni"]
    rest = [j for j in jobs if j[0] != "omni"]
    jobs = []
    for i in range(max(len(pages), (len(rest) + 1) // 2)):
        jobs.extend(rest[2 * i : 2 * i + 2] + pages[i : i + 1])
elif extra:
    # Interleave code and page requests to spread long generations across the run.
    jobs.sort(key=lambda job: job[1] / COUNTS[job[0]])
elif attn8 and not high:
    # Start the long code generations before the other tasks run out of work.
    # Put some slow cases early without filling the entire KV pool at once.
    code = [j for j in jobs if j[0] == "lcb"]
    rest = [j for j in jobs if j[0] != "lcb"]

    def length(j):
        p = Path("results", model.split("_")[0], "lcb", f"{j[1]}.json")
        return (
            json.loads(p.read_text())["usage"]["completion_tokens"]
            if p.exists()
            else 131072
        )

    ranked = sorted(code, key=length, reverse=True)
    first = ranked[: len(code) // 4]
    others = iter(ranked[len(first) :][::-1])
    mixed = []
    for job in first:
        mixed.extend([job, next(others), next(others), next(others)])
    mixed.extend(others)
    jobs = (
        [j for j in rest if j[0] != "omni"]
        + mixed[:400]
        + [j for j in rest if j[0] == "omni"]
        + mixed[400:]
    )
with cf.ThreadPoolExecutor(64) as pool:
    for _ in range(2):
        list(pool.map(call, jobs))
