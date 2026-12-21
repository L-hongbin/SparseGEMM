import subprocess as sp, time, requests, os, sys
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
url = "http://127.0.0.1:31205"
for kv in sys.argv[1:]:
    with open("/tmp/fa4sg_" + kv + ".log", "w") as log:
        p = sp.Popen(["bash", "start.sh", kv], stdout=log, stderr=log)
        try:
            for _ in range(240):
                if p.poll() != None:
                    print(kv, "exit", p.returncode, flush=True)
                    break
                try:
                    r = requests.get(url + "/server_info", timeout=3)
                except requests.RequestException:
                    time.sleep(1)
                    continue
                if not r.ok:
                    time.sleep(1)
                    continue
                d = r.json()
                print(
                    {
                        k: d.get(k)
                        for k in (
                            "model_path",
                            "attention_backend",
                            "kv_cache_dtype",
                            "page_size",
                            "prefill_attention_backend",
                            "decode_attention_backend",
                        )
                    },
                    flush=True,
                )
                for prompt in [
                    "Count from 1 to 10.",
                    "What is 3+4? Please spell the result in English.",
                ]:
                    r = requests.post(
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
                    print(r.status_code, r.text[:400], flush=True)
                break
        except Exception as e:
            print(str(e)[:210], flush=True)
        finally:
            if p.poll() == None:
                p.terminate()
                p.wait(timeout=60)
            time.sleep(3)
