"""Thin OpenAI-compatible client for the local teacher (llama-server, 4 slots)."""
import json
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:21650/v1"


def chat(messages, max_tokens=1200, temperature=0.3, timeout=600, retries=3, model="teacher", thinking=False):
    last = None
    for attempt in range(retries):
        payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        if not thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(BASE + "/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.loads(r.read().decode("utf-8"))
            msg = d["choices"][0]["message"]
            content = msg.get("content") or ""
            if not content and msg.get("reasoning_content"):
                content = msg.get("reasoning_content") or ""
            return {"ok": True, "content": content, "usage": d.get("usage", {}),
                    "elapsed": time.time() - t0, "finish_reason": d["choices"][0].get("finish_reason")}
        except Exception as e:
            last = repr(e)[:300]
            time.sleep(2 * (attempt + 1))
    return {"ok": False, "content": "", "error": last, "usage": {}, "elapsed": 0.0}