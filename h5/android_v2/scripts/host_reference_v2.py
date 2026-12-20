#!/usr/bin/env python3
"""Host reference for H5-Chat narrow-preview: runs the same pure-Java H5-R/H5-S classes + host Linux h2cli (H5-O).
H5-O is invoked ONLY when the host pipeline produced a [STATE] prompt (accepted count_char/register/arith).
Gate rejects / out-of-domain: state=abstain, no H5-S, no H5-O, local safe text."""
import argparse, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ANDROID_DIR = os.path.dirname(HERE)
WORK = os.path.join(ANDROID_DIR, "work")

def run_json(cmd, timeout=300):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    s = p.stdout
    a = s.find("{"); b = s.rfind("}")
    if a < 0 or b <= a:
        raise RuntimeError("no json in output: %r / %r" % (s[-500:], p.stderr[-500:]))
    return json.loads(s[a:b + 1])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s-bin", required=True); ap.add_argument("--r-bin", required=True); ap.add_argument("--itos", required=True)
    ap.add_argument("--h2cli", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--cases", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--classes", default=os.path.join(WORK, "java", "classes"))
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--java", default="/home/ship-2057/android-toolchain/jdk17/bin/java")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    spec = json.load(open(a.cases, encoding="utf-8"))
    ui_keys = [k for k in spec.keys() if k.startswith("ui_")]
    items = list(spec["cases"])
    for k in ui_keys:
        c = dict(spec[k]); c.setdefault("tag", k); c.setdefault("ablation", "none"); items.append(c)
    seen = set(); results = {}
    for c in items:
        tag = c.get("tag", c.get("mode", "case"))
        if tag in seen: continue
        seen.add(tag)
        prompt = c.get("prompt", ""); abl = c.get("ablation", "none")
        if c.get("mode") == "selfcheck":
            sc = run_json([a.h2cli, "-selfcheck", "-llm-model", a.model, "-json"])
            results[tag] = {"mode": "selfcheck", "h2cli_selfcheck": sc}
            print("HOST selfcheck ok=%s %s/%s" % (sc.get("ok"), sc.get("checks_passed"), sc.get("checks_total")))
            continue
        pipe = run_json([a.java, "-cp", a.classes, "HostPipeline", a.s_bin, a.r_bin, a.itos, prompt, abl])
        h5o = None
        if pipe.get("h5o_prompt"):
            h5o = run_json([a.h2cli, "-llm-model", a.model, "-no-mem-context", "-prompt", pipe["h5o_prompt"], "-max-new", str(a.max_new), "-threads", "2", "-json"])
            pipe["final_text"] = h5o.get("text") or ""
        results[tag] = {"mode": c.get("mode", "pipeline"), "prompt": prompt, "ablation": abl, "pipeline": pipe, "h5o": h5o}
        out = pipe.get("final_text") or ""
        print("HOST %-22s state=%-10s h5s=%-5s h5o=%-5s route=%s | out=%r" % (tag, pipe.get("state_task"), pipe.get("h5s_ran"), pipe.get("h5o_called"), pipe.get("route"), out[:60]))
    json.dump(results, open(os.path.join(a.out, "host_reference.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
