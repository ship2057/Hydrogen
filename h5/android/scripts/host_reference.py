#!/usr/bin/env python3
"""Host Linux reference for H5-Chat APK parity (same h2cli runtime source as APK libh2cli.so; same model/index).
Runs every case in h5_cases.json (plus the UI typed/prefill prompts) on the host with the H3 Linux h2cli binary.
The APK uses the identical binary built for Android; greedy decoding is deterministic, so text/tokens/hits must match."""
import argparse, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ANDROID_DIR = os.path.dirname(HERE)
H5_DIR = os.path.dirname(ANDROID_DIR)

def run_case(h2cli, model, index, prompt, max_new, context, out_path, threads=2):
    cmd = [h2cli, "-llm-model", model]
    if context:
        cmd += ["-mem-index", index, "-context-hits", "3", "-context-chars", "600"]
    else:
        cmd += ["-no-mem-context"]
    cmd += ["-prompt", prompt, "-max-new", str(max_new), "-threads", str(threads),
            "-repetition-penalty", "1.000", "-no-repeat-ngram", "0", "-json"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    raw = (p.stdout or "") + (p.stderr or "")
    open(out_path + ".raw", "w", encoding="utf-8").write(raw)
    a, b = raw.find("{"), raw.rfind("}")
    obj = None
    if a >= 0 and b > a:
        try: obj = json.loads(raw[a:b+1])
        except Exception: obj = None
    rec = {"prompt": prompt, "max_new": max_new, "context": context, "exit": p.returncode, "result": obj}
    json.dump(rec, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return rec

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h2cli", default="/home/ship-2057/项目-未知/Hydrogen/h3/infer/bin/h2cli-linux-amd64")
    ap.add_argument("--model", default=os.path.join(H5_DIR, "o", "h5_o.h2m"))
    ap.add_argument("--index", default=os.path.join(ANDROID_DIR, "inputs", "h5m_baseline_h3_rag.h2mi"))
    ap.add_argument("--out", default=os.path.join(ANDROID_DIR, "test_results", "host"))
    ap.add_argument("--cases", default=os.path.join(HERE, "h5_cases.json"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    spec = json.load(open(args.cases, encoding="utf-8"))
    # selfcheck
    sc = subprocess.run([args.h2cli, "-selfcheck", "-llm-model", args.model, "-mem-index", args.index, "-json"], capture_output=True, text=True, timeout=300)
    raw = (sc.stdout or "") + (sc.stderr or "")
    open(os.path.join(args.out, "host_selfcheck.raw"), "w", encoding="utf-8").write(raw)
    a, b = raw.find("{"), raw.rfind("}")
    obj = json.loads(raw[a:b+1]) if a >= 0 and b > a else None
    json.dump({"exit": sc.returncode, "result": obj}, open(os.path.join(args.out, "host_selfcheck.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("host selfcheck ok=%s checks=%s/%s" % (obj.get("ok") if obj else None, obj.get("checks_passed") if obj else None, obj.get("checks_total") if obj else None))
    # UI prompts + cases
    jobs = []
    for k in ("ui_typed", "ui_prefill"):
        c = spec[k]; jobs.append(("host_" + k, c))
    for c in spec["cases"]:
        jobs.append(("host_" + c["tag"], c))
    ok_all = True
    for name, c in jobs:
        rec = run_case(args.h2cli, args.model, args.index, c["prompt"], c.get("max_new", 160), c.get("context", True), os.path.join(args.out, name + ".json"))
        r = rec["result"] or {}
        ok_all = ok_all and bool(r.get("ok"))
        print("%-24s exit=%s ok=%s n_gen=%s text=%r" % (name, rec["exit"], r.get("ok"), r.get("n_generated"), (r.get("text") or "")[:70]))
    print("HOST_ALL_OK=%s" % ok_all)
    sys.exit(0 if ok_all else 1)

if __name__ == "__main__":
    main()
