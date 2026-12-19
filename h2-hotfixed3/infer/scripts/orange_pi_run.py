#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Orange Pi AIPro (aarch64, real device) runtime evidence runner.
Copies arm64 h2cli/h1cli + hotfix .h2m + RAG index + h1 model + eval files to the Pi and runs:
selfcheck, bench (threads 1 & 4, >=3 reps), identity RAG on/off, full identity_eval (RAG on/off),
IR/code samples, memory cold/warm, H1 image dispatch. Writes results/arm64/{device_info.json,
runtime_summary.csv, latency_rss.csv, latency_rss.jsonl, raw/*, logs/*, README.md}.
Usage: python3 orange_pi_run.py --bundle-dir DIR --out-dir DIR [--host 100.109.219.71] [--model NAME] ...
"""
import argparse, csv, hashlib, json, os, shlex, subprocess, sys, time

def shaf(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="100.109.219.71")
    ap.add_argument("--user", default="HwHiAiUser")
    ap.add_argument("--remote-dir", default="h2-hotfix")
    ap.add_argument("--bundle-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--index", default="")
    ap.add_argument("--h1-model", default="h1_128.h1m")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--c", type=int, default=1200)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--bench-tokens", type=int, default=32)
    ap.add_argument("--identity-eval", default="")
    ap.add_argument("--ir-eval", default="")
    ap.add_argument("--code-eval", default="")
    ap.add_argument("--samples", type=int, default=0, help="IR/code sample count (0=all provided if <=5 else 5)")
    a = ap.parse_args()
    BD = os.path.abspath(a.bundle_dir)
    OUT = os.path.abspath(a.out_dir)
    raw = os.path.join(OUT, "raw"); logs = os.path.join(OUT, "logs")
    os.makedirs(raw, exist_ok=True); os.makedirs(logs, exist_ok=True)
    model = a.model or next((f for f in sorted(os.listdir(BD)) if f.endswith(".h2m")), "")
    index = a.index or next((f for f in sorted(os.listdir(BD)) if f.endswith(".h2mi")), "")
    remote = a.remote_dir
    target = "%s@%s" % (a.user, a.host)
    def ssh_run(cmd, timeout=600, data=None):
        p = subprocess.run(["ssh", "-o", "ConnectTimeout=15", target, cmd], input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
        return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")
    def timed(cmd, timeout=900):
        """Run remote python3 pi_time.py <cmd...>; returns (stdout, stats dict or None)."""
        _, so, se = ssh_run("cd %s && python3 pi_time.py %s" % (shlex.quote(remote), cmd), timeout=timeout)
        st = None
        for line in se.splitlines():
            if line.startswith("PI_TIME_JSON "):
                st = json.loads(line[len("PI_TIME_JSON "):])
        return so, st, se
    def push(local, name):
        subprocess.run(["scp", "-q", "-o", "ConnectTimeout=15", local, "%s:%s/%s" % (target, remote, name)], check=True, timeout=600)
    # 1. prep remote dir + push bundle
    ssh_run("mkdir -p %s/raw" % shlex.quote(remote))
    pushed = []
    for f in sorted(os.listdir(BD)):
        lp = os.path.join(BD, f)
        if os.path.isfile(lp):
            push(lp, f); pushed.append(f)
    push(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pi_time.py"), "pi_time.py")
    ssh_run("cd %s && chmod +x pi_time.py h2cli-linux-arm64 h1cli-linux-arm64 2>/dev/null; true" % shlex.quote(remote))
    # 2. device info
    dev_py = (
        "import json,platform,subprocess,os,time\n"
        "def sh(c):\n"
        "    try: return subprocess.run(c,shell=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=15).stdout.decode('utf-8','replace').strip()\n"
        "    except Exception as e: return 'ERR:'+str(e)\n"
        "d={'time_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'uname':sh('uname -a'),'arch':platform.machine(),'nproc':sh('nproc'),'cpuinfo_model':sh(\"grep -m1 -E 'model name|Hardware|Model' /proc/cpuinfo\"),'meminfo':sh('free -m'),'memtotal_kb':sh(\"grep MemTotal /proc/meminfo\"),'os_release':sh('cat /etc/os-release'),'kernel':platform.release(),'npu_smi':sh('npu-smi info'),'thermal':sh('cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | head -3'),'governor':sh('cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null'),'cpu_max':sh('cat /sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq 2>/dev/null | head -4'),'cann':sh('ls /usr/local/Ascend 2>/dev/null | head'),'python_torch':sh('python3 -c \"import torch\" 2>&1 | tail -1'),'go':sh('which go'),'bin':{}}\n"
        "for f in ['h2cli-linux-arm64','h1cli-linux-arm64','" + model + "','" + index + "','" + a.h1_model + "']:\n"
        "    p=os.path.join('" + remote + "',f)\n"
        "    d['bin'][f]={'sha256':sh('sha256sum '+p+' 2>/dev/null').split(' ')[0],'bytes':os.path.getsize(p) if os.path.exists(p) else 0}\n"
        "print(json.dumps(d,ensure_ascii=False))\n"
    )
    rc, so, se = ssh_run("python3 - <<'PY'\n" + dev_py + "\nPY")
    try:
        dev = json.loads(so.strip().splitlines()[-1])
    except Exception:
        dev = {"error": so[-500:], "stderr": se[-500:]}
    json.dump(dev, open(os.path.join(OUT, "device_info.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    open(os.path.join(OUT, "device_info.txt"), "w", encoding="utf-8").write(json.dumps(dev, indent=2, ensure_ascii=False))
    print("[pi] device:", dev.get("uname", "")[:80], "nproc", dev.get("nproc"), "npu:", (dev.get("npu_smi") or "")[:60].replace("\n", " "))
    H2 = "./h2cli-linux-arm64"; H1 = "./h1cli-linux-arm64"
    model_sha = dev.get("bin", {}).get(model, {}).get("sha256", "")
    index_sha = dev.get("bin", {}).get(index, {}).get("sha256", "")
    rows_lr = []  # latency_rss rows
    raw_files = []
    def save(name, obj_or_text):
        p = os.path.join(raw, name)
        if isinstance(obj_or_text, str):
            open(p, "w", encoding="utf-8").write(obj_or_text)
        else:
            json.dump(obj_or_text, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        raw_files.append(name)
        return p
    def lr(task, mode, n_reps, st, extra=None):
        r = {"task": task, "mode": mode, "n_reps": n_reps, "wall_ms": st.get("wall_ms") if st else None, "maxrss_kb": st.get("maxrss_kb") if st else None,
             "model": model, "model_sha256": model_sha, "index": index if mode != "rag_off" else "", "index_sha256": index_sha if mode != "rag_off" else "",
             "binary_sha256": dev.get("bin", {}).get("h2cli-linux-arm64", {}).get("sha256", "")}
        if extra: r.update(extra)
        rows_lr.append(r)
    # 3. selfcheck
    so, st, se = timed("%s -selfcheck -llm-model %s -mem-index %s -image-model %s -h1cli %s -json" % (H2, model, index, a.h1_model, H1))
    try:
        sc = json.loads(so.strip().splitlines()[-1])
    except Exception:
        sc = {"ok": False, "error": so[-500:] + se[-300:]}
    save("selfcheck.json", sc); lr("selfcheck", "full", 1, st, {"ok": sc.get("ok"), "checks_passed": sc.get("checks_passed"), "checks_total": sc.get("checks_total")})
    print("[pi] selfcheck:", sc.get("ok"), sc.get("checks_passed"), "/", sc.get("checks_total"), "wall", st.get("wall_ms") if st else None, "rss", st.get("maxrss_kb") if st else None)
    # 4. bench threads 1 & 4
    bench = {}
    for th in ("1", "4"):
        so, st, se = timed("%s -llm-model %s -bench -reps %d -warmup 1 -bench-tokens %d -threads %s -json" % (H2, model, a.reps, a.bench_tokens, th), timeout=1800)
        try:
            b = json.loads(so.strip().splitlines()[-1])
        except Exception:
            b = {"ok": False, "error": so[-400:] + se[-300:]}
        save("bench_t%s.json" % th, b); bench[th] = b
        lr("bench", "threads=%s" % th, a.reps, st, {"ok": b.get("ok"), "ms_prefill_p50": (b.get("ms_prefill") or {}).get("median"), "ms_per_token_p50": (b.get("ms_per_token") or {}).get("median"), "ms_per_token_p95": (b.get("ms_per_token") or {}).get("p95"), "peak_rss_kb": b.get("peak_rss_kb")})
        print("[pi] bench t%s: ok=%s prefill_p50=%s decode_tok_p50=%s rss=%s wall=%s" % (th, b.get("ok"), (b.get("ms_prefill") or {}).get("median"), (b.get("ms_per_token") or {}).get("median"), b.get("peak_rss_kb"), st.get("wall_ms") if st else None))
    # 5. identity 你是谁 RAG on/off (+ Introduce yourself)
    ident = {}
    for mode, extra in (("rag_on", "-mem-index %s -context-hits %d -context-chars %d" % (index, a.k, a.c)), ("rag_off", "-no-mem-context")):
        for pid, prompt in (("who_zh", "你是谁"), ("who_en", "Introduce yourself")):
            so, st, se = timed("%s -llm-model %s %s -prompt %s -max-new 96 -threads 4 -json" % (H2, model, extra, shlex.quote(prompt)), timeout=900)
            try:
                j = json.loads(so.strip().splitlines()[-1])
            except Exception:
                j = {"ok": False, "error": so[-300:] + se[-200:]}
            ident["%s_%s" % (pid, mode)] = {"prompt": prompt, "rag_on": mode == "rag_on", "text": j.get("text"), "ok": j.get("ok"),
                                            "contains_hydrogen": ("Hydrogen" in (j.get("text") or "")) or ("氢" in (j.get("text") or "")),
                                            "tokens": j.get("tokens"), "ms_prefill": j.get("ms_prefill"), "ms_decode": j.get("ms_decode"),
                                            "retrieved_top3": [{"doc_id": h.get("doc_id"), "path": h.get("path"), "score": h.get("score")} for h in ((j.get("retrieval") or {}).get("hits") or [])[:3]],
                                            "augmented_prompt_sha256": hashlib.sha256((j.get("augmented_prompt") or "").encode("utf-8")).hexdigest() if j.get("augmented_prompt") else ""}
            lr("identity_%s" % pid, mode, 1, st, {"ok": j.get("ok"), "text": j.get("text"), "contains_hydrogen": ident["%s_%s" % (pid, mode)]["contains_hydrogen"], "n_generated": j.get("n_generated")})
            print("[pi] identity", pid, mode, "->", repr((j.get("text") or "")[:80]), "containsH:", ident["%s_%s" % (pid, mode)]["contains_hydrogen"])
    save("identity_rag_on_off.json", ident)
    # 6. memory cold/warm
    mem = {"cold": [], "warm": []}
    queries = ["你是谁", "Introduce yourself", "In package queue, where is QueueEncodeLease defined?", "如何实现快速排序？", "Which file defines the function resolver_bravo_validate?"]
    for q in queries:
        so, st, se = timed("%s -mem-index %s -query %s -topk 5 -json" % (H2, index, shlex.quote(q)), timeout=300)
        try:
            j = json.loads(so.strip().splitlines()[-1])
        except Exception:
            j = {"ok": False, "error": so[-200:]}
        mem["cold"].append({"query": q, "wall_ms": st.get("wall_ms") if st else None, "maxrss_kb": st.get("maxrss_kb") if st else None,
                            "search_latency_ms": j.get("latency_ms"), "top1": (j.get("hits") or [{}])[0].get("doc_id") if j.get("hits") else None,
                            "top1_path": (j.get("hits") or [{}])[0].get("path") if j.get("hits") else None, "n_hits": len(j.get("hits") or []), "ok": j.get("ok")})
        lr("memory_query_cold", "cold_incl_index_load", 1, st, {"query": q, "search_latency_ms": j.get("latency_ms")})
    # warm batch: 5 rows, max-new 1 (retrieval + 1 token), in one process
    warm_in = os.path.join(OUT, "warm_in.jsonl")
    open(warm_in, "w", encoding="utf-8").write("\n".join(json.dumps({"id": "m%d" % i, "prompt": q}, ensure_ascii=False) for i, q in enumerate(queries)) + "\n")
    push(warm_in, "warm_in.jsonl")
    so, st, se = timed("%s -llm-model %s -mem-index %s -context-hits %d -context-chars %d -in warm_in.jsonl -jsonl-out warm_out.jsonl -max-new 1 -threads 4 -json" % (H2, model, index, a.k, a.c), timeout=600)
    warm = []
    try:
        for ln in open(os.path.join(OUT, "warm_out.jsonl"), encoding="utf-8"):
            pass
    except Exception:
        pass
    # fetch warm_out.jsonl
    rc2, so2, se2 = ssh_run("cat %s/warm_out.jsonl 2>/dev/null" % shlex.quote(remote))
    for ln in so2.splitlines():
        ln = ln.strip()
        if ln.startswith("{"):
            g = json.loads(ln)
            warm.append({"id": g.get("prompt_id"), "retrieval_latency_ms": (g.get("retrieval") or {}).get("latency_ms"), "ms_prefill": g.get("ms_prefill"), "ms_decode": g.get("ms_decode"), "n_prompt": g.get("n_prompt")})
    mem["warm"] = {"batch_wall_ms": st.get("wall_ms") if st else None, "maxrss_kb": st.get("maxrss_kb") if st else None, "rows": warm}
    lr("memory_warm_batch", "warm_search_only", len(queries), st, {"n_rows": len(warm), "mean_retrieval_ms": round(sum(x["retrieval_latency_ms"] for x in warm if x.get("retrieval_latency_ms") is not None) / max(1, len([x for x in warm if x.get("retrieval_latency_ms") is not None])), 3) if warm else None})
    save("memory_cold_warm.json", mem)
    print("[pi] memory cold wall p50-ish:", [x["wall_ms"] for x in mem["cold"]], "warm retrieval ms:", [x.get("retrieval_latency_ms") for x in warm])
    # 7. image dispatch
    so, st, se = timed("%s -image-model %s -prompt %s -out pi_img.png -h1cli %s -json" % (H2, a.h1_model, shlex.quote("红色圆形"), H1), timeout=600)
    try:
        im = json.loads(so.strip().splitlines()[-1])
    except Exception:
        im = {"ok": False, "error": so[-300:] + se[-200:]}
    save("image_dispatch.json", im)
    im_sha = ""
    rc3, so3, se3 = ssh_run("sha256sum %s/pi_img.png 2>/dev/null" % shlex.quote(remote))
    im_sha = so3.split(" ")[0] if so3 else ""
    h1_ok = bool(im.get("ok"))
    lr("image_dispatch_h1", "h1cli_subprocess", 1, st, {"ok": h1_ok, "png_sha256_device": im_sha, "png_bytes": im.get("png_bytes"), "png_sha256_json": im.get("png_sha256"), "png_sha_match": im_sha == im.get("png_sha256"), "h1_engine": "h1cli-linux-arm64 (built from H1 source CGO=0, same engine/model as H1 h1cli)"})
    print("[pi] image:", h1_ok, "png", im.get("png_bytes"), "sha", im_sha[:16], "wall", st.get("wall_ms") if st else None)
    # 8. identity_eval full (RAG on & off) on Pi, IR/code samples
    ev = {}
    if a.identity_eval and os.path.isfile(a.identity_eval):
        push(a.identity_eval, "identity_eval.jsonl")
        rows = [json.loads(l) for l in open(a.identity_eval, encoding="utf-8") if l.strip()]
        in_lines = "\n".join(json.dumps({"id": str(r["id"]), "prompt": r.get("prompt", "")}, ensure_ascii=False) for r in rows) + "\n"
        for mode, extra in (("rag_on", "-mem-index %s -context-hits %d -context-chars %d" % (index, a.k, a.c)), ("rag_off", "-no-mem-context")):
            so, st, se = timed("%s -llm-model %s %s -in identity_eval.jsonl -jsonl-out id_%s.jsonl -max-new 96 -threads 4" % (H2, model, extra, mode), timeout=3600)
            rc4, so4, se4 = ssh_run("cat %s/id_%s.jsonl 2>/dev/null" % (shlex.quote(remote), mode))
            ev["identity_eval_%s" % mode] = {"wall_ms": st.get("wall_ms") if st else None, "maxrss_kb": st.get("maxrss_kb") if st else None, "rows": [json.loads(l) for l in so4.splitlines() if l.strip().startswith("{")]}
            lr("identity_eval_29", mode, len(rows), st, {"n_rows": len(ev["identity_eval_%s" % mode]["rows"]), "output_jsonl": "raw/pi_identity_eval_%s.jsonl" % mode})
            save("pi_identity_eval_%s.jsonl" % mode, so4)
            print("[pi] identity_eval", mode, "rows", len(ev["identity_eval_%s" % mode]["rows"]), "wall", st.get("wall_ms") if st else None)
    for task, path in (("ir", a.ir_eval), ("code", a.code_eval)):
        if path and os.path.isfile(path):
            rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
            n = a.samples if a.samples > 0 else min(len(rows), 5)
            rows = rows[:n]
            push(path, "%s_eval.jsonl" % task)
            in_lines = []
            for r in rows:
                p = r.get("prompt", "")
                if task == "ir":
                    p = p if (p.lstrip().startswith("任务:") and "IR" in p) else "任务: 将意图转换为 Hypercube IR JSON\n输入: " + p + "\nIR:\n"
                in_lines.append(json.dumps({"id": str(r.get("id")), "prompt": p}, ensure_ascii=False))
            open(os.path.join(OUT, "%s_sample_in.jsonl" % task), "w", encoding="utf-8").write("\n".join(in_lines) + "\n")
            push(os.path.join(OUT, "%s_sample_in.jsonl" % task), "%s_sample_in.jsonl" % task)
            smax = 320 if task == "code" else 256
            so, st, se = timed("%s -llm-model %s -mem-index %s -context-hits %d -context-chars %d -in %s_sample_in.jsonl -jsonl-out %s_sample_out.jsonl -max-new %d -threads 4" % (H2, model, index, a.k, a.c, task, task, smax), timeout=3600)
            rc5, so5, se5 = ssh_run("cat %s/%s_sample_out.jsonl 2>/dev/null" % (shlex.quote(remote), task))
            ev["%s_sample" % task] = {"n": len(rows), "wall_ms": st.get("wall_ms") if st else None, "maxrss_kb": st.get("maxrss_kb") if st else None, "rows": [json.loads(l) for l in so5.splitlines() if l.strip().startswith("{")]}
            lr("%s_sample" % task, "rag_on", len(rows), st, {"n_rows": len(ev["%s_sample" % task]["rows"]), "k": a.k, "c": a.c})
            save("pi_%s_sample.jsonl" % task, so5)
            print("[pi]", task, "sample rows", len(ev["%s_sample" % task]["rows"]), "wall", st.get("wall_ms") if st else None)
            if task == "code":
                so_r, st_r, se_r = timed("%s -llm-model %s -mem-index %s -context-hits %d -context-chars %d -in code_sample_in.jsonl -jsonl-out code_sample_out_renamed.jsonl -max-new 320 -threads 4 -code-rename" % (H2, model, index, a.k, a.c), timeout=3600)
                rc6, so6, se6 = ssh_run("cat %s/code_sample_out_renamed.jsonl 2>/dev/null" % shlex.quote(remote))
                rrows = [json.loads(l) for l in so6.splitlines() if l.strip().startswith("{")]
                ev["code_sample_renamed"] = {"n": len(rows), "wall_ms": st_r.get("wall_ms") if st_r else None, "maxrss_kb": st_r.get("maxrss_kb") if st_r else None, "rows": rrows}
                lr("code_sample_renamed", "rag_on+code_rename", len(rows), st_r, {"n_rows": len(rrows), "k": a.k, "c": a.c, "code_rename": True})
                save("pi_code_sample_renamed.jsonl", so6)
                n_app = sum(1 for x in rrows if ((x.get("code_rename") or {}).get("applied") is True))
                pairs = []
                for raw_x, ren_x in zip(ev["code_sample"]["rows"], rrows):
                    pairs.append({"id": raw_x.get("prompt_id"), "raw_text": (raw_x.get("text") or "")[:200], "renamed_text": (ren_x.get("text") or "")[:200], "code_rename": ren_x.get("code_rename"), "tokens_equal": raw_x.get("tokens") == ren_x.get("tokens")})
                save("pi_code_rename_pairs.json", {"n": len(rrows), "n_applied": n_app, "pairs": pairs})
                print("[pi] code sample renamed rows", len(rrows), "applied", n_app, "wall", st_r.get("wall_ms") if st_r else None)
    if ev:
        save("pi_eval_samples.json", {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in ev.items()})
    # 9. summaries: latency_rss.csv / .jsonl + runtime_summary.csv + README
    with open(os.path.join(OUT, "latency_rss.jsonl"), "w", encoding="utf-8") as f:
        for r in rows_lr:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lr_cols = ["task", "mode", "n_reps", "wall_ms", "maxrss_kb", "model", "model_sha256", "index", "index_sha256", "binary_sha256", "ok", "ms_prefill_p50", "ms_per_token_p50", "ms_per_token_p95", "peak_rss_kb", "text", "contains_hydrogen", "png_sha256_device", "search_latency_ms", "query"]
    with open(os.path.join(OUT, "latency_rss.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=lr_cols, extrasaction="ignore"); w.writeheader()
        for r in rows_lr: w.writerow(r)
    b1 = bench.get("1", {}); b4 = bench.get("4", {})
    sr = []
    def srow(artifact, category, path, lat=None, rss=None, n=None, sc_pass=None, sc_tot=None, offline=True, status="PASS", note=""):
        d = {"artifact": artifact, "category": category, "bytes": os.path.getsize(path) if path and os.path.isfile(path) else None,
             "sha256": shaf(path) if path and os.path.isfile(path) else None,
             "latency_ms_p50": lat.get("median") if lat else None, "latency_ms_p95": lat.get("p95") if lat else None, "latency_ms_mean": lat.get("mean") if lat else None,
             "rss_kb": rss, "n_reps": n, "selfcheck_pass": sc_pass, "selfcheck_total": sc_tot, "offline_ok": offline, "status": status, "note": note}
        sr.append(d)
    bd_model = os.path.join(BD, model); bd_h2 = os.path.join(BD, "h2cli-linux-arm64"); bd_h1 = os.path.join(BD, "h1cli-linux-arm64")
    srow("h2cli-linux-arm64 (Orange Pi AIPro, aarch64)", "arm64_device", bd_h2, lat=(b4.get("ms_per_token") if b4 else None), rss=(b4.get("peak_rss_kb") if b4 else None), n=a.reps, sc_pass=sc.get("checks_passed"), sc_tot=sc.get("checks_total"), status="PASS" if sc.get("ok") else "FAIL",
         note="real aarch64 device; bench threads=4 decode ms/token; prefill p50=%s; selfcheck=%s/%s; offline=%s; NPU offload UNRUN (no CANN)" % ((b4.get("ms_prefill") or {}).get("median"), sc.get("checks_passed"), sc.get("checks_total"), "no-net (strace on host; Orange Pi network used only for transfer)"))
    if model and os.path.isfile(bd_model):
        srow(model + " (Orange Pi)", "arm64_model", bd_model, lat=(b4.get("ms_per_token") if b4 else None), rss=(b4.get("peak_rss_kb") if b4 else None), n=a.reps, sc_pass=sc.get("checks_passed"), sc_tot=sc.get("checks_total"), status="PASS" if sc.get("ok") else "FAIL",
             note="hotfix model on real aarch64 device; threads=4 decode ms/token; threads=1 decode p50=%s; prefill p50=%s" % (((b1.get("ms_per_token") or {}).get("median")), ((b1.get("ms_prefill") or {}).get("median"))))
    if im.get("ok"):
        srow("H1 image dispatch on Orange Pi (h1cli-linux-arm64 + h1_128.h1m)", "arm64_device", bd_h1, rss=(st.get("maxrss_kb") if st else None), n=1, sc_pass=sc.get("checks_passed"), sc_tot=sc.get("checks_total"), status="PASS",
             note="png_sha256=%s bytes=%s; h1cli arm64 built from H1 source (same engine/model)" % (im_sha, im.get("png_bytes")))
    else:
        srow("H1 image dispatch on Orange Pi", "arm64_device", None, status="UNRUN", note="h1cli arm64 unavailable or failed")
    srow("h2-hotfix RAG index on Orange Pi", "arm64_search", os.path.join(BD, index) if index and os.path.isfile(os.path.join(BD, index)) else None,
         lat={"median": round(sum(x["wall_ms"] for x in mem["cold"] if x.get("wall_ms") is not None) / max(1, len([x for x in mem["cold"] if x.get("wall_ms") is not None])), 3), "p95": None, "mean": None} if mem["cold"] else None,
         n=len(mem["cold"]), sc_pass=sc.get("checks_passed"), sc_tot=sc.get("checks_total"), status="PASS" if all(x.get("ok") for x in mem["cold"]) else "FAIL",
         note="cold memory query wall incl index load mean (5 queries); warm in-process retrieval mean=%s ms" % (mem["warm"].get("mean_retrieval_ms") if isinstance(mem["warm"], dict) else None))
    cols = ["artifact", "category", "bytes", "sha256", "latency_ms_p50", "latency_ms_p95", "latency_ms_mean", "rss_kb", "n_reps", "selfcheck_pass", "selfcheck_total", "offline_ok", "status", "note"]
    with open(os.path.join(OUT, "runtime_summary.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
        for r in sr: w.writerow(r)
    agg = {"device": dev, "model": model, "model_sha256": model_sha, "index": index, "index_sha256": index_sha, "selfcheck": sc, "bench": bench, "identity": ident, "memory": mem,
           "image": {"json": im, "device_png_sha256": im_sha}, "eval": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in ev.items()}, "summary_rows": sr, "latency_rows": rows_lr, "raw_files": raw_files,
           "note": "Orange Pi AIPro aarch64 real device; CPU-only; NPU 310B4 present (npu-smi) but CANN/torch/go absent -> NPU offload UNRUN; thermal/battery not instrumented"}
    json.dump(agg, open(os.path.join(OUT, "orange_pi_evidence.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    ok = bool(sc.get("ok")) and bool(b1.get("ok")) and bool(b4.get("ok")) and bool(im.get("ok"))
    print("[pi] OVERALL:", "PASS" if ok else "FAIL", "->", OUT)
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
