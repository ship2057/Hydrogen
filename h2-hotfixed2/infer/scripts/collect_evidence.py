#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Collect H2 Go runtime evidence into results/runtime/ (real runs; no fabricated numbers)."""
import argparse, csv, hashlib, json, os, subprocess, sys, time

def shaf(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def run(cmd, cwd=None, timeout=3600, env=None):
    t0 = time.time()
    e = dict(os.environ)
    if env:
        e.update(env)
    p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, env=e)
    return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace"), time.time() - t0

def stats(vals):
    if not vals:
        return {"n": 0, "median": None, "p95": None, "mean": None, "min": None, "max": None}
    s = sorted(vals)
    def pct(p):
        i = max(0, min(len(s) - 1, int((p / 100.0) * len(s) + 0.999999) - 1))
        return s[i]
    return {"n": len(s), "median": round(pct(50), 3), "p95": round(pct(95), 3), "mean": round(sum(s) / len(s), 3), "min": round(s[0], 3), "max": round(s[-1], 3)}

PROMPTS = [
    ("p1_hello_zh", "你好"),
    ("p2_who", "你是谁？"),
    ("p3_add", "把 12 和 30 相加，只输出结果。"),
    ("p4_fib", "计算第 10 个斐波那契数。"),
    ("p5_symbol", "Which file defines the function resolver_bravo_validate?"),
    ("p6_img_zh", "红色圆形在蓝色背景上"),
    ("p7_img_en", "Could you draw a red circle on a blue background?"),
    ("p8_code", "def add(a, b):\n    return a + b\n解释这段代码。"),
    ("p9_ir", "补全函数。IR: {\"ir\":\"h2.ir.v0\",\"intent\":\"code\",\"steps\":[{\"op\":\"code.generate\",\"args\":{\"task\":\"implement\",\"target\":\"add\"}}],\"output\":{\"type\":\"str\",\"desc\":\"Python 函数代码\"}}"),
    ("p10_internet", "Can you access the internet?"),
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="..")
    ap.add_argument("--out", default="")
    ap.add_argument("--h2cli", default="bin/h2cli-linux-amd64")
    ap.add_argument("--models", default="")
    ap.add_argument("--mem-index", default="")
    ap.add_argument("--h1-model", default="")
    ap.add_argument("--h1-scenes", default="")
    ap.add_argument("--queries", default="")
    ap.add_argument("--data-index", default="")
    ap.add_argument("--data-queries", default="")
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--bench-reps", type=int, default=5)
    ap.add_argument("--bench-warmup", type=int, default=1)
    ap.add_argument("--bench-tokens", type=int, default=32)
    ap.add_argument("--search-limit", type=int, default=80)
    ap.add_argument("--image-limit", type=int, default=150)
    ap.add_argument("--python", default="", help="python with torch for parity reference (default: auto-detect)")
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--skip-image-batch", action="store_true")
    a = ap.parse_args()
    RT = os.path.abspath(a.root)
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    OUT = os.path.abspath(a.out) if a.out else os.path.join(RT, "results", "runtime")
    os.makedirs(OUT, exist_ok=True)
    h2cli = a.h2cli if os.path.isabs(a.h2cli) else os.path.join(here, a.h2cli)
    if not os.path.isfile(h2cli):
        h2cli = os.path.join(RT, "runtime", a.h2cli)
    mem_index = a.mem_index or os.path.join(RT, "memory", "index", "h2_index_raw.h2mi")
    h1_model = a.h1_model or os.path.join(RT, "h1_ref", "h1_128.h1m")
    h1_scenes = a.h1_scenes or os.path.join(RT, "h1_ref", "data", "scenes_test.jsonl")
    queries_path = a.queries or os.path.join(RT, "memory", "corpus", "eval_queries.jsonl")
    if not os.path.isfile(queries_path):
        queries_path = a.queries or os.path.join(RT, "data", "corpus_1m", "queries_base.jsonl")
    data_index = a.data_index or os.path.join(RT, "memory", "index", "h2_data_raw.h2mi")
    data_queries = a.data_queries or os.path.join(RT, "data", "corpus_1m", "queries_base.jsonl")
    if a.models:
        models = [os.path.abspath(m) for m in a.models.split(",") if m.strip()]
    else:
        models = [os.path.join(RT, "models", n) for n in ("tinyllm_base.h2m", "tinyllm_hc.h2m", "tinyllm_hc_rand.h2m")]
        models = [m for m in models if os.path.isfile(m)]
    print("[collect] runtime root:", RT, "out:", OUT)
    print("[collect] h2cli:", h2cli, "models:", [os.path.basename(m) for m in models])
    notes = []
    summary_rows = []

    # 1. selfcheck
    rc, out, err, _ = run([h2cli, "-selfcheck", "-json"])
    open(os.path.join(OUT, "selfcheck_standalone.json"), "w").write(out)
    sc_standalone = json.loads(out) if out.strip().startswith("{") else {"ok": False, "error": err}
    sc_args = [h2cli, "-selfcheck", "-json"]
    if models:
        sc_args += ["-llm-model", models[0]]
    if os.path.isfile(mem_index):
        sc_args += ["-mem-index", mem_index]
    if os.path.isfile(h1_model):
        sc_args += ["-image-model", h1_model]
    rc, out, err, _ = run(sc_args)
    open(os.path.join(OUT, "selfcheck_linux.json"), "w").write(out)
    sc_full = json.loads(out) if out.strip().startswith("{") else {"ok": False, "error": err}
    print("[collect] selfcheck standalone ok=%s; full ok=%s (%s/%s)" % (sc_standalone.get("ok"), sc_full.get("ok"), sc_full.get("checks_passed"), sc_full.get("checks_total")))

    # 2. LLM bench + generation samples
    llm_bench = {}
    gen_summaries = {}
    if models:
        for mp in models:
            tag = os.path.splitext(os.path.basename(mp))[0]
            for label, threads in (("t1", "1"), ("auto", "0")):
                cmd = [h2cli, "-llm-model", mp, "-bench", "-reps", str(a.bench_reps), "-warmup", str(a.bench_warmup),
                       "-bench-tokens", str(a.bench_tokens), "-threads", threads, "-json"]
                rc, out, err, _ = run(cmd, timeout=1800)
                open(os.path.join(OUT, "bench_%s_%s.json" % (tag, label)), "w").write(out)
                try:
                    j = json.loads(out)
                except Exception:
                    j = {"ok": False, "error": err[:300]}
                llm_bench["%s_%s" % (tag, label)] = j
                print("[collect] bench %s %s: ok=%s prefill_p50=%s decode_tok_p50=%s rss=%s" % (tag, label, j.get("ok"),
                      (j.get("ms_prefill") or {}).get("median"), (j.get("ms_per_token") or {}).get("median"), j.get("peak_rss_kb") or (j.get("bench") or {}).get("peak_rss_kb")))
            inp = os.path.join(OUT, "prompts_fixed.jsonl")
            if not os.path.isfile(inp):
                with open(inp, "w", encoding="utf-8") as f:
                    for pid, p in PROMPTS:
                        f.write(json.dumps({"id": pid, "prompt": p}, ensure_ascii=False) + "\n")
            outp = os.path.join(OUT, "generate_samples_%s.jsonl" % tag)
            bsum = os.path.join(OUT, "generate_samples_%s_summary.json" % tag)
            cmd = [h2cli, "-llm-model", mp, "-in", inp, "-jsonl-out", outp, "-max-new", str(a.max_new),
                   "-threads", "1", "-batch-summary", bsum]
            rc, out, err, _ = run(cmd, timeout=3600)
            try:
                gen_summaries[tag] = json.load(open(bsum))
            except Exception:
                gen_summaries[tag] = {"ok": False, "error": err[:300]}
            print("[collect] generate samples %s: rows_ok=%s/%s" % (tag, gen_summaries[tag].get("rows_ok"), gen_summaries[tag].get("rows")))
    else:
        notes.append("LLM models not found at collection time -> LLM bench/generate/parity UNRUN")

    # parity
    parity_ok = None
    parity_summary = None
    parity_py = a.python
    if not parity_py:
        cands = [os.environ.get("H2_PY", ""), sys.executable, "/ship-ai/rongqing/shared/pyenv-vllm/bin/python"]
        for c in cands:
            if not c or not os.path.isfile(c):
                continue
            try:
                rr = subprocess.run([c, "-c", "import torch"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
                if rr.returncode == 0:
                    parity_py = c
                    break
            except Exception:
                pass
    print("[collect] parity python:", parity_py or "(none with torch)")
    if models and not a.skip_parity and parity_py:
        ref_dir = os.path.join(RT, "llm_from_scratch")
        cmd = [parity_py, os.path.join(here, "scripts", "parity.py"), "--h2cli", h2cli,
               "--models", ",".join(models), "--ref-dir", ref_dir, "--out-dir", OUT,
               "--max-new", "32", "--tolerance", "1e-2"]
        rc, out, err, dt = run(cmd, timeout=3600)
        open(os.path.join(OUT, "parity_run.log"), "w").write(out + "\n--- stderr ---\n" + err)
        try:
            parity_summary = json.load(open(os.path.join(OUT, "parity_summary.json")))
            parity_ok = parity_summary.get("overall") == "PASS"
        except Exception:
            parity_ok = False
        print("[collect] parity rc=%s overall=%s" % (rc, parity_ok))
    else:
        notes.append("parity UNRUN (no models or --skip-parity)")

    if models and os.path.isfile(mem_index):
        mp = models[0]
        q = "Which file defines the function resolver_bravo_validate?"
        cmd = [h2cli, "-llm-model", mp, "-mem-index", mem_index, "-prompt", q, "-max-new", "96", "-threads", "1", "-json"]
        rc, out, err, _ = run(cmd, timeout=1800)
        open(os.path.join(OUT, "generate_mem_aug.json"), "w").write(out)
        print("[collect] mem-augmented generation rc=%s" % rc)
    if models and os.path.isfile(h1_model):
        mp = models[0]
        out_png = os.path.join(OUT, "sample_llm_plus_image.png")
        cmd = [h2cli, "-llm-model", mp, "-image-model", h1_model, "-prompt", "请画一个红色圆形在蓝色背景上", "-out", out_png,
               "-max-new", "32", "-threads", "1", "-json"]
        rc, out, err, _ = run(cmd, timeout=1800)
        open(os.path.join(OUT, "generate_llm_plus_image.json"), "w").write(out)
        print("[collect] llm+image dispatch rc=%s" % rc)

    # 3. memory search latency + hit@k
    search_summary = None
    if os.path.isfile(mem_index) and os.path.isfile(queries_path):
        qs = []
        for ln in open(queries_path, encoding="utf-8"):
            ln = ln.strip()
            if ln:
                qs.append(json.loads(ln))
        qs = qs[: a.search_limit]
        rows = []
        for q in qs:
            query = q.get("query", "")
            cmd = [h2cli, "-mem-index", mem_index, "-query", query, "-topk", "5", "-json"]
            rc, out, err, wall = run(cmd, timeout=120)
            try:
                j = json.loads(out)
            except Exception:
                j = {"ok": False, "error": err[:200], "hits": []}
            hits = j.get("hits") or []
            got = [h.get("doc_id") for h in hits]
            gold = q.get("gold_doc_ids") or []
            h1 = 1.0 if (gold and got and got[0] in gold) else 0.0
            h3 = 1.0 if (gold and any(g in gold for g in got[:3])) else 0.0
            mrr = 0.0
            for i, g in enumerate(got):
                if g in gold:
                    mrr = 1.0 / (i + 1)
                    break
            rows.append({"qid": q.get("qid"), "query_type": q.get("query_type"), "query": query,
                         "mode": j.get("mode"), "routing_mode": ((j.get("routing") or {}).get("mode")),
                         "routing_signals": ";".join((j.get("routing") or {}).get("signals") or []),
                         "n_hits": len(hits), "n_symbols": len(j.get("symbols") or []),
                         "top1_doc": got[0] if got else "", "top1_score": hits[0].get("score") if hits else None,
                         "gold_doc": ";".join(gold), "hit1": h1, "hit3": h3, "mrr": mrr,
                         "latency_ms": j.get("latency_ms"), "ms_total_wall": round(wall * 1000.0, 3),
                         "ok": bool(j.get("ok"))})
        cols = ["qid", "query_type", "query", "mode", "routing_mode", "routing_signals", "n_hits", "n_symbols", "top1_doc", "top1_score",
                "gold_doc", "hit1", "hit3", "mrr", "latency_ms", "ms_total_wall", "ok"]
        with open(os.path.join(OUT, "search_queries.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)
        lat = [r["latency_ms"] for r in rows if isinstance(r.get("latency_ms"), (int, float))]
        wallv = [r["ms_total_wall"] for r in rows if isinstance(r.get("ms_total_wall"), (int, float))]
        search_summary = {
            "ok": True, "engine": "h2mem_inprocess", "index": mem_index, "index_bytes": os.path.getsize(mem_index),
            "index_sha256": shaf(mem_index), "n_queries": len(rows),
            "hit1": round(sum(r["hit1"] for r in rows) / max(1, len(rows)), 4),
            "hit3": round(sum(r["hit3"] for r in rows) / max(1, len(rows)), 4),
            "mrr": round(sum(r["mrr"] for r in rows) / max(1, len(rows)), 4),
            "latency_ms_search_only": stats(lat), "ms_total_cli_wall": stats(wallv),
        }
        with open(os.path.join(OUT, "search_summary.json"), "w", encoding="utf-8") as f:
            json.dump(search_summary, f, indent=2, ensure_ascii=False)
        print("[collect] search: n=%d hit1=%.3f hit3=%.3f mrr=%.3f search_p50=%s ms wall_p50=%s" % (
            len(rows), search_summary["hit1"], search_summary["hit3"], search_summary["mrr"],
            stats(lat)["median"], stats(wallv)["median"]))
    else:
        notes.append("memory search UNRUN (index or queries missing)")

    # 3b. data-agent corpus index search (h2_data_raw.h2mi vs data/corpus_1m/queries_base.jsonl)
    data_search = None
    if os.path.isfile(data_index) and os.path.isfile(data_queries):
        dqs = [json.loads(l) for l in open(data_queries, encoding="utf-8") if l.strip()][: a.search_limit]
        drows = []
        for q in dqs:
            query = q.get("query", "")
            cmd = [h2cli, "-mem-index", data_index, "-query", query, "-topk", "5", "-json"]
            rc, out, err, wall = run(cmd, timeout=120)
            try:
                j = json.loads(out)
            except Exception:
                j = {"ok": False, "error": err[:200], "hits": []}
            hits = j.get("hits") or []
            got = [h.get("doc_id") for h in hits]
            gold = q.get("gold_doc_ids") or []
            h1 = 1.0 if (gold and got and got[0] in gold) else 0.0
            h3 = 1.0 if (gold and any(g in gold for g in got[:3])) else 0.0
            mrr = 0.0
            for i, g in enumerate(got):
                if g in gold:
                    mrr = 1.0 / (i + 1)
                    break
            drows.append({"qid": q.get("qid"), "query_type": q.get("query_type"), "query": query,
                          "mode": j.get("mode"), "n_hits": len(hits), "top1_doc": got[0] if got else "",
                          "gold_doc": ";".join(gold), "hit1": h1, "hit3": h3, "mrr": mrr,
                          "latency_ms": j.get("latency_ms"), "ms_total_wall": round(wall * 1000.0, 3), "ok": bool(j.get("ok"))})
        cols = ["qid", "query_type", "query", "mode", "n_hits", "top1_doc", "gold_doc", "hit1", "hit3", "mrr", "latency_ms", "ms_total_wall", "ok"]
        with open(os.path.join(OUT, "search_data_queries.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in drows:
                w.writerow(r)
        dlat = [r["latency_ms"] for r in drows if isinstance(r.get("latency_ms"), (int, float))]
        dwall = [r["ms_total_wall"] for r in drows if isinstance(r.get("ms_total_wall"), (int, float))]
        data_search = {"ok": True, "engine": "h2mem_inprocess", "index": data_index, "index_bytes": os.path.getsize(data_index),
                       "index_sha256": shaf(data_index), "queries": data_queries, "n_queries": len(drows),
                       "hit1": round(sum(r["hit1"] for r in drows) / max(1, len(drows)), 4),
                       "hit3": round(sum(r["hit3"] for r in drows) / max(1, len(drows)), 4),
                       "mrr": round(sum(r["mrr"] for r in drows) / max(1, len(drows)), 4),
                       "latency_ms_search_only": stats(dlat), "ms_total_cli_wall": stats(dwall),
                       "note": "data-agent corpus index (data/corpus_1m docs, ids dNNNN); queries data/corpus_1m/queries_base.jsonl"}
        with open(os.path.join(OUT, "search_data_summary.json"), "w", encoding="utf-8") as f:
            json.dump(data_search, f, indent=2, ensure_ascii=False)
        print("[collect] data search: n=%d hit1=%.3f hit3=%.3f mrr=%.3f p50=%s ms wall_p50=%s" % (
            len(drows), data_search["hit1"], data_search["hit3"], data_search["mrr"], stats(dlat)["median"], stats(dwall)["median"]))
    else:
        notes.append("data-corpus search UNRUN (h2_data_raw.h2mi or queries_base missing)")

    # 4. H1 image dispatch batch
    img_summary = None
    if os.path.isfile(h1_model) and os.path.isfile(h1_scenes) and not a.skip_image_batch:
        scenes = [json.loads(l) for l in open(h1_scenes, encoding="utf-8") if l.strip()]
        rows_in = []
        for i, s in enumerate(scenes):
            if i % 2 != 0:
                continue
            zh = None
            for pr in s.get("prompts", []):
                if pr.get("lang") == "zh":
                    zh = pr.get("text")
                    break
            if not zh:
                continue
            sid = s.get("id", "s%03d" % i)
            rows_in.append({"id": sid + "_zh", "prompt": zh, "out": sid + "_zh.png"})
            if len(rows_in) >= a.image_limit:
                break
        img_prompts = os.path.join(OUT, "h2_image_prompts.jsonl")
        with open(img_prompts, "w", encoding="utf-8") as f:
            for r in rows_in:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        pred_dir = os.path.join(OUT, "h2_image_preds")
        os.makedirs(pred_dir, exist_ok=True)
        batch_jsonl = os.path.join(OUT, "h2_image_batch.jsonl")
        batch_sum = os.path.join(OUT, "h2_image_batch_summary.json")
        cmd = [h2cli, "-in", img_prompts, "-image-model", h1_model, "-image-out-dir", pred_dir,
               "-jsonl-out", batch_jsonl, "-batch-summary", batch_sum]
        rc, out, err, dt = run(cmd, timeout=1800)
        try:
            bsum = json.load(open(batch_sum))
        except Exception:
            bsum = {"ok": False, "error": err[:300]}
        recs = [json.loads(l) for l in open(batch_jsonl, encoding="utf-8") if l.strip()] if os.path.isfile(batch_jsonl) else []
        walls = [r.get("ms_wall") for r in recs if isinstance(r.get("ms_wall"), (int, float))]
        gens = [r.get("ms_generate") for r in recs if isinstance(r.get("ms_generate"), (int, float))]
        h1cli = os.path.join(RT, "runtime", "bin", "h1cli-linux-amd64")
        if not os.path.isfile(h1cli):
            h1cli = os.path.join(here, "bin", "h1cli-linux-amd64")
        checks = []
        for r in recs[:5]:
            tmp = os.path.join("/tmp", "h2_direct_%s" % os.path.basename(r["out"]))
            c2 = [h1cli, "-model", h1_model, "-prompt", r["prompt"], "-out", tmp, "-json"]
            rc2, out2, err2, _ = run(c2, timeout=120)
            same = os.path.isfile(tmp) and shaf(tmp) == r.get("png_sha256")
            checks.append({"prompt_id": r["prompt_id"], "prompt": r["prompt"], "h2cli_png_sha256": r.get("png_sha256"),
                           "direct_h1_png_sha256": shaf(tmp) if os.path.isfile(tmp) else None, "equal": bool(same)})
            if os.path.isfile(tmp):
                os.remove(tmp)
        img_summary = {"ok": bool(bsum.get("ok")) and len(recs) == len(rows_in), "engine": "h1_dispatch", "model": h1_model,
                       "model_file_sha256": shaf(h1_model), "h1cli": h1cli, "h1cli_sha256": shaf(h1cli) if os.path.isfile(h1cli) else None,
                       "n_prompts": len(rows_in), "n_rendered": len(recs), "out_dir": pred_dir, "rows_ok": bsum.get("rows_ok"),
                       "rows_failed": bsum.get("rows_failed"), "ms_wall_per_image": stats(walls), "ms_generate_per_image": stats(gens),
                       "direct_h1_crosscheck_n": len(checks), "direct_h1_crosscheck_all_equal": all(c["equal"] for c in checks) and len(checks) > 0,
                       "direct_h1_crosscheck": checks, "batch_ms_wall": round(dt * 1000.0, 1)}
        with open(os.path.join(OUT, "image_dispatch_summary.json"), "w", encoding="utf-8") as f:
            json.dump(img_summary, f, indent=2, ensure_ascii=False)
        print("[collect] image batch: rendered=%d/%d ok=%s direct_equal=%s wall_p50=%s" % (len(recs), len(rows_in), img_summary["ok"], img_summary["direct_h1_crosscheck_all_equal"], stats(walls)["median"]))
    else:
        notes.append("H1 image batch UNRUN (h1 model/scenes missing or --skip-image-batch)")

    # 5. offline evidence
    env = {"MODEL": models[0] if models else "", "INDEX": mem_index if os.path.isfile(mem_index) else "",
           "H1MODEL": h1_model if os.path.isfile(h1_model) else ""}
    rc, out, err, _ = run([os.path.join(here, "scripts", "offline_evidence.sh")], env=env, timeout=300)
    offline_txt = open(os.path.join(OUT, "offline_evidence.txt"), encoding="utf-8").read() if os.path.isfile(os.path.join(OUT, "offline_evidence.txt")) else ""
    offline_ok = ("NETWORK_PACKAGES_FOUND=NO" in offline_txt) and ("network_syscall_lines=0" in offline_txt)

    # 6. runtime_summary.csv
    def add_row(artifact, category, path, latency=None, rss=None, n_reps=None, sc=None, offline=None, status="PASS", note=""):
        row = {"artifact": artifact, "category": category, "bytes": None, "sha256": None,
               "latency_ms_p50": None, "latency_ms_p95": None, "latency_ms_mean": None,
               "rss_kb": rss, "n_reps": n_reps,
               "selfcheck_pass": (sc or {}).get("checks_passed"), "selfcheck_total": (sc or {}).get("checks_total"),
               "offline_ok": offline, "status": status, "note": note}
        if path and os.path.isfile(path):
            row["bytes"] = os.path.getsize(path)
            row["sha256"] = shaf(path)
        if latency:
            row["latency_ms_p50"] = latency.get("median")
            row["latency_ms_p95"] = latency.get("p95")
            row["latency_ms_mean"] = latency.get("mean")
        summary_rows.append(row)

    sc_counts = {"checks_passed": sc_full.get("checks_passed"), "checks_total": sc_full.get("checks_total")}
    base_bench = llm_bench.get("tinyllm_base_t1", {})
    add_row("h2cli-linux-amd64", "host_cli", h2cli,
            latency=(base_bench.get("ms_per_token") if base_bench else None), rss=(base_bench.get("peak_rss_kb") or (base_bench.get("bench") or {}).get("peak_rss_kb")),
            n_reps=a.bench_reps, sc=sc_counts, offline=offline_ok,
            note="static Linux x86_64, pure Go stdlib; latency=LLM decode ms/token (tinyllm_base, threads=1 pinned, bench tokens=%d); rss=peak RSS" % a.bench_tokens)
    for nm in ("h2cli-android-x86_64", "h2cli-android-arm64"):
        p = os.path.join(here, "bin", nm)
        if os.path.isfile(p):
            add_row(nm, "apk", p, status="UNRUN",
                    note="Android PIE binary; runtime execution UNRUN at host collection time (see emulator evidence if APK test ran)")
    for mp in models:
        tag = os.path.splitext(os.path.basename(mp))[0]
        b = llm_bench.get(tag + "_t1", {})
        add_row(os.path.basename(mp), "model", mp, latency=b.get("ms_per_token"), rss=(b.get("peak_rss_kb") or (b.get("bench") or {}).get("peak_rss_kb")),
                n_reps=a.bench_reps, sc=sc_counts, offline=offline_ok,
                note="h2m; variant=%s; latency=decode ms/token threads=1; prefill_p50=%s ms; params=%s" % (
                    b.get("variant"), (b.get("ms_prefill") or {}).get("median"), b.get("params")))
    if search_summary:
        add_row(os.path.basename(mem_index), "search", mem_index, latency=search_summary["latency_ms_search_only"],
                rss=None, n_reps=search_summary["n_queries"], sc=sc_counts, offline=offline_ok,
                note="h2mem in-process BM25/AST/hybrid; hit@1=%.3f hit@3=%.3f mrr=%.3f; latency=search-only ms; CLI wall p50=%s ms" % (
                    search_summary["hit1"], search_summary["hit3"], search_summary["mrr"], search_summary["ms_total_cli_wall"]["median"]))
    if data_search:
        add_row(os.path.basename(data_index), "search", data_index, latency=data_search["latency_ms_search_only"],
                rss=None, n_reps=data_search["n_queries"], sc=sc_counts, offline=offline_ok,
                note="h2mem in-process on data corpus (queries_base); hit@1=%.3f hit@3=%.3f mrr=%.3f; latency=search-only ms; CLI wall p50=%s ms" % (
                    data_search["hit1"], data_search["hit3"], data_search["mrr"], data_search["ms_total_cli_wall"]["median"]))
    if img_summary:
        add_row("h1_128.h1m (H1 image dispatch via h2cli)", "model", h1_model, latency=img_summary["ms_wall_per_image"],
                rss=None, n_reps=img_summary["n_rendered"], sc=sc_counts, offline=offline_ok,
                note="H2 keeps H1 images; %d zh-even test prompts rendered via H1 engine; direct H1 CLI PNG sha equal=%s" % (
                    img_summary["n_rendered"], img_summary["direct_h1_crosscheck_all_equal"]))
        add_row("h2cli image dispatch batch (h1cli + h1_128.h1m)", "host_cli", None, latency=img_summary["ms_wall_per_image"],
                rss=None, n_reps=img_summary["n_rendered"], sc=sc_counts, offline=offline_ok,
                note="per-image ms_wall p50/p95/mean; batch wall=%s ms" % img_summary["batch_ms_wall"])
    if parity_summary:
        for m in parity_summary.get("models", []):
            add_row("parity:" + m["model"], "parity", None, n_reps=m["n_prompts"], status=m["status"],
                    note="argmax=%.2f%% ids=%.2f%% gen=%.2f%% max|dlogit|=%.3e tol=%s; %s" % (
                        m["argmax_match_pct"], m["prompt_ids_exact_pct"], m["gen_exact_pct"], m["max_abs_logit_diff"], m["tolerance"], m.get("note", "")))
    emu_path = os.path.join(OUT, "emulator_summary.json")
    if os.path.isfile(emu_path):
        try:
            emu = json.load(open(emu_path))
            for r in emu.get("summary_rows", []):
                summary_rows.append(r)
        except Exception:
            pass
    else:
        add_row("hydrogen-h2-debug.apk", "apk", None, status="UNRUN",
                note="H2 APK/emulator test not run at host collection time")
    cols = ["artifact", "category", "bytes", "sha256", "latency_ms_p50", "latency_ms_p95", "latency_ms_mean", "rss_kb",
            "n_reps", "selfcheck_pass", "selfcheck_total", "offline_ok", "status", "note"]
    with open(os.path.join(OUT, "runtime_summary.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in summary_rows:
            w.writerow(r)
    # save aggregate json for README generation
    agg = {"sc_standalone": sc_standalone, "sc_full": sc_full, "offline_ok": offline_ok, "llm_bench": llm_bench,
           "gen_summaries": gen_summaries, "parity": parity_summary, "search": search_summary, "search_data": data_search, "image": img_summary,
           "notes": notes, "summary_rows": summary_rows, "models": models, "h2cli": h2cli, "mem_index": mem_index,
           "h1_model": h1_model, "bin_dir": os.path.join(here, "bin"), "out": OUT, "root": RT}
    with open(os.path.join(OUT, "evidence_aggregate.json"), "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2, ensure_ascii=False)
    ok = bool(sc_full.get("ok")) and bool(sc_standalone.get("ok")) and offline_ok
    if parity_summary:
        ok = ok and parity_ok
    if search_summary:
        ok = ok and search_summary["ok"]
    if img_summary:
        ok = ok and img_summary["ok"] and img_summary["direct_h1_crosscheck_all_equal"]
    print("[collect] OVERALL:", "PASS" if ok else "FAIL", "| notes:", notes)
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
