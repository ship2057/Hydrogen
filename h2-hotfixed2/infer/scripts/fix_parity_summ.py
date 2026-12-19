#!/usr/bin/env python3
# Recompute parity summary status/metrics from raw parity tokens JSONL (fixes RAG-ref count aggregation bug).
import csv, glob, json, os, sys
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
for pre in ("hotfix_rag", "hotfix_nomem", "hotfix_norag"):
    sp = os.path.join(OUT, pre + "parity_summary.json")
    tp = os.path.join(OUT, pre + "parity_tokens.jsonl")
    if not os.path.isfile(sp) or not os.path.isfile(tp):
        continue
    js = json.load(open(sp, encoding="utf-8"))
    rows = [json.loads(l) for l in open(tp, encoding="utf-8") if l.strip()]
    by = {}
    for r in rows:
        by.setdefault(r["model"], []).append(r)
    models = []
    for m in js.get("models", []):
        rr = by.get(m["model"], [])
        n = len(rr)
        pct = lambda k: round(100.0 * sum(1 for x in rr if x.get(k)) / max(1, n), 2)
        md = max([x.get("max_abs_logit_diff", 0.0) for x in rr] or [0.0])
        status = "PASS" if (n > 0 and all(x.get("ok") for x in rr)) else "FAIL"
        m2 = dict(m)
        m2["n_prompts"] = n
        m2["prompt_ids_exact_pct"] = pct("prompt_ids_equal")
        m2["gen_exact_pct"] = pct("generated_equal")
        m2["argmax_match_pct"] = pct("argmax_match")
        m2["max_abs_logit_diff"] = md
        m2["rag_prompt_exact_pct"] = ""
        m2["status"] = status
        m2["note"] = (m.get("note") or "") + "; status recomputed from parity_tokens.jsonl (all row ok)"
        models.append(m2)
    js["models"] = models
    js["overall"] = "PASS" if models and all(x["status"] == "PASS" for x in models) else "FAIL"
    js["ok"] = js["overall"] == "PASS"
    js["note"] = "summary recomputed from raw parity_tokens.jsonl (raw per-row ok flags authoritative)"
    json.dump(js, open(sp, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    cols = ["model", "variant", "file_sha256", "weights_sha256", "params", "use_refiner", "rag_on", "rag_index", "rag_index_sha256", "rag_k", "rag_c",
            "n_prompts", "max_new", "tolerance", "prompt_ids_exact_pct", "gen_exact_pct", "argmax_match_pct", "max_abs_logit_diff", "rag_prompt_exact_pct", "status", "note"]
    with open(os.path.join(OUT, pre + "parity_summary.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
        for m in models: w.writerow(m)
    print(pre, js["overall"], [(m["model"], m["status"], m["argmax_match_pct"], m["max_abs_logit_diff"]) for m in models])
