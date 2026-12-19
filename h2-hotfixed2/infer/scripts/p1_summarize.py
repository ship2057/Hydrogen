#!/usr/bin/env python3
"""Summarize P1 v4 Go strict identity runs (base/hc/hc_rand @96 & @160 as available) -> p1_identity_strict.csv/json + p1_README.md."""
import csv, hashlib, json, os, sys
OUT = sys.argv[1] if len(sys.argv) > 1 else "/ship-ai/Hydrogen/h2-hotfixed2/results/runtime"
runs = [("p1_base_m96", "base", 96), ("p1_hcrand_m96", "hc_rand", 96), ("p1_hc_m96", "hc", 96),
        ("p1_base_m160", "base", 160), ("p1_hcrand_m160", "hc_rand", 160), ("p1_hc_m160", "hc", 160)]
rows = []
for tag, variant, mn in runs:
    sp = os.path.join(OUT, tag + "_identity_rag_on_summary.json")
    if not os.path.isfile(sp):
        rows.append({"tag": tag, "variant": variant, "max_new": mn, "status": "UNRUN"}); continue
    s = json.load(open(sp, encoding="utf-8"))
    bc = s.get("by_category") or {}
    if not s.get("mem_index_sha256") and s.get("mem_index"):
        ip = os.path.join(os.path.dirname(OUT.rstrip("/")), "memory", "index", s["mem_index"])
        if os.path.isfile(ip):
            s["mem_index_sha256"] = hashlib.sha256(open(ip, "rb").read()).hexdigest()
    rows.append({"tag": tag, "variant": variant, "model": os.path.basename(s.get("model", "")) if s.get("model") else "", "model_file_sha256": s.get("model_file_sha256", ""),
                 "rag_index": s.get("mem_index") or s.get("rag_index") or "", "rag_index_sha256": s.get("mem_index_sha256") or s.get("rag_index_sha256") or "",
                 "max_new": mn, "n": s.get("n_scored"), "accuracy": s.get("accuracy"), "identity_category_acc": s.get("identity_category_acc"),
                 "refusal_acc": s.get("refusal_acc"), "refusal_n": s.get("refusal_n"), "non_refusal_acc": s.get("non_refusal_acc"), "non_refusal_n": s.get("non_refusal_n"),
                 "boundary_acc": (bc.get("boundary") or {}).get("acc"), "provenance_acc": (bc.get("provenance") or {}).get("acc"), "identity_n": (bc.get("identity") or {}).get("n"),
                 "refusal_cat_acc": (bc.get("refusal") or {}).get("acc"), "threads": s.get("threads"), "wall_ms_total": s.get("wall_ms_total"),
                 "repetition_penalty": s.get("repetition_penalty"), "no_repeat_ngram": s.get("no_repeat_ngram"), "stop_strings": s.get("stop_strings"),
                 "status": "PASS" if s.get("n_scored", 0) > 0 else "UNRUN"})
cols = ["tag", "variant", "model", "model_file_sha256", "rag_index", "rag_index_sha256", "max_new", "n", "accuracy", "identity_category_acc", "refusal_acc", "refusal_n", "non_refusal_acc", "non_refusal_n", "boundary_acc", "provenance_acc", "identity_n", "refusal_cat_acc", "threads", "wall_ms_total", "repetition_penalty", "no_repeat_ngram", "stop_strings", "status"]
with open(os.path.join(OUT, "p1_identity_strict.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
    for r in rows: w.writerow(r)
json.dump({"schema": "hydrogen_h2_hotfix2_p1_v1", "rubric": "eval_lib strict refused-only", "runs": rows,
           "note": "v4 models tinyllm_hotfix2_{base,hc,hc_rand} (exact shas in rows); hotfixed2 canonical index; RAG on K=3 C=600; identity max_new 96 (official) & 160 (control); raw rows p0_go_<variant>_mn<max_new>_identity_rows.jsonl + p1_<tag>_identity_rows.jsonl"},
          open(os.path.join(OUT, "p1_summary.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
md = ["# H2-hotfixed2 — P1: v4 Go strict identity 268 (max_new=96 official; 160 control if run)\n",
      "Go h2cli (new, rp/stop-capable, defaults off) + v4 模型 tinyllm_hotfix2_{base,hc,hc_rand}.h2m + hotfixed2 canonical 索引 75949175…，RAG on K=3 C=600，strict = eval_lib refused-only。原始逐行：p0_go_<variant>_mn<max_new>_identity_rows.jsonl；逐运行 p1_<tag>_identity_{rag_on.csv,rows.jsonl}。\n",
      "| run | variant | model sha256 | index sha256 | max_new | n | strict acc | identity | provenance | refusal(108) | non-refusal(160) | boundary(96) | wall ms |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    if r.get("status") == "UNRUN":
        md.append("| %s | %s | - | - | %s | - | UNRUN | - | - | - | - | - | - |" % (r["tag"], r["variant"], r["max_new"])); continue
    md.append("| %s | %s | %s | %s | %s | %s | **%.2f%%** | %.2f%% | %.2f%% | %.2f%% | %.2f%% | %.2f%% | %s |" % (
        r["tag"], r["variant"], (r["model_file_sha256"] or "")[:12], (r["rag_index_sha256"] or "")[:12], r["max_new"], r["n"], 100 * r["accuracy"], 100 * (r["identity_category_acc"] or 0), 100 * (r["provenance_acc"] or 0), 100 * (r["refusal_acc"] or 0), 100 * (r["non_refusal_acc"] or 0), 100 * (r["boundary_acc"] or 0), r["wall_ms_total"]))
md += ["", "- 决策规则（lead/llm）：v4 hc 若 strict@96+Go@96 >80 且 margin>=82 → 选 hc；否则 v4 hc_rand/base 若通过 → 选通过者（hc_rand 优先，除非 base 明显更好）；否则回退 v3 hc_rand（96=82.46%）。官方 identity max_new=96。",
       "- 生成参数默认 r=1.0 / no_repeat_ngram=0 / stop=[]（如 lead 采纳 rp/ngram 则重跑并记录实际参数）。", ""]
open(os.path.join(OUT, "p1_README.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("P1:", [(r["tag"], r.get("status"), r.get("accuracy")) for r in rows])
