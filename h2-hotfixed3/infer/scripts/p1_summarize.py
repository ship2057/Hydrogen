#!/usr/bin/env python3
"""Summarize H2-hotfixed3 Balanced Go strict identity runs -> p1_identity_strict.csv/json + p1_README.md.
Reads hotfix_identity_rag_on_summary.json (Balanced, tag hotfix) + p1_{base,hc,hc_rand,nomem}_m96 summaries."""
import csv, hashlib, json, os, sys
OUT = sys.argv[1] if len(sys.argv) > 1 else "/ship-ai/Hydrogen/h2-hotfixed3/results/runtime"
runs = [("hotfix=hf3_balanced", "balanced", 96), ("p1_base_m96", "base", 96), ("p1_hc_m96", "hc", 96), ("p1_hc_rand_m96", "hc_rand", 96), ("p1_nomem_m96", "nomem", 96)]
rows = []
for tag, variant, mn in runs:
    if tag.startswith("hotfix="):
        sp = os.path.join(OUT, "hotfix_identity_rag_on_summary.json")
    elif tag == "p1_nomem_m96":
        sp = os.path.join(OUT, "p1_nomem_m96_identity_rag_on_summary.json")
    else:
        sp = os.path.join(OUT, tag + "_identity_rag_on_summary.json")
    label = tag.split("=")[0]
    if not os.path.isfile(sp):
        rows.append({"tag": label, "variant": variant, "max_new": mn, "status": "UNRUN"}); continue
    s = json.load(open(sp, encoding="utf-8"))
    bc = s.get("by_category") or {}
    if not s.get("mem_index_sha256") and s.get("mem_index"):
        ip = os.path.join(os.path.dirname(OUT.rstrip("/")), "memory", "index", s["mem_index"])
        if os.path.isfile(ip):
            s["mem_index_sha256"] = hashlib.sha256(open(ip, "rb").read()).hexdigest()
    rows.append({"tag": label, "variant": variant, "model": os.path.basename(s.get("model", "")) if s.get("model") else "", "model_file_sha256": s.get("model_file_sha256", ""),
                 "rag_index": s.get("mem_index") or s.get("rag_index") or "", "rag_index_sha256": s.get("mem_index_sha256") or s.get("rag_index_sha256") or "",
                 "max_new": mn, "n": s.get("n_scored"), "accuracy": s.get("accuracy"), "identity_category_acc": s.get("identity_category_acc"),
                 "refusal_acc": s.get("refusal_acc"), "refusal_n": s.get("refusal_n"), "non_refusal_acc": s.get("non_refusal_acc"), "non_refusal_n": s.get("non_refusal_n"),
                 "boundary_acc": (bc.get("boundary") or {}).get("acc"), "provenance_acc": (bc.get("provenance") or {}).get("acc"), "identity_n": (bc.get("identity") or {}).get("n"),
                 "refusal_cat_acc": (bc.get("refusal") or {}).get("acc"), "threads": s.get("threads"), "wall_ms_total": s.get("wall_ms_total"),
                 "status": "PASS" if s.get("n_scored", 0) > 0 else "UNRUN"})
cols = ["tag", "variant", "model", "model_file_sha256", "rag_index", "rag_index_sha256", "max_new", "n", "accuracy", "identity_category_acc", "refusal_acc", "refusal_n", "non_refusal_acc", "non_refusal_n", "boundary_acc", "provenance_acc", "identity_n", "refusal_cat_acc", "threads", "wall_ms_total", "status"]
with open(os.path.join(OUT, "p1_identity_strict.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
    for r in rows: w.writerow(r)
json.dump({"schema": "hydrogen_h2_hotfix3_p1_v1", "rubric": "eval_lib strict refused-only", "runs": rows,
           "note": "hotfixed3 Balanced/controls Go strict identity 268@96 (RAG on K=3 C=600, hotfixed3 index); raw rows p0_go_<variant>_mn96_identity_rows.jsonl; identity-target v4 hc_rand 0cfd5fe1 evidence remains in h2-hotfixed2 (87.69) and is NOT claimed for Balanced"},
          open(os.path.join(OUT, "p1_summary.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
md = ["# H2-hotfixed3 — Balanced Go strict identity 268 @96 (eval_lib refused-only; hotfixed3 index)\n",
      "Go h2cli (hotfix3, -code-rename capable; default off) + hotfixed3 models tinyllm_hotfix3_{balanced,base,hc,hc_rand,nomem}.h2m + hotfixed3 canonical 索引，RAG on K=3 C=600，official identity max_new=96。Balanced identity 仅如实报告（不主张 87）；identity-target 仍为 v4 hc_rand 0cfd5fe1（87.69 strict/Go，证据在 h2-hotfixed2）。\n",
      "| run | variant | model sha256 | index sha256 | max_new | n | strict acc | identity | provenance | refusal(108) | non-refusal(160) | boundary(96) | wall ms |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    if r.get("status") == "UNRUN":
        md.append("| %s | %s | - | - | %s | - | UNRUN | - | - | - | - | - | - |" % (r["tag"], r["variant"], r["max_new"])); continue
    md.append("| %s | %s | %s | %s | %s | %s | **%.2f%%** | %.2f%% | %.2f%% | %.2f%% | %.2f%% | %.2f%% | %s |" % (
        r["tag"], r["variant"], (r["model_file_sha256"] or "")[:12], (r["rag_index_sha256"] or "")[:12], r["max_new"], r["n"], 100 * r["accuracy"], 100 * (r["identity_category_acc"] or 0), 100 * (r["provenance_acc"] or 0), 100 * (r["refusal_acc"] or 0), 100 * (r["non_refusal_acc"] or 0), 100 * (r["boundary_acc"] or 0), r["wall_ms_total"]))
md += ["", "- 原始逐行：p0_go_<variant>_mn96_identity_rows.jsonl（模型 sha/index sha/max_new/response/retrieved_top5/correct 均在行内）；逐运行 p1_*_identity_*；identity_eval 条件见本目录 §4。", "- rp/stop 默认 off；code raw vs +rename 分开报告（见 §4 code 行）。", ""]
open(os.path.join(OUT, "p1_README.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("P1:", [(r["tag"], r.get("status"), r.get("accuracy")) for r in rows])
