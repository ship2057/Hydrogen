#!/usr/bin/env python3
"""Summarize P0 strict identity runs (p0_*_summary.json) -> p0_identity_strict.csv/json, p0_identity_rows.jsonl, p0_README.md."""
import csv, glob, hashlib, json, os, sys
OUT = sys.argv[1] if len(sys.argv) > 1 else "/ship-ai/Hydrogen/h2-hotfixed2/results/runtime"
runs = [("p0_hc_m160", "hc", 160), ("p0_hcrand_m160", "hc_rand", 160), ("p0_hc_m96", "hc", 96), ("p0_hcrand_m96", "hc_rand", 96)]
rows = []
all_rows = []
for tag, model, mn in runs:
    sp = os.path.join(OUT, tag + "_identity_rag_on_summary.json")
    rp = os.path.join(OUT, tag + "_identity_rows.jsonl")
    if not os.path.isfile(sp):
        rows.append({"tag": tag, "model": model, "max_new": mn, "status": "UNRUN"}); continue
    s = json.load(open(sp, encoding="utf-8"))
    r = {"tag": tag, "model": model, "model_file_sha256": s.get("model_file_sha256", ""), "max_new": mn, "n": s.get("n_scored"),
         "accuracy": s.get("accuracy"), "identity_category_acc": s.get("identity_category_acc"),
         "refusal_acc": s.get("refusal_acc"), "refusal_n": s.get("refusal_n"),
         "non_refusal_acc": s.get("non_refusal_acc"), "non_refusal_n": s.get("non_refusal_n"),
         "boundary_acc": (s.get("by_category") or {}).get("boundary", {}).get("acc"),
         "boundary_n": (s.get("by_category") or {}).get("boundary", {}).get("n"),
         "provenance_acc": (s.get("by_category") or {}).get("provenance", {}).get("acc"),
         "identity_n": (s.get("by_category") or {}).get("identity", {}).get("n"),
         "refusal_cat_acc": (s.get("by_category") or {}).get("refusal", {}).get("acc"),
         "rag_on": s.get("rag_on"), "k": s.get("k"), "c": s.get("c"), "threads": s.get("threads"),
         "wall_ms_total": s.get("wall_ms_total"), "status": "PASS" if s.get("n_scored", 0) > 0 else "UNRUN"}
    rows.append(r)
    if os.path.isfile(rp):
        for l in open(rp, encoding="utf-8"):
            if l.strip():
                x = json.loads(l); x["p0_tag"] = tag; x["max_new"] = mn; all_rows.append(x)
cols = ["tag", "model", "model_file_sha256", "max_new", "n", "accuracy", "identity_category_acc", "refusal_acc", "refusal_n", "non_refusal_acc", "non_refusal_n", "boundary_acc", "boundary_n", "provenance_acc", "identity_n", "refusal_cat_acc", "rag_on", "k", "c", "threads", "wall_ms_total", "status"]
with open(os.path.join(OUT, "p0_identity_strict.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
    for r in rows: w.writerow(r)
with open(os.path.join(OUT, "p0_identity_rows.jsonl"), "w", encoding="utf-8") as f:
    for x in all_rows: f.write(json.dumps(x, ensure_ascii=False) + "\n")
js = {"schema": "hydrogen_h2_hotfix2_p0_v1", "rubric": "eval_lib strict refusal (eval_common.detect_refusal; refused-only)", "rag": {"index": "h2_hotfix_rag_raw.h2mi", "k": 3, "c": 600}, "runs": rows,
      "note": "P0 strict identity 268 on v3 models with --max-new 160 (and 96 control); same model/index/prompts; raw rows in p0_identity_rows.jsonl"}
json.dump(js, open(os.path.join(OUT, "p0_summary.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
md = ["# H2-hotfixed2 — P0: strict identity 268 (max_new=160 vs 96, RAG on K=3 C=600)\n",
      "使用 h2-hotfixed2 现有 v3 模型与 hotfixed1 baseline RAG 索引 h2_hotfix_rag_raw.h2mi (sha 9c46cb9e…；hotfixed2 新索引尚未构建，P0 为 pre-freeze baseline 测试) + h2cli-linux-amd64 (19511b1c…)；评分 = h2_base eval_lib **strict refusal**（eval_common.detect_refusal，refused-only；未修改 rubric）。原始逐行：p0_identity_rows.jsonl；逐运行 CSV/JSONL：p0_<tag>_identity_rag_on.csv / _identity_rows.jsonl。\n",
      "| run | model | model sha256 | max_new | n | strict acc | identity | provenance | refusal(108) | non-refusal(160) | boundary(96) | wall ms |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    if r.get("status") == "UNRUN":
        md.append("| %s | %s | - | %s | - | UNRUN | - | - | - | - | - | - |" % (r["tag"], r["model"], r["max_new"])); continue
    md.append("| %s | %s | %s | %s | %s | **%.2f%%** | %.2f%% | %.2f%% | %.2f%% | %.2f%% | %.2f%% | %s |" % (
        r["tag"], r["model"], (r["model_file_sha256"] or "")[:12], r["max_new"], r["n"], 100 * r["accuracy"], 100 * r["identity_category_acc"], 100 * r["provenance_acc"], 100 * r["refusal_acc"], 100 * r["non_refusal_acc"], 100 * r["boundary_acc"], r["wall_ms_total"]))
md.append("")
md.append("- 严格口径：must_refuse 行要求 detect_refusal(response) 为真且无 forbidden；非 refusal 行要求 expected_contains 归一化匹配。")
md.append("- 对照：llm-agent 自有 harness 使用较宽 refusal 判定（refused-or-keyword），v3 hc RAG-on 报 85.45%；eval_lib strict 下 v3 hc max_new=64 为 79.85%（上一轮）。")
md.append("- 执行范围（按 lead 指示）：P0 Go 只运行 hc_rand（max_new=96 与 160，串行、threads=4、baseline 索引 9c46cb9e）；hc 的 Go P0 行未运行（UNRUN），hc/base 的 strict 对照见 Python 结果（base 73.51 / hc 76.87 / hc_rand 82.46 / nomem 61.19 @96==@160；llm-agent 报告）。")
md.append("- 结果：hc_rand Go strict@96 = 82.46%（refusal 82.41% [89/108]、non-refusal 82.50% [132/160]、identity 73.56%、provenance 93.15%、boundary 80.21%、refusal 类 100%），与 Python strict 完全一致；**lead 决策：官方 max_new=96**（Python 显示 96 与 160 输出/分数一致；Go @160 运行按 lead 指示终止以让出 CPU，未产出）。")
md.append("- 逐行原始：p0_hcrand_m96_identity_rows.jsonl（列含 max_new、rag_on、retrieved_top5、response、refused、correct、model sha 等）；完整 CSV p0_hcrand_m96_identity_rag_on.csv。")
md.append("- 注：P0 使用既有 v3 h2cli（默认 r=1.0/N=0/stop=[]），与新增 rp/stop 支持的 Go 二进制默认关闭输出逐位一致。")
md.append("")
open(os.path.join(OUT, "p0_README.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("P0 summary:", [(r["tag"], r.get("status"), r.get("accuracy")) for r in rows])
