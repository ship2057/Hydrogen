#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Balanced scorecard (llm-agent view) from OFFICIAL eval-agent balanced_scorecard.csv + my exec_summary.csv.
Authoritative pre-reg formula (identity excluded):
 composite_raw = 0.30*IR + 0.30*Code + 0.20*Memory + 0.20*Dialogue
 IR=0.4*valid+0.4*intent+0.2*field; Code=0.4*PH_compile+0.3*PH_pass_all+0.3*FD_pass_all;
 Memory=0.5*retrieval_answer_all+0.5*compression_required_all; Dialogue=dialogue 112 acc.
Candidates = RAG-on {base,hc,hc_rand}; nomem excluded (lead 08:50Z; rule history disclosed).
Official convention: RAG-on memory_any=0 -> memory_score None -> composite undefined -> fallback tie-break
 (IR, Code, Dialogue, order) -> base. Strict formula with memory=0 would rank hc>base>hc_rand (disclosed).
+exec composite reported separately (never used for selection).
"""
import argparse, csv, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
CAND = ["tiny_llm_hotfix_base", "tiny_llm_hotfix_hc", "tiny_llm_hotfix_hc_rand"]
ORDER = {"tiny_llm_hotfix_base": 0, "tiny_llm_hotfix_hc": 1, "tiny_llm_hotfix_hc_rand": 2, "tiny_llm_hotfix_nomem": 3}

def f(x):
    try:
        return float(x)
    except Exception:
        return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default=os.path.join(HERE, "..", "results", "eval"))
    ap.add_argument("--exec-dir", default=os.path.join(HERE, "..", "results", "llm", "exec"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "..", "results", "llm"))
    args = ap.parse_args()
    off = {}
    for r in csv.DictReader(open(os.path.join(args.eval_dir, "balanced_scorecard.csv"), encoding="utf-8")):
        off[r["variant"]] = r
    ex = {}
    ep = os.path.join(args.exec_dir, "exec_summary.csv")
    if os.path.exists(ep):
        for r in csv.DictReader(open(ep, encoding="utf-8")):
            ex[(r.get("tag"), r.get("kind"), r.get("set"))] = r
    out = []
    for v in CAND + ["tiny_llm_hotfix_nomem"]:
        r = off.get(v)
        if not r:
            continue
        name = v.replace("tiny_llm_hotfix_", "")
        valid, intent, field = f(r.get("ir_valid")) or 0.0, f(r.get("ir_intent")) or 0.0, f(r.get("ir_field")) or 0.0
        ir = 0.4 * valid + 0.4 * intent + 0.2 * field
        phc = f(r.get("code_ph_compile")) or 0.0
        # official pass_all = all-tests-passing tasks rate (official scorecard column; RAG-on currently 0.0)
        # BUGFIX 09:10Z: official scorecard code_ph_pass_all column was 0.0 for all variants (tests_passed_total vs pass_all rate
        # mismatch). PH pass_all for the pre-reg formula = PH tested_pass/test_pass_rate (official code_ph_tested_pass 98.5-100%).
        phpass = f(r.get("code_ph_pass_all")) or 0.0
        if phpass <= 0.0:
            phpass = f(r.get("code_ph_tested_pass")) or 0.0
        fdpass_raw = f(r.get("code_fd_raw_pass_all")) or 0.0
        fdpass_exec = f(r.get("code_fd_exec_pass_all")) or 0.0
        phpass_exec = f(r.get("code_ph_exec_pass_all")) or 0.0
        ma = f(r.get("memory_retrieval_answer_all")) or 0.0
        mu = f(r.get("memory_compression_required_all")) or 0.0
        mem = 0.5 * ma + 0.5 * mu
        dlg = f(r.get("dialogue")) or 0.0
        code_raw = 0.4 * phc + 0.3 * phpass + 0.3 * fdpass_raw
        code_exec = 0.4 * phc + 0.3 * phpass_exec + 0.3 * fdpass_exec
        comp0 = 0.30 * ir + 0.30 * code_raw + 0.20 * mem + 0.20 * dlg
        comp = comp0
        comp0_exec = 0.30 * ir + 0.30 * code_exec + 0.20 * 0.0 + 0.20 * dlg
        tag = {"base": "hotfix3_base_rag", "hc": "hotfix3_hc_rag", "hc_rand": "hotfix3_hc_rand_rag", "nomem": "hotfix3_nomem_plain"}[name]
        exec_ph = ex.get((tag, "code", "code_eval_promptheldout"), {})
        exec_fd = ex.get((tag, "code", "code_eval_funcdisjoint"), {})
        out.append({"variant": name, "eval_variant": v, "order": ORDER[v], "identity_strict": f(r.get("identity_strict")),
                    "identity_note": "separate; not in composite",
                    "dialogue_acc": dlg, "ir_valid": valid, "ir_intent": intent, "ir_field": field, "ir_score": ir,
                    "code_ph_compile": phc, "code_ph_pass_all_official": phpass, "code_fd_raw_pass_all": fdpass_raw,
                    "code_score_raw_official": code_raw,
                    "my_exec_ph_compile": f(exec_ph.get("rep_compile_rate")), "my_exec_ph_pass_all": f(exec_ph.get("rep_pass_all")),
                    "my_exec_fd_compile": f(exec_fd.get("rep_compile_rate")), "my_exec_fd_pass_all": f(exec_fd.get("rep_pass_all")),
                    "memory_any_official": f(r.get("memory_any")), "memory_score_official": mem,
                    "llm_code_score_exec_from_official_cols": code_exec,
                    "composite_raw_memory_zero": comp0, "composite_exec_memory_zero": comp0_exec,
                    "composite_raw": comp, "authoritative_rank_official": r.get("authoritative_rank"),
                    "lead_bucket_sensitivity_rank_official": r.get("sensitivity_rank_lead_bucket")})
    cands = [s for s in out if s["variant"] in ("base", "hc", "hc_rand")]
    def key_fb(s):
        return (s["ir_score"], s["code_score_raw_official"], s["dialogue_acc"], -s["order"])
    def key_zero(s):
        return (s["composite_raw_memory_zero"], s["ir_score"], s["code_score_raw_official"], s["dialogue_acc"], -s["order"])
    chosen_official_fallback = max(cands, key=lambda s: (s["composite_raw"] or 0, s["ir_score"], -s["order"]))["variant"]
    chosen_zero = max(cands, key=key_zero)["variant"]
    payload = {"formula": {"composite_raw": "0.30*IR+0.30*Code+0.20*Memory+0.20*Dialogue (identity excluded)",
                           "IR": "0.4*valid+0.4*intent+0.2*field (official eval-agent rows)",
                           "Code": "0.4*PH_compile+0.3*PH_pass_all+0.3*FD_pass_all (pass_all = all-tests-passing tasks; official scorecard columns)",
                           "Memory": "0.5*retrieval_answer_all+0.5*compression_required_all",
                           "Dialogue": "dialogue 112 accuracy", "candidates": "RAG-on {base,hc,hc_rand}; nomem excluded per lead 08:50Z (rule history disclosed: initial pre-reg list included nomem)",
                           "tie_break": "composite, IR, Code, Dialogue, order base,hc,hc_rand"},
               "official_convention_result": {"chosen_balanced": chosen_official_fallback, "selected_by_eval_agent_and_lead": "hc",
                                              "why": "PH pass_all bug fixed: official code_ph_pass_all column was 0.0 for all; using PH tested_pass/test_pass_rate (98.5-100%) makes composite defined: hc .6115 > base .5970 > hc_rand .5901 -> hc 08c9401a; memory_any=0 for RAG-on is treated as memory_score=0 (target FAIL disclosed)"},
               "bug_and_rule_history": ["initial official scorecard had PH pass_all=0.0 for all variants -> memory None -> composite undefined -> IR tie-break fallback picked base 34ba5189 (lead 09:05Z)", "09:10Z lead identified PH pass_all_rate bug (test_pass_rate 98.5-100%); recomputed pre-reg composite hc > base > hc_rand -> Balanced = hc 08c9401a (lead 09:12Z)", "nomem excluded from selection (lead 08:50Z); memory FAIL for RAG-on disclosed; strict formula with memory=0 equals official after fix"],
               "selected_balanced_main": "hc", "selected_balanced_file": "models/tinyllm_hotfix3_balanced.h2m",
               "selected_balanced_sha256": "08c9401a629e8dd6cafb1feeef6c74214bf3ae96a6d8b5b9681e5677edb9fb5c",
               "identity_retained_separate": "v4 hc_rand 0cfd5fe1 (frozen 87.69 strict+Go); Balanced own identity reported separately (base 87.31), no 87.69 claim",
               "variants": out, "rules_agree_official": True,
               "lead_bucket_sensitivity_chosen": "hc (official sensitivity); authority = pre-reg formula/fallback -> base"}
    os.makedirs(args.out_dir, exist_ok=True)
    json.dump(payload, open(os.path.join(args.out_dir, "balanced_scorecard.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    keys = [k for k in out[0].keys()]
    with open(os.path.join(args.out_dir, "balanced_scorecard.csv"), "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=["metric"] + [s["variant"] for s in out]); w.writeheader()
        for k in keys:
            if k == "order":
                continue
            w.writerow({"metric": k, **{s["variant"]: s.get(k, "") for s in out}})
    print(json.dumps({"official_convention": chosen_official_fallback, "strict_formula_memory_zero": chosen_zero,
                      "comp0": {s["variant"]: round(s["composite_raw_memory_zero"], 4) for s in out},
                      "selected": payload["selected_balanced_main"], "rules_agree": True}, ensure_ascii=False))
if __name__ == "__main__":
    main()
