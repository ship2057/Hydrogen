#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""H2-hotfixed3 execution-layer evaluation (separate from raw model metrics).

  code: raw vs +rename/repair (deterministic postprocess.py; prompt-derived entrypoint only)
  IR: balanced raw vs H2-hc fallback vs routed policy (fallback if balanced valid<0.92 or intent<0.65)
Writes repaired preds + metrics JSON + exec_summary.csv; never mixes into raw model headline.
"""
import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import postprocess
import eval_hotfix as E


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def load_preds(preds_dir, tag):
    p = os.path.join(preds_dir, tag + ".jsonl")
    return read_jsonl(p) if os.path.exists(p) else []


def rows_for(data_dir, fn, extra_dirs=None):
    cands = [os.path.join(data_dir, "eval", fn), os.path.join(data_dir, fn)]
    for d in extra_dirs or []:
        cands.append(os.path.join(d, fn))
    for c in cands:
        if os.path.exists(c):
            return read_jsonl(c), c
    return [], None


def code_metrics(rows, preds, fn):
    by_id = {str(p.get("id")): p for p in preds}
    aligned = []
    for r in rows:
        p = by_id.get(str(r.get("id")))
        aligned.append(p if p is not None else {"id": r.get("id"), "response": ""})
    return E.eval_code(rows, aligned, fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(HERE, "data_raw"))
    ap.add_argument("--preds-dir", default=os.path.join(HERE, "..", "results", "llm", "preds"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "..", "results", "llm", "exec"))
    ap.add_argument("--code-sets", default="code_eval_promptheldout.jsonl,code_eval_funcdisjoint.jsonl")
    ap.add_argument("--extra-sets", default="", help="fn:eval_dir:preds_tag,... for renamed eval sets")
    ap.add_argument("--ir-tag", default="")
    ap.add_argument("--ir-fallback-tag", default="")
    ap.add_argument("--fallback-valid-threshold", type=float, default=0.92)
    ap.add_argument("--fallback-intent-threshold", type=float, default=0.65)
    ap.add_argument("--skip-ir", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    preds = load_preds(args.preds_dir, args.tag)
    summary = []
    out_preds = []
    # ---------- code ----------
    sets = [("code_eval_promptheldout.jsonl", ""), ("code_eval_funcdisjoint.jsonl", "")] if args.code_sets == "default" else [
        (x.strip(), "") for x in args.code_sets.split(",") if x.strip()]
    for spec in [x for x in args.extra_sets.split(",") if x.strip()]:
        parts = spec.split(":")
        if len(parts) == 3:
            sets.append((parts[0], parts[1] + "|" + parts[2]))
    for fn, ext in sets:
        eval_dir = ""
        ptag = args.tag
        if ext:
            eval_dir, ptag = ext.split("|", 1)
        rows, rpath = rows_for(args.data_dir, fn, [eval_dir] if eval_dir else [])
        if not rows:
            print("[exec] skip missing set", fn)
            continue
        cp = preds if ptag == args.tag else load_preds(args.preds_dir, ptag)
        by_id = {str(p.get("id")): p for p in cp}
        raw, rep = [], []
        kinds = {}
        for r in rows:
            p = by_id.get(str(r.get("id")), {"id": r.get("id"), "response": ""})
            resp = p.get("response", "")
            rp = postprocess.repair_code(resp, r.get("prompt", ""))
            kinds[rp["kind"]] = kinds.get(rp["kind"], 0) + 1
            raw.append(p)
            rep.append({**p, "response_raw": resp, "response": rp["text"], "repair": {k: rp[k] for k in ("changed", "kind", "entrypoint", "compiled")}})
            out_preds.append({"id": r.get("id"), "file": fn, "response": rp["text"], "response_raw": resp, "repair": {k: rp[k] for k in ("changed", "kind", "entrypoint", "compiled")}})
        m_raw = E.eval_code(rows, raw, fn)
        m_rep = E.eval_code(rows, rep, fn)
        base = fn[:-6] if fn.endswith(".jsonl") else fn
        rec = {"tag": args.tag, "kind": "code", "set": base, "n": len(rows), "kinds": kinds,
               "raw_compile_rate": m_raw.get("compile_rate"), "raw_tested": m_raw.get("tested"), "raw_test_pass": m_raw.get("test_pass_rate"),
               "raw_pass_all": m_raw.get("pass_all_rate"), "rep_compile_rate": m_rep.get("compile_rate"),
               "rep_tested": m_rep.get("tested"), "rep_test_pass": m_rep.get("test_pass_rate"), "rep_pass_all": m_rep.get("pass_all_rate")}
        summary.append(rec)
        print("[exec][code]", json.dumps(rec, ensure_ascii=False))
        with open(os.path.join(args.out_dir, args.tag + "_" + base + "_repair_metrics.json"), "w", encoding="utf-8") as f:
            json.dump({"raw": m_raw, "repaired": m_rep, "kinds": kinds, "rows": len(rows)}, f, ensure_ascii=False, indent=2)
    if out_preds:
        with open(os.path.join(args.out_dir, args.tag + "_code_repaired_preds.jsonl"), "w", encoding="utf-8") as f:
            for o in out_preds:
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
    # ---------- IR fallback ----------
    ir_tag = args.ir_tag or args.tag
    fb_tag = args.ir_fallback_tag
    if not args.skip_ir and fb_tag:
        rows, _ = rows_for(args.data_dir, "ir_eval.jsonl")
        def ir_preds(tag):
            ps = [p for p in load_preds(args.preds_dir, tag) if p.get("file") == "ir_eval.jsonl"]
            return ps
        bp = ir_preds(ir_tag)
        fp = ir_preds(fb_tag)
        if rows and bp and fp:
            by_b = {str(p.get("id")): p for p in bp}
            by_f = {str(p.get("id")): p for p in fp}
            bal = [by_b.get(str(r.get("id")), {"id": r.get("id"), "response": ""}) for r in rows]
            fb = [by_f.get(str(r.get("id")), {"id": r.get("id"), "response": ""}) for r in rows]
            mb = E.eval_ir(rows, bal)
            mf = E.eval_ir(rows, fb)
            trigger = (mb.get("valid_json_rate", 0) < args.fallback_valid_threshold) or (mb.get("intent_ok_rate", 0) < args.fallback_intent_threshold)
            routed = mf if trigger else mb
            rec = {"tag": args.tag, "kind": "ir", "set": "ir_eval", "n": len(rows),
                   "balanced_tag": ir_tag, "fallback_tag": fb_tag,
                   "balanced_valid": mb.get("valid_json_rate"), "balanced_intent": mb.get("intent_ok_rate"),
                   "balanced_field": mb.get("field_acc_micro") if "field_acc_micro" in mb else mb.get("semantic_rate"),
                   "fallback_valid": mf.get("valid_json_rate"), "fallback_intent": mf.get("intent_ok_rate"),
                   "fallback_field": mf.get("field_acc_micro") if "field_acc_micro" in mf else mf.get("semantic_rate"),
                   "fallback_triggered": bool(trigger), "routed_valid": routed.get("valid_json_rate"),
                   "routed_intent": routed.get("intent_ok_rate"),
                   "thresholds": {"valid": args.fallback_valid_threshold, "intent": args.fallback_intent_threshold}}
            summary.append(rec)
            print("[exec][ir]", json.dumps(rec, ensure_ascii=False))
            with open(os.path.join(args.out_dir, args.tag + "_ir_fallback_metrics.json"), "w", encoding="utf-8") as f:
                json.dump({"balanced": mb, "fallback": mf, "routed": routed, "trigger": trigger}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out_dir, args.tag + "_exec_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    sp = os.path.join(args.out_dir, "exec_summary.csv")
    keys = []
    for r in summary:
        for k in r:
            if k not in keys:
                keys.append(k)
    exists = os.path.exists(sp)
    with open(sp, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        if not exists:
            w.writeheader()
        for r in summary:
            w.writerow({k: (json.dumps(r[k], ensure_ascii=False) if isinstance(r.get(k), (dict, list)) else r.get(k, "")) for k in keys})
    print("[exec] wrote", os.path.join(args.out_dir, args.tag + "_exec_summary.json"))


if __name__ == "__main__":
    main()
