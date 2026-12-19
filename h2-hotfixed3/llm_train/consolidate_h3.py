#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Consolidate H2-hotfixed3 curriculum train metrics + eval summary + execution-layer metrics."""
import argparse, csv, hashlib, json, os, struct
HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ("base", "hc", "hc_rand", "nomem")
def read_manifest(path):
    data = open(path, "rb").read()
    assert data[:4] == b"H2M1"
    ml = struct.unpack_from("<I", data, 8)[0]
    man = json.loads(data[64:64 + ml].decode("utf-8"))
    return man, {"file_bytes": len(data), "file_sha256": hashlib.sha256(data).hexdigest(),
                 "weights_sha256": man.get("weights_sha256"), "max_seq": man["config"].get("max_seq"),
                 "refiner_steps": man["config"].get("refiner_steps"), "refiner_routing": man["config"].get("refiner_routing")}
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=os.path.join(HERE, "..", "results", "llm"))
    ap.add_argument("--models-dir", default=os.path.join(HERE, "..", "models"))
    ap.add_argument("--out-name", default="h3_results_table")
    args = ap.parse_args()
    rows = []
    train = {}
    for name in NAMES:
        d = {}
        for st in ("s1", "s2"):
            p = os.path.join(HERE, "runs", "h3_%s_%s" % (name, st), "metrics.json")
            if os.path.exists(p):
                d[st] = json.load(open(p))
        train[name] = d
    evals = {}
    sp = os.path.join(args.results_dir, "eval", "summary.csv")
    if os.path.exists(sp):
        for r in csv.DictReader(open(sp, newline="")):
            evals[r["tag"]] = r
    keys = ("identity_acc", "identity_acc_strict", "identity_acc_loose", "identity_must_refuse_acc", "identity_must_refuse_acc_loose",
            "identity_nonrefuse_acc", "dialogue_acc", "memory_acc", "memory_retrieval_acc", "memory_compression_acc",
            "ir_valid_rate", "ir_schema_rate", "ir_intent_acc", "ir_semantic_rate", "code_eval_promptheldout_compile",
            "code_eval_promptheldout_test_pass", "code_eval_promptheldout_tested", "code_eval_promptheldout_pass_all",
            "code_eval_funcdisjoint_compile", "code_eval_funcdisjoint_test_pass", "code_eval_funcdisjoint_tested",
            "code_eval_funcdisjoint_pass_all")
    for name in NAMES:
        tag = "hotfix3_%s_%s" % (name, "plain" if name == "nomem" else "rag")
        row = {"variant": name, "model_file": "tinyllm_hotfix3_%s.h2m" % name, "eval_tag": tag}
        mp = os.path.join(args.models_dir, row["model_file"])
        if os.path.exists(mp):
            man, finfo = read_manifest(mp)
            row.update({"params": man.get("params"), "backbone_params": man.get("backbone_params"),
                        "refiner_params": man.get("refiner_params"), "model_bytes": finfo["file_bytes"],
                        "file_sha256": finfo["file_sha256"], "weights_sha256": finfo["weights_sha256"],
                        "max_seq": finfo["max_seq"], "refiner_steps": finfo["refiner_steps"],
                        "refiner_routing": finfo["refiner_routing"], "checkpoint_step": man.get("checkpoint_step")})
        for st in ("s1", "s2"):
            tm = train[name].get(st)
            if tm:
                row["%s_steps" % st] = tm.get("steps_run")
                row["%s_examples" % st] = tm.get("train_examples")
                row["%s_val" % st] = tm.get("val_examples")
                row["%s_best_val" % st] = tm.get("best_val_loss")
                row["%s_elapsed_s" % st] = tm.get("elapsed_s")
                row["%s_tokens_seen" % st] = tm.get("tokens_seen")
                row["%s_init_from" % st] = tm.get("init_from")
                row["%s_target" % st] = tm.get("task_target_frac")
        ev = evals.get(tag)
        if ev:
            for k in keys:
                if ev.get(k) not in (None, ""):
                    row[k] = ev[k]
        rows.append(row)
    abl = ["hotfix3_hc_rag_off", "hotfix3_hc_rag_random", "hotfix3_hc_rag_summary", "hotfix3_hc_rag_broken",
           "hotfix3_hc_rp115", "hotfix3_base_id96", "hotfix2_hc_rand_on_h3", "hotfix_hc_rand_on_h3",
           "h2_base_plain", "h2_hc_plain", "h2_hc_rand_plain"]
    for tag in abl:
        if tag in evals:
            r = {"variant": tag, "model_file": evals[tag].get("model", ""), "eval_tag": tag}
            for k in keys:
                if evals[tag].get(k) not in (None, ""):
                    r[k] = evals[tag][k]
            rows.append(r)
    # renamed + exec summaries
    for name in NAMES:
        rt = "hotfix3_%s_renamed" % name
        if rt in evals:
            r = {"variant": "renamed:" + name, "model_file": evals[rt].get("model", ""), "eval_tag": rt}
            for k in keys:
                if evals[rt].get(k) not in (None, ""):
                    r[k] = evals[rt][k]
            rows.append(r)
    ex = os.path.join(args.results_dir, "exec", "exec_summary.csv")
    if os.path.exists(ex):
        for r in csv.DictReader(open(ex, newline="")):
            rows.append({"variant": "exec:" + str(r.get("tag", r.get("kind", ""))), "eval_tag": r.get("set", ""),
                         "exec_kind": r.get("kind"), "raw_compile": r.get("raw_compile_rate"), "raw_tested": r.get("raw_tested"),
                         "raw_test_pass": r.get("raw_test_pass"), "raw_pass_all": r.get("raw_pass_all"),
                         "rep_compile": r.get("rep_compile_rate"), "rep_tested": r.get("rep_tested"),
                         "rep_test_pass": r.get("rep_test_pass"), "rep_pass_all": r.get("rep_pass_all"),
                         "ir_balanced_valid": r.get("balanced_valid"), "ir_balanced_intent": r.get("balanced_intent"),
                         "ir_fallback_valid": r.get("fallback_valid"), "ir_fallback_intent": r.get("fallback_intent"),
                         "ir_fallback_triggered": r.get("fallback_triggered"), "ir_routed_valid": r.get("routed_valid"),
                         "ir_routed_intent": r.get("routed_intent")})
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    out_csv = os.path.join(args.results_dir, args.out_name + ".csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else (json.dumps(r[k], ensure_ascii=False) if isinstance(r.get(k), (dict, list)) else r[k])) for k in fields})
    md = ["| metric | " + " | ".join(str(r["variant"]) for r in rows[:4]) + " |", "|---|" + "---|" * 4]
    for k in fields:
        if k in ("variant", "model_file", "eval_tag", "file_sha256", "weights_sha256", "s1_target", "s2_target"):
            continue
        md.append("| " + k + " | " + " | ".join(str(rows[i].get(k, "")) for i in range(min(4, len(rows)))) + " |")
    open(os.path.join(args.results_dir, args.out_name + ".md"), "w").write("\n".join(md) + "\n")
    print("wrote", out_csv, "rows", len(rows))
if __name__ == "__main__":
    main()
