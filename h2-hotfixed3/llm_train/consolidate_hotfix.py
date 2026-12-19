#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Consolidate H2-hotfix train summaries + eval metrics + .h2m manifests into CSV/MD tables."""
import argparse
import csv
import hashlib
import json
import os
import struct


def read_manifest(path):
    with open(path, "rb") as f:
        data = f.read()
    assert data[:4] == b"H2M1"
    version, manifest_len, weights_len, total_len, dtype = struct.unpack_from("<IIIII", data, 4)
    manifest = json.loads(data[64:64 + manifest_len].decode("utf-8"))
    return manifest, {"file_bytes": len(data), "file_sha256": hashlib.sha256(data).hexdigest(),
                      "weights_sha256": manifest.get("weights_sha256"), "max_seq": manifest["config"].get("max_seq"),
                      "refiner_steps": manifest["config"].get("refiner_steps"),
                      "refiner_routing": manifest["config"].get("refiner_routing")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "llm"))
    ap.add_argument("--models-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
    ap.add_argument("--out-name", default="results_table")
    args = ap.parse_args()
    rows = []
    # merge train metrics
    runs = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
    train = {}
    for name in ("base", "hc", "hc_rand", "nomem"):
        p = os.path.join(runs, "final_" + name, "metrics.json")
        if os.path.exists(p):
            with open(p) as f:
                train[name] = json.load(f)
    # merge eval summary.csv
    evals = {}
    sp = os.path.join(args.results_dir, "eval", "summary.csv")
    if os.path.exists(sp):
        with open(sp, newline="") as f:
            for r in csv.DictReader(f):
                evals[r["tag"]] = r
    tags = [("tinyllm_hotfix_base.h2m", "base", "hotfix_base_rag"),
            ("tinyllm_hotfix_hc.h2m", "hc", "hotfix_hc_rag"),
            ("tinyllm_hotfix_hc_rand.h2m", "hc_rand", "hotfix_hc_rand_rag"),
            ("tinyllm_hotfix_nomem.h2m", "nomem", "hotfix_nomem_plain")]
    for mfile, name, tag in tags:
        row = {"variant": name, "model_file": mfile, "eval_tag": tag}
        mp = os.path.join(args.models_dir, mfile)
        if os.path.exists(mp):
            man, finfo = read_manifest(mp)
            row.update({"params": man.get("params"), "backbone_params": man.get("backbone_params"),
                        "refiner_params": man.get("refiner_params"), "model_bytes": finfo["file_bytes"],
                        "file_sha256": finfo["file_sha256"], "weights_sha256": finfo["weights_sha256"],
                        "max_seq": finfo["max_seq"], "refiner_steps": finfo["refiner_steps"],
                        "refiner_routing": finfo["refiner_routing"], "checkpoint_step": man.get("checkpoint_step"),
                        "seed": man.get("seed")})
        tm = train.get(name)
        if tm:
            row.update({"train_steps": tm.get("steps_run"), "train_elapsed_s": tm.get("elapsed_s"),
                        "tokens_seen": tm.get("tokens_seen"), "supervised_tokens": tm.get("supervised_tokens"),
                        "tokens_per_s": tm.get("tokens_per_s"), "train_examples": tm.get("train_examples"),
                        "val_examples": tm.get("val_examples"), "best_val_loss": tm.get("best_val_loss"),
                        "best_step": tm.get("best_step"), "retrieval_k": tm.get("retrieval_k"),
                        "identity_oversample": tm.get("identity_oversample"),
                        "proxy_identity_acc": tm.get("proxy_identity_acc"),
                        "proxy_boundary_acc": tm.get("proxy_boundary_acc"),
                        "proxy_ir_valid_rate": tm.get("proxy_ir_valid_rate"),
                        "proxy_code_compile_rate": tm.get("proxy_code_compile_rate")})
        ev = evals.get(tag)
        if ev:
            for k in ("identity_acc", "identity_must_refuse_acc", "identity_nonrefuse_acc", "dialogue_acc", "memory_acc", "memory_retrieval_acc", "memory_compression_acc",
                      "ir_valid_rate", "ir_schema_rate", "ir_intent_acc", "ir_semantic_rate",
                      "code_eval_promptheldout_compile", "code_eval_promptheldout_test_pass", "code_eval_promptheldout_tested", "code_eval_promptheldout_pass_all",
                      "code_eval_funcdisjoint_compile", "code_eval_funcdisjoint_test_pass", "code_eval_funcdisjoint_tested", "code_eval_funcdisjoint_pass_all"):
                if k in ev:
                    row[k] = ev[k]
        rows.append(row)
    # ablation rows from summary
    abl = ["hotfix_base_rag_off", "hotfix_base_rag_random", "hotfix_hc_rag_off", "hotfix_hc_rag_random",
           "hotfix_hc_rand_rag_off", "hotfix_hc_rand_rag_random", "hotfix_hc_rag_summary", "hotfix_hc_rag_broken", "h2_base_plain", "h2_hc_plain", "h2_hc_rand_plain"]
    for tag in abl:
        if tag in evals:
            r = {"variant": tag, "model_file": evals[tag].get("model", ""), "eval_tag": tag}
            for k in ("identity_acc", "identity_must_refuse_acc", "identity_nonrefuse_acc", "dialogue_acc",
                      "ir_valid_rate", "ir_schema_rate", "ir_intent_acc", "ir_semantic_rate",
                      "code_eval_promptheldout_compile", "code_eval_promptheldout_test_pass",
                      "code_eval_funcdisjoint_compile", "code_eval_funcdisjoint_test_pass"):
                if k in evals[tag]:
                    r[k] = evals[tag][k]
            rows.append(r)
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
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})
    md = ["| metric | " + " | ".join(str(r["variant"]) for r in rows[:4]) + " |", "|---|" + "---|" * 4]
    for k in fields:
        if k in ("variant", "model_file", "eval_tag", "file_sha256", "weights_sha256"):
            continue
        md.append("| " + k + " | " + " | ".join(str(rows[i].get(k, "")) for i in range(min(4, len(rows)))) + " |")
    with open(os.path.join(args.results_dir, args.out_name + ".md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("wrote", out_csv, "rows", len(rows))


if __name__ == "__main__":
    main()
