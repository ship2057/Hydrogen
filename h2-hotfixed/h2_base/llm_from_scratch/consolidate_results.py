#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Consolidate final train summaries + eval metrics + .h2m manifests into CSV/MD tables."""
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
                      "weights_sha256": manifest["weights_sha256"], "version": version, "dtype": dtype}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="../results/llm")
    ap.add_argument("--models-dir", default="../models")
    ap.add_argument("--prefix", default="final")
    ap.add_argument("--variants", default="base:baseline,hc:hypercube,hc_rand:break_hypercube")
    args = ap.parse_args()
    spec = [v.split(":") for v in args.variants.split(",")]
    rows = []
    for mname, tag in spec:
        row = {"variant": tag, "model_file": f"tinyllm_{mname}.h2m"}
        h2m_path = os.path.join(args.models_dir, f"tinyllm_{mname}.h2m")
        if os.path.exists(h2m_path):
            man, finfo = read_manifest(h2m_path)
            row.update({
                "params": man.get("params"), "backbone_params": man.get("backbone_params"),
                "refiner_params": man.get("refiner_params"),
                "model_bytes": finfo["file_bytes"], "file_sha256": finfo["file_sha256"],
                "weights_sha256": finfo["weights_sha256"],
                "refiner_steps": man["config"].get("refiner_steps"),
                "refiner_routing": man["config"].get("refiner_routing"),
                "use_refiner": man["config"].get("use_refiner"),
                "checkpoint_step": man.get("checkpoint_step"), "checkpoint_val_loss": man.get("checkpoint_val_loss"),
                "seed": man.get("seed"),
            })
        tsum = os.path.join(args.results_dir, f"train_summary_{args.prefix}_{mname}.json")
        if os.path.exists(tsum):
            with open(tsum) as f:
                ts = json.load(f)
            row.update({
                "train_steps": ts.get("steps"), "train_batch": ts.get("batch_size"),
                "train_lr": ts.get("lr"), "train_elapsed_s": round(ts.get("elapsed_s", 0), 1),
                "tokens_seen": ts.get("tokens_seen"), "supervised_tokens": ts.get("supervised_tokens"),
                "tokens_per_s": round(ts.get("tokens_per_s", 0), 0),
                "train_examples": ts.get("train_examples"), "val_examples": ts.get("val_examples"),
                "best_val_loss": ts.get("best_val_loss"), "best_step": ts.get("best_step"),
                "final_val_loss": ts.get("final_val_loss"),
            })
        evp = os.path.join(args.results_dir, "eval", f"{tag}_metrics.json")
        if os.path.exists(evp):
            with open(evp) as f:
                ev = json.load(f)
            ident = ev.get("identity") or {}
            ir = ev.get("ir") or {}
            code = ev.get("code") or {}
            ce = ev.get("code_eval") or {}
            bs = ev.get("by_source") or {}
            row.update({
                "test_loss": (ev.get("loss") or {}).get("test_loss"),
                "identity_keyfact_acc": ident.get("keyfact_acc"), "identity_exact_acc": ident.get("exact_acc"),
                "ir_valid_json_rate": ir.get("valid_json_rate"), "ir_schema_rate": ir.get("schema_valid_rate"),
                "ir_intent_acc": ir.get("intent_correct_rate"), "ir_args_acc": ir.get("steps_args_correct_rate"),
                "ir_semantic_match_rate": ir.get("semantic_match_rate"), "ir_exact_json_rate": ir.get("exact_json_rate"),
                "code_compile_rate": code.get("compile_rate"), "code_test_pass_rate": code.get("test_pass_rate"),
                "code_tested": code.get("tested"),
                "code_eval_compile_rate": ce.get("compile_rate"), "code_eval_test_pass_rate": ce.get("test_pass_rate"),
                "code_eval_tested": ce.get("tested"),
                "identity_keyfact_teacher": ((bs.get("teacher") or {}).get("identity") or {}).get("keyfact_acc"),
                "ir_intent_teacher": ((bs.get("teacher") or {}).get("ir") or {}).get("intent_correct_rate"),
                "ir_semantic_teacher": ((bs.get("teacher") or {}).get("ir") or {}).get("semantic_match_rate"),
                "ir_valid_teacher": ((bs.get("teacher") or {}).get("ir") or {}).get("valid_json_rate"),
                "eval_elapsed_s": ev.get("elapsed_s"),
            })
        rows.append(row)
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    out_csv = os.path.join(args.results_dir, "results_table.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})
    print("wrote", out_csv)
    # markdown table
    md = ["| metric | " + " | ".join(r["variant"] for r in rows) + " |", "|---|" + "---|" * len(rows)]
    skip = {"variant", "model_file", "file_sha256", "weights_sha256"}
    for k in fields:
        if k in skip:
            continue
        md.append("| " + k + " | " + " | ".join(str(r.get(k, "")) for r in rows) + " |")
    out_md = os.path.join(args.results_dir, "results_table.md")
    with open(out_md, "w") as f:
        f.write("\n".join(md) + "\n")
    print("wrote", out_md)
    print("\n".join(md[:8]))


if __name__ == "__main__":
    main()
