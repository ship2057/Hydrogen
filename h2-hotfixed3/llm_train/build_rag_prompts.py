#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Emit prebuilt RAG prompt JSONL files (for eval-agent/android parity) from data_raw/eval rows.

  python build_rag_prompts.py --data-dir llm_train/data_raw --out-dir ../results/llm/rag_eval_prompts \
      --tasks identity,dialogue,ir,code --k-identity 3 --c-identity 600 --k-ir 2 --c-ir 500 --k-code 2 --c-code 500
For each eval file writes <name>_plain.jsonl (rag off), <name>_rag.jsonl (RAG on, per-task K/C),
<name>_rag_random.jsonl (random_retrieval seed 20261219). Rows keep all original fields + original_prompt + prompt.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(HERE, "data_raw"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "..", "results", "llm", "rag_eval_prompts"))
    ap.add_argument("--eval-dir", default="")
    ap.add_argument("--files", default="identity_eval.jsonl,dialogue_eval.jsonl,ir_eval.jsonl,memory_eval.jsonl,code_eval_promptheldout.jsonl,code_eval_funcdisjoint.jsonl,code_promptheldout.jsonl,code_funcdisjoint.jsonl")
    ap.add_argument("--k-identity", type=int, default=3)
    ap.add_argument("--c-identity", type=int, default=600)
    ap.add_argument("--k-ir", type=int, default=3)
    ap.add_argument("--c-ir", type=int, default=600)
    ap.add_argument("--k-code", type=int, default=3)
    ap.add_argument("--c-code", type=int, default=600)
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args()
    ed = args.eval_dir or os.path.join(args.data_dir, "eval")
    os.makedirs(args.out_dir, exist_ok=True)
    manifest = {}
    for fn in args.files.split(","):
        fn = fn.strip()
        p = os.path.join(ed, fn)
        if not os.path.exists(p):
            continue
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        if fn.startswith("identity") or fn.startswith("dialogue"):
            k, c = args.k_identity, args.c_identity
        elif fn.startswith("ir"):
            k, c = args.k_ir, args.c_ir
        elif fn.startswith("memory"):
            k, c = args.k_identity, args.c_identity
        else:
            k, c = args.k_code, args.c_code
        base = fn[:-6] if fn.endswith(".jsonl") else fn
        rand_hits = rag.randomize_hits(rows, seed=args.seed) if any(r.get("hits") for r in rows) else None
        outs = {"plain": [], "rag": [], "rag_random": []}
        for i, r in enumerate(rows):
            plain = r.get("prompt", "")
            hits = r.get("hits") or []
            ragp = rag.build_aug_prompt(plain, hits, k, c)
            bl = dict(r)
            bl["original_prompt"] = plain
            bl["prompt"] = plain
            outs["plain"].append(bl)
            br = dict(r)
            br["original_prompt"] = plain
            br["prompt"] = ragp
            br["rag_hits"] = hits[:k]
            outs["rag"].append(br)
            bq = dict(r)
            bq["original_prompt"] = plain
            bq["prompt"] = rag.build_aug_prompt(plain, rand_hits[i] if rand_hits else [], k, c)
            bq["rag_hits"] = (rand_hits[i] if rand_hits else [])[:k]
            outs["rag_random"].append(bq)
        for suffix, rs in outs.items():
            op = os.path.join(args.out_dir, base + "_" + suffix + ".jsonl")
            with open(op, "w", encoding="utf-8") as f:
                for r in rs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        manifest[fn] = {"n": len(rows), "k": k, "chars": c, "base": base}
        print(fn, "n", len(rows), "k", k, "chars", c, flush=True)
    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"files": manifest, "seed": args.seed, "template": rag.DEFAULT_TEMPLATE}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
