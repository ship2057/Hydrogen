#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""RAG-aware inference CLI for H2-hotfix .h2m models.

  python infer_rag.py --model M.h2m --in tasks.jsonl --out preds.jsonl --max-new 128 --greedy \
      [--rag on|off|random] [--rag-cache hits.jsonl | --rag-index train.h2mi --h2mem bin] \
      [--context-hits 3] [--context-chars 600] [--save-augmented aug.jsonl]

--rag off   : plain prompt (h2cli -no-mem-context behaviour).
--rag on    : build Go-compatible prompt Context:\\n[1] ...\\n\\nQuestion: <prompt>\\nAnswer:
              from cached hits (row['hits'] / --rag-cache) or h2mem batch query on --rag-index.
--rag random: same but each row uses another row's hits (random_retrieval ablation, seed).
Output JSONL: {id, response, new_tokens, latency_ms} (+ augmented_prompt when --save-augmented).
"""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from infer_ref import load_model, generate_texts, parse_stop_strings
import rag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--greedy", action="store_true", default=True)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--rag", choices=["on", "off", "random"], default="off")
    ap.add_argument("--rag-cache", default="", help="JSONL rows with {id, hits} (or rows containing hits)")
    ap.add_argument("--rag-index", default="", help=".h2mi index; queried with h2mem if no cache")
    ap.add_argument("--h2mem", default=rag.DEFAULT_H2MEM)
    ap.add_argument("--context-hits", type=int, default=3)
    ap.add_argument("--context-chars", type=int, default=600)
    ap.add_argument("--save-augmented", default="")
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--no-repeat-ngram", type=int, default=0)
    ap.add_argument("--stop-strings", default="")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    manifest, tok, model = load_model(args.model, device=args.device)
    rows = []
    with open(args.inp, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
                if args.limit and len(rows) >= args.limit:
                    break
    K, C = args.context_hits, args.context_chars
    hits_list = None
    if args.rag in ("on", "random"):
        if args.rag_cache:
            cache = {}
            with open(args.rag_cache, "r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    line = line.strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    if r.get("id") is not None:
                        cache[str(r["id"])] = r.get("hits") or []
                    cache["__idx__%d" % i] = r.get("hits") or []
        else:
            cache = None
        if all(isinstance(r.get("hits"), list) and r.get("hits") for r in rows) and not args.rag_cache:
            hits_list = [r["hits"] for r in rows]
        elif cache is not None:
            hits_list = [cache.get(str(r.get("id")), []) for r in rows]
        elif args.rag_index:
            res = rag.query_batch(args.rag_index, [("q%d" % i, r.get("prompt", "")) for i, r in enumerate(rows)],
                                  topk=K, mode="auto", h2mem=args.h2mem)
            hits_list = [res.get("q%d" % i, []) for i in range(len(rows))]
        else:
            hits_list = [r.get("hits") or [] for r in rows]
        if args.rag == "random":
            tmp = [{"task": r.get("task", ""), "hits": hits_list[i]} for i, r in enumerate(rows)]
            sh = rag.randomize_hits(tmp, seed=args.seed)
            hits_list = sh
        if not hits_list or all(not h for h in hits_list):
            print("[warn] no hits available for RAG; prompts will be plain", flush=True)
    prompts = []
    for i, r in enumerate(rows):
        q = r.get("prompt", "")
        if args.rag in ("on", "random"):
            prompts.append(rag.build_aug_prompt(q, hits_list[i], K, C))
        else:
            prompts.append(q)
    t0 = time.time()
    texts, counts, dt = generate_texts(model, tok, prompts, max_new=args.max_new, batch_size=args.batch_size,
                                       greedy=True, temperature=args.temperature, top_k=args.top_k, seed=args.seed,
                                       repetition_penalty=args.repetition_penalty, no_repeat_ngram_size=args.no_repeat_ngram,
                                       stop_strings=parse_stop_strings(args.stop_strings))
    per = dt / max(1, len(rows))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r, text, cnt, pr in zip(rows, texts, counts, prompts):
            f.write(json.dumps({"id": r.get("id"), "response": text, "new_tokens": cnt,
                                "latency_ms": round(per * 1000, 2)}, ensure_ascii=False) + "\n")
    if args.save_augmented:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_augmented)), exist_ok=True)
        with open(args.save_augmented, "w", encoding="utf-8") as f:
            for r, pr, hits in zip(rows, prompts, hits_list if hits_list is not None else [None] * len(rows)):
                o = dict(r)
                o["original_prompt"] = r.get("prompt", "")
                o["prompt"] = pr
                if hits is not None:
                    o["rag_hits"] = hits[:K]
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(json.dumps({"model": args.model, "variant": manifest.get("variant"), "params": manifest.get("params"),
                      "rag": args.rag, "k": K, "chars": C, "n": len(rows), "elapsed_s": round(dt, 2),
                      "repetition_penalty": args.repetition_penalty, "no_repeat_ngram": args.no_repeat_ngram,
                      "stop_strings": parse_stop_strings(args.stop_strings),
                      "avg_new_tokens": round(sum(counts) / max(1, len(counts)), 1), "out": args.out}, ensure_ascii=False))


if __name__ == "__main__":
    main()
