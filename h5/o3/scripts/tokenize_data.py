#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tokenize H5-O v3 train/val JSONL with the new byte-BPE tokenizer into compact arrays.

Outputs (data/tokenized/): train_ids.npy (uint16, concatenated [BOS]+prompt+response+[EOS]),
train_offsets.npy (int64 N+1), train_prompt_lens.npy (uint16 N, includes BOS), likewise val_*.
Rows longer than max_seq are dropped and counted. Parallel across CPU cores.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from tokenizer import ByteBPE, BOS_ID, EOS_ID

_TOK = None


def _init(tok_path):
    global _TOK
    _TOK = ByteBPE.load(tok_path)


def _work(chunk):
    flat = []
    lens = []
    plens = []
    dropped = 0
    for line in chunk:
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        p_ids = _TOK.encode_ids(r.get("prompt", ""))
        r_ids = _TOK.encode_ids(r.get("response", ""))
        full = [BOS_ID] + p_ids + r_ids + [EOS_ID]
        if len(full) > 1024 or not r_ids:
            dropped += 1
            continue
        flat.extend(full)
        lens.append(len(full))
        plens.append(1 + len(p_ids))
    return (np.asarray(flat, dtype=np.uint16), np.asarray(lens, dtype=np.int64),
            np.asarray(plens, dtype=np.uint16), dropped)


def tokenize_file(path, tok_path, out_prefix, workers=8, chunk_lines=4000, max_rows=0):
    t0 = time.time()
    chunks = []
    cur = []
    n_rows = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            cur.append(line)
            if len(cur) >= chunk_lines:
                chunks.append(cur)
                cur = []
                n_rows += chunk_lines
                if max_rows and n_rows >= max_rows:
                    break
        if cur:
            chunks.append(cur)
    parts = []
    dropped = 0
    with Pool(workers, initializer=_init, initargs=(tok_path,)) as pool:
        for pi, (flat, lens, plens, dr) in enumerate(pool.imap(_work, chunks, chunksize=1)):
            parts.append((flat, lens, plens))
            dropped += dr
            if (pi + 1) % 20 == 0:
                print("[tok] %s chunk %d/%d %.1fs" % (out_prefix, pi + 1, len(chunks), time.time() - t0), flush=True)
    flat_all = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0, dtype=np.uint16)
    lens_all = np.concatenate([p[1] for p in parts]) if parts else np.zeros(0, dtype=np.int64)
    plens_all = np.concatenate([p[2] for p in parts]) if parts else np.zeros(0, dtype=np.uint16)
    offsets = np.zeros(len(lens_all) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lens_all)
    assert int(offsets[-1]) == len(flat_all)
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    np.save(out_prefix + "_ids.npy", flat_all)
    np.save(out_prefix + "_offsets.npy", offsets)
    np.save(out_prefix + "_prompt_lens.npy", plens_all)
    info = {"path": path, "rows": int(len(lens_all)), "dropped": int(dropped), "tokens": int(len(flat_all)),
            "avg_tokens": round(float(len(flat_all)) / max(1, len(lens_all)), 2),
            "avg_prompt_tokens": round(float(plens_all.mean()), 2) if len(plens_all) else 0.0,
            "max_len": int(lens_all.max()) if len(lens_all) else 0, "elapsed_s": round(time.time() - t0, 1)}
    print("[tok] %s %s" % (out_prefix, json.dumps(info, ensure_ascii=False)), flush=True)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "data", "tokenizer_v3.json"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "data", "tokenized"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    stats = {}
    if not args.skip_train:
        stats["train"] = tokenize_file(os.path.join(args.data_dir, "train.jsonl"), args.tokenizer,
                                       os.path.join(args.out_dir, "train"), workers=args.workers)
    stats["val"] = tokenize_file(os.path.join(args.data_dir, "val.jsonl"), args.tokenizer,
                                 os.path.join(args.out_dir, "val"), workers=args.workers)
    with open(os.path.join(args.out_dir, "tokenize_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
