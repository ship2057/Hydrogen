#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Train a new byte-level BPE tokenizer (vocab 4096) from scratch for H5-O v3.

Uses the same deterministic merge rule as tokenizer.py (highest count, then lexicographically
smallest pair), accelerated with a lazy heap. Training text is sampled from the new H5-O v3
synthetic data only (no H3/H4 data or weights).
"""
import argparse
import heapq
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from tokenizer import ByteBPE, BYTE_OFFSET, FIRST_MERGE_ID, pretokenize_for_training, train_bpe


def train_bpe_fast(texts, vocab_size=4096, verbose=True):
    t0 = time.time()
    n_merges = vocab_size - FIRST_MERGE_ID
    word_counts = Counter()
    n_chars = 0
    for text in texts:
        n_chars += len(text)
        for piece in pretokenize_for_training(text):
            raw = piece.encode("utf-8")
            if raw:
                word_counts[tuple(BYTE_OFFSET + b for b in raw)] += 1
    if verbose:
        print("[bpe] %d chars, %d unique pieces, %d tokens, %.1fs" % (n_chars, len(word_counts), sum(word_counts.values()), time.time() - t0), flush=True)
    words = [list(w) for w in word_counts.keys()]
    counts = list(word_counts.values())
    pair_counts = Counter()
    pair_words = defaultdict(set)
    for wi, w in enumerate(words):
        c = counts[wi]
        for i in range(len(w) - 1):
            p = (w[i], w[i + 1])
            pair_counts[p] += c
            pair_words[p].add(wi)
    heap = [(-c, p) for p, c in pair_counts.items()]
    heapq.heapify(heap)
    merges = []
    for mi in range(n_merges):
        best = None
        best_c = -1
        while heap:
            negc, p = heapq.heappop(heap)
            c = pair_counts.get(p, 0)
            if c <= 0 or -negc != c:
                continue
            best, best_c = p, c
            break
        if best is None or best_c <= 0:
            break
        a, b = best
        new_id = FIRST_MERGE_ID + mi
        merges.append([a, b])
        affected = list(pair_words.get(best, ()))
        changed = set()
        for wi in affected:
            w = words[wi]
            if len(w) < 2:
                continue
            c = counts[wi]
            for i in range(len(w) - 1):
                p = (w[i], w[i + 1])
                pair_counts[p] -= c
                if pair_counts[p] <= 0:
                    pair_counts.pop(p, None)
                pair_words[p].discard(wi)
                changed.add(p)
            nw = []
            i = 0
            L = len(w)
            while i < L:
                if i + 1 < L and w[i] == a and w[i + 1] == b:
                    nw.append(new_id)
                    i += 2
                else:
                    nw.append(w[i])
                    i += 1
            words[wi] = nw
            for i in range(len(nw) - 1):
                p = (nw[i], nw[i + 1])
                pair_counts[p] += c
                pair_words[p].add(wi)
                changed.add(p)
        pair_counts.pop(best, None)
        pair_words.pop(best, None)
        for p in changed:
            c = pair_counts.get(p, 0)
            if c > 0:
                heapq.heappush(heap, (-c, p))
        if verbose and (mi + 1) % 500 == 0:
            print("[bpe] merge %d/%d best=%s count=%d vocab=%d %.1fs" % (mi + 1, n_merges, best, best_c, new_id + 1, time.time() - t0), flush=True)
    if verbose:
        print("[bpe] done: %d merges, vocab=%d, %.1fs" % (len(merges), FIRST_MERGE_ID + len(merges), time.time() - t0), flush=True)
    return ByteBPE(merges, vocab_size=FIRST_MERGE_ID + len(merges))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "train.jsonl"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "tokenizer_v3.json"))
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--sample-rows", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--check-naive", type=int, default=0, help="compare first N merges against naive trainer on sample")
    args = ap.parse_args()
    t0 = time.time()
    rng = random.Random(args.seed)
    total = 0
    with open(args.data, "r", encoding="utf-8") as f:
        for _ in f:
            total += 1
    idxs = sorted(rng.sample(range(total), min(args.sample_rows, total)))
    idxs_set = set(idxs)
    texts = []
    with open(args.data, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i in idxs_set:
                r = json.loads(line)
                texts.append(r["prompt"] + "\n" + r["response"])
    print("[tok] sampled %d/%d rows (%.1f MB) in %.1fs" % (len(texts), total, sum(len(t) for t in texts) / 1e6, time.time() - t0), flush=True)
    if args.check_naive:
        toy = texts[:200]
        a = train_bpe_fast(toy, vocab_size=FIRST_MERGE_ID + args.check_naive, verbose=False)
        b = train_bpe(toy, vocab_size=FIRST_MERGE_ID + args.check_naive, verbose=False)
        print("[tok] naive check:", a.merges == b.merges, "first diff:", next((i for i, (x, y) in enumerate(zip(a.merges, b.merges)) if x != y), None), flush=True)
    tok = train_bpe_fast(texts, vocab_size=args.vocab_size, verbose=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tok.save(args.out)
    d = tok.to_dict()
    print(json.dumps({"out": args.out, "vocab_size": d["vocab_size"], "merges": len(d["merges"]), "sample_rows": len(texts),
                      "elapsed_s": round(time.time() - t0, 1)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
