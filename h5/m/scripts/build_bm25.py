#!/usr/bin/env python3
"""H5-M BM25 index builder (clean-room, numpy required: /ship-ai/venv/bin/python).

Reads corpus/chunks.jsonl.gz and writes index/:
  vocab.json          list of terms, index == term_id
  term_offsets.npy    int64[V+1] postings offsets
  doc_ids.npy         int32[P]   chunk ids (sorted per term)
  term_freqs.npy      uint16[P]  term freq in chunk
  doc_len.npy         int32[N]   chunk token lengths
  idf.npy             float32[V] BM25 idf
  bm25_meta.json      N,V,P,avgdl,k1,b, tokenizer, build time, sizes
  doc_meta.jsonl      compact per-chunk metadata (no text) for fast API loading
"""
from __future__ import annotations

import gzip
import json
import os
import sys
import time
from array import array

import numpy as np

from h5m_tokenize import tokenize, TOK_VERSION

ROOT = "/ship-ai/Hydrogen/h5/m"
K1 = 1.5
B = 0.75


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    t0 = time.time()
    corpus_dir = ROOT + "/corpus"
    out_dir = ROOT + "/index"
    os.makedirs(out_dir, exist_ok=True)

    chunks = []
    with gzip.open(corpus_dir + "/chunks.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            chunks.append(rec)
    N = len(chunks)
    log("loaded chunks", N)

    vocab = {}
    tids = array("I")
    dids = array("I")
    tfs = array("H")
    doc_len = np.zeros(N, dtype=np.int32)
    doc_source = []
    doc_type = []
    meta_lines = []

    for d, rec in enumerate(chunks):
        text = rec["text"]
        toks = tokenize(text)
        doc_len[d] = len(toks)
        counts = {}
        vget = vocab.get
        for t in toks:
            tid = vget(t)
            if tid is None:
                tid = len(vocab)
                vocab[t] = tid
            counts[tid] = counts.get(tid, 0) + 1
        for tid, tf in counts.items():
            tids.append(tid)
            dids.append(d)
            tfs.append(tf if tf < 65535 else 65535)
        doc_source.append(rec["source"])
        doc_type.append(rec["type"])
        m = {"id": rec["id"], "source": rec["source"], "type": rec["type"],
             "path": rec["path"], "lang": rec["lang"],
             "start_line": rec["start_line"], "end_line": rec["end_line"],
             "symbol": rec.get("symbol"), "kind": rec.get("kind"),
             "n_tokens": int(doc_len[d]), "chars": len(text)}
        for k in ("book", "page", "title", "row_id", "task", "split"):
            if k in rec and rec[k] is not None:
                m[k] = rec[k]
        meta_lines.append(m)
        if (d + 1) % 20000 == 0:
            log("tokenized", d + 1, "/", N, "postings", len(tids), "vocab", len(vocab))

    V = len(vocab)
    P = len(tids)
    log("tokenization done: V", V, "P", P, "tokens", int(doc_len.sum()), "elapsed", round(time.time() - t0, 1))

    terms = np.frombuffer(tids, dtype=np.uint32).astype(np.int64, copy=False)
    docs = np.frombuffer(dids, dtype=np.uint32).astype(np.int32, copy=False)
    freqs = np.frombuffer(tfs, dtype=np.uint16)
    del tids, dids, tfs

    log("sorting postings ...")
    order = np.lexsort((docs, terms))
    st = terms[order]
    sd = docs[order]
    sf = freqs[order]
    del terms, docs, freqs, order

    counts = np.bincount(st, minlength=V).astype(np.int64)
    term_offsets = np.zeros(V + 1, dtype=np.int64)
    np.cumsum(counts, out=term_offsets[1:])
    assert int(term_offsets[-1]) == P
    df = counts.astype(np.float64)
    idf = np.log(1.0 + (N - df + 0.5) / (df + 0.5)).astype(np.float32)
    avgdl = float(doc_len.sum()) / max(1, N)

    np.save(out_dir + "/term_offsets.npy", term_offsets)
    np.save(out_dir + "/doc_ids.npy", sd.astype(np.int32))
    np.save(out_dir + "/term_freqs.npy", sf.astype(np.uint16))
    np.save(out_dir + "/doc_len.npy", doc_len)
    np.save(out_dir + "/idf.npy", idf)
    terms_sorted = [None] * V
    for t, i in vocab.items():
        terms_sorted[i] = t
    json.dump(terms_sorted, open(out_dir + "/vocab.json", "w", encoding="utf-8"), ensure_ascii=False)
    with open(out_dir + "/doc_meta.jsonl", "w", encoding="utf-8") as f:
        for m in meta_lines:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    meta = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "tokenizer": TOK_VERSION,
        "N_chunks": N, "V_terms": V, "P_postings": P,
        "total_tokens": int(doc_len.sum()),
        "avgdl": avgdl, "min_dl": int(doc_len.min()), "max_dl": int(doc_len.max()),
        "k1": K1, "b": B,
        "idf_formula": "ln(1 + (N - df + 0.5) / (df + 0.5))",
        "score_formula": "idf * tf*(k1+1) / (tf + k1*(1 - b + b*dl/avgdl))",
        "model": "BM25 okapi (Lucene-style non-negative idf)",
        "build_seconds": round(time.time() - t0, 1),
    }
    sizes = {}
    for fn in sorted(os.listdir(out_dir)):
        sizes[fn] = os.path.getsize(os.path.join(out_dir, fn))
    meta["files_bytes"] = sizes
    meta["index_bytes"] = sum(sizes.values())
    json.dump(meta, open(out_dir + "/bm25_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    log("DONE N", N, "V", V, "P", P, "index_MB", round(meta["index_bytes"] / 1048576, 1),
        "elapsed_s", round(time.time() - t0, 1))
    print(json.dumps({k: meta[k] for k in ("N_chunks", "V_terms", "P_postings", "total_tokens",
                                           "avgdl", "index_bytes", "build_seconds")}, indent=2))


if __name__ == "__main__":
    main()
