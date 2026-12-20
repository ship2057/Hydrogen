#!/usr/bin/env python3
"""H5-M v2 BM25 index builder (numpy; /ship-ai/venv/bin/python).

Reads the lazy corpus store (text_store.dat + offsets + meta_store.jsonl) and writes:
  index/vocab.json          list of terms, index == term_id
  index/term_offsets.npy    int64[V+1] postings offsets
  index/doc_ids.npy         int32[P]   chunk ids (sorted per term)
  index/term_freqs.npy      uint16[P]  term freq in chunk
  index/doc_len.npy         int32[N]   chunk token lengths
  index/idf.npy             float32[V] BM25 idf
  index/doc_source.npy      uint8[N]
  index/doc_type.npy        uint8[N]
  index/text_offsets.npy    int64[N+1] byte offsets into corpus/text_store.dat
  index/meta_offsets.npy    int64[N+1] byte offsets into corpus/meta_store.jsonl
  index/bm25_meta.json      N,V,P,avgdl,k1,b, tokenizer, build time, sizes
Also updates corpus/manifest.json with token stats.
"""
from __future__ import annotations

import json
import os
import time
from array import array

import numpy as np

from h5m_tokenize import tokenize, TOK_VERSION

ROOT = os.environ.get("H5M2_ROOT", "/ship-ai/Hydrogen/h5/m2")
K1 = 1.5
B = 0.75


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    t0 = time.time()
    corpus_dir = ROOT + "/corpus"
    out_dir = ROOT + "/index"
    os.makedirs(out_dir, exist_ok=True)

    text_offsets = np.fromfile(corpus_dir + "/text_offsets.i64", dtype=np.int64)
    meta_offsets = np.fromfile(corpus_dir + "/meta_offsets.i64", dtype=np.int64)
    N = len(text_offsets) - 1
    assert len(meta_offsets) - 1 == N, (len(meta_offsets) - 1, N)
    src_raw = np.fromfile(corpus_dir + "/doc_source.bin", dtype=np.uint8)
    typ_raw = np.fromfile(corpus_dir + "/doc_type.bin", dtype=np.uint8)
    assert len(src_raw) == N and len(typ_raw) == N
    sjson = json.load(open(corpus_dir + "/sources.json", encoding="utf-8"))
    sources = sjson["sources"]
    log("loaded offsets N=", N)

    vocab = {}
    tids = array("I")
    dids = array("I")
    tfs = array("H")
    doc_len = np.zeros(N, dtype=np.int32)
    tokens_per_source = {s: 0 for s in sources}

    tfile = open(corpus_dir + "/text_store.dat", "rb")
    for d in range(N):
        a = int(text_offsets[d]); e = int(text_offsets[d + 1])
        tfile.seek(a)
        text = tfile.read(e - a).decode("utf-8")
        toks = tokenize(text)
        doc_len[d] = len(toks)
        tokens_per_source[sources[int(src_raw[d])]] += len(toks)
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
        if (d + 1) % 100000 == 0:
            log("tokenized", d + 1, "/", N, "postings", len(tids), "vocab", len(vocab),
                "elapsed", round(time.time() - t0, 1))
    tfile.close()

    V = len(vocab)
    P = len(tids)
    log("tokenization done: V", V, "P", P, "tokens", int(doc_len.sum()),
        "elapsed", round(time.time() - t0, 1))

    terms = np.frombuffer(tids, dtype=np.uint32)
    docs = np.frombuffer(dids, dtype=np.uint32)
    freqs = np.frombuffer(tfs, dtype=np.uint16)
    log("sorting postings ...")
    order = np.lexsort((docs, terms))
    st = terms[order]
    sd = docs[order]
    sf = freqs[order]
    del terms, docs, freqs, order
    del tids, dids, tfs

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
    np.save(out_dir + "/doc_source.npy", src_raw)
    np.save(out_dir + "/doc_type.npy", typ_raw)
    np.save(out_dir + "/text_offsets.npy", text_offsets)
    np.save(out_dir + "/meta_offsets.npy", meta_offsets)
    terms_sorted = [None] * V
    for t, i in vocab.items():
        terms_sorted[i] = t
    json.dump(terms_sorted, open(out_dir + "/vocab.json", "w", encoding="utf-8"), ensure_ascii=False)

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

    # update manifest with token stats
    mp = corpus_dir + "/manifest.json"
    manifest = json.load(open(mp, encoding="utf-8"))
    manifest["tokens"] = int(doc_len.sum())
    manifest["tokens_per_source"] = tokens_per_source
    manifest["avgdl"] = avgdl
    manifest["bm25_index"] = {k: meta[k] for k in ("N_chunks", "V_terms", "P_postings", "total_tokens", "avgdl", "k1", "b", "index_bytes", "build_seconds")}
    json.dump(manifest, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    log("DONE N", N, "V", V, "P", P, "index_MB", round(meta["index_bytes"] / 1048576, 1),
        "elapsed_s", round(time.time() - t0, 1))
    print(json.dumps({k: meta[k] for k in ("N_chunks", "V_terms", "P_postings", "total_tokens",
                                           "avgdl", "index_bytes", "build_seconds")}, indent=2))


if __name__ == "__main__":
    main()