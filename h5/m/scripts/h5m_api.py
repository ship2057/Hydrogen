#!/usr/bin/env python3
"""H5-M retrieval API (clean-room memory layer; candidates/evidence only, no answer generation).

Usage as a library:
    from h5m_api import H5Memory
    mem = H5Memory("/ship-ai/Hydrogen/h5/m")
    res = mem.search("ggml_backend_init", k=10, mode="hybrid")

Index files (all under <root>):
    corpus/chunks.jsonl.gz      chunks with full text (ground-truth corpus)
    corpus/symbols.jsonl.gz     AST/regex code symbol index
    index/vocab.json            term list (term_id == index)
    index/term_offsets.npy     int64[V+1]
    index/doc_ids.npy          int32[P]
    index/term_freqs.npy       uint16[P]
    index/doc_len.npy          int32[N]
    index/idf.npy              float32[V]
    index/bm25_meta.json       model params + sizes

Modes:
    bm25    BM25 Okapi over chunks (default)
    symbol  symbol-index lookup (exact name then substring), ranked with BM25 as tiebreak
    hybrid  BM25 + exact symbol-definition boost (uses the AST/symbol index)
"""
from __future__ import annotations

import gzip
import json
import os
import re
import time

import numpy as np

from h5m_tokenize import tokenize

DEFAULT_ROOT = "/ship-ai/Hydrogen/h5/m"
_ASCII_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class H5Memory:
    def __init__(self, root=DEFAULT_ROOT, load_symbols=True, load_text=True):
        self.root = root
        t0 = time.time()
        self.meta = json.load(open(os.path.join(root, "index", "bm25_meta.json"), encoding="utf-8"))
        self.k1 = float(self.meta["k1"])
        self.b = float(self.meta["b"])
        self.avgdl = float(self.meta["avgdl"])
        self.N = int(self.meta["N_chunks"])
        self._vocab_list = json.load(open(os.path.join(root, "index", "vocab.json"), encoding="utf-8"))
        self.vocab = {t: i for i, t in enumerate(self._vocab_list)}
        self.term_offsets = np.load(os.path.join(root, "index", "term_offsets.npy"))
        self.doc_ids = np.load(os.path.join(root, "index", "doc_ids.npy"), mmap_mode="r")
        self.term_freqs = np.load(os.path.join(root, "index", "term_freqs.npy"), mmap_mode="r")
        self.doc_len = np.load(os.path.join(root, "index", "doc_len.npy"))
        self.idf = np.load(os.path.join(root, "index", "idf.npy"))

        # chunks (metadata + text)
        self.chunks = []
        self.chunk_by_id = {}
        if load_text:
            with gzip.open(os.path.join(root, "corpus", "chunks.jsonl.gz"), "rt", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    self.chunks.append(rec)
                    self.chunk_by_id[rec["id"]] = rec
        else:
            with open(os.path.join(root, "index", "doc_meta.jsonl"), encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    self.chunks.append(rec)
                    self.chunk_by_id[rec["id"]] = rec
        # source/type lookup arrays aligned to chunk id
        self.doc_source = np.array([c["source"] for c in self.chunks], dtype=object)
        self.doc_type = np.array([c["type"] for c in self.chunks], dtype=object)
        self._mask_cache = {}

        # symbol index
        self.symbols = []
        self.symbols_by_name = {}
        self.symbols_by_chunk = {}
        if load_symbols:
            sp = os.path.join(root, "corpus", "symbols.jsonl.gz")
            if os.path.exists(sp):
                with gzip.open(sp, "rt", encoding="utf-8") as f:
                    for line in f:
                        s = json.loads(line)
                        self.symbols.append(s)
                        key = s["name"].lower()
                        self.symbols_by_name.setdefault(key, []).append(s)
                        if s.get("chunk_id") is not None:
                            self.symbols_by_chunk.setdefault(s["chunk_id"], []).append(s)
        self.load_seconds = round(time.time() - t0, 3)

    # ---------------- BM25 ----------------
    def _term_ids(self, query):
        ids = []
        seen = set()
        for t in tokenize(query):
            tid = self.vocab.get(t)
            if tid is not None and tid not in seen:
                seen.add(tid)
                ids.append(tid)
        return ids

    def bm25_scores(self, query):
        ids = self._term_ids(query)
        scores = np.zeros(self.N, dtype=np.float64)
        if not ids:
            return scores, ids
        k1, b, avgdl = self.k1, self.b, self.avgdl
        all_docs = []
        all_vals = []
        for tid in ids:
            a = int(self.term_offsets[tid])
            e = int(self.term_offsets[tid + 1])
            if e <= a:
                continue
            docs = np.asarray(self.doc_ids[a:e], dtype=np.int64)
            tf = np.asarray(self.term_freqs[a:e], dtype=np.float64)
            dl = self.doc_len[docs].astype(np.float64)
            vals = self.idf[tid] * tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * dl / avgdl))
            all_docs.append(docs)
            all_vals.append(vals)
        if all_docs:
            cat_docs = np.concatenate(all_docs)
            cat_vals = np.concatenate(all_vals)
            scores = np.bincount(cat_docs, weights=cat_vals, minlength=self.N)
        return scores, ids

    def _apply_filter(self, scores, source=None, sources=None, dtype=None):
        if not source and not sources and not dtype:
            return scores
        mask = np.zeros(self.N, dtype=bool)
        if source:
            key = ("source", source)
            if key not in self._mask_cache:
                self._mask_cache[key] = (self.doc_source == source)
            mask |= self._mask_cache[key]
        if sources:
            key = ("sources", tuple(sources))
            if key not in self._mask_cache:
                self._mask_cache[key] = np.isin(self.doc_source, list(sources))
            mask |= self._mask_cache[key]
        if dtype:
            key = ("type", dtype)
            if key not in self._mask_cache:
                self._mask_cache[key] = (self.doc_type == dtype)
            mask |= self._mask_cache[key]
        out = np.zeros_like(scores)
        out[mask] = scores[mask]
        return out

    # ---------------- symbols ----------------
    def _symbol_candidates(self, query):
        keys = []
        q = query.strip().lower()
        if q:
            keys.append(q)
        for m in _ASCII_IDENT.finditer(query):
            w = m.group(0).lower()
            # only distinctive identifiers (snake_case or long) trigger the symbol boost
            if w != q and len(w) >= 6 and ("_" in w or len(w) >= 10) and w not in keys:
                keys.append(w)
        out = []
        seen = set()
        for key in keys:
            for s in self.symbols_by_name.get(key, []):
                k = (s["path"], s["start_line"], s["name"])
                if k not in seen:
                    seen.add(k)
                    out.append(s)
        return out

    def symbol_lookup(self, name, limit=20):
        """Exact (case-insensitive) name matches; substring fallback only if none."""
        q = name.strip().lower()
        if not q:
            return []
        exact = self.symbols_by_name.get(q, [])
        if exact:
            out = []
            seen = set()
            for s in exact:
                key = (s["path"], s["start_line"])
                if key not in seen:
                    seen.add(key)
                    out.append(s)
                if len(out) >= limit:
                    break
            return out
        out = []
        seen = set()
        for s in self.symbols:
            nm = s["name"].lower()
            if q in nm or (len(nm) >= 6 and nm in q):
                key = (s["path"], s["start_line"])
                if key not in seen:
                    seen.add(key)
                    out.append(s)
                if len(out) >= limit:
                    break
        return out

    # ---------------- search ----------------
    def _format(self, idx, score, bm25, symbol_hit, return_text):
        c = self.chunks[int(idx)]
        res = {
            "chunk_id": c["id"], "score": round(float(score), 6),
            "bm25_score": round(float(bm25), 6), "symbol_hit": bool(symbol_hit),
            "source": c["source"], "type": c["type"], "path": c["path"], "lang": c.get("lang"),
            "start_line": c["start_line"], "end_line": c["end_line"],
            "symbol": c.get("symbol"), "kind": c.get("kind"),
            "n_tokens": c.get("n_tokens"),
        }
        for k in ("book", "page", "title", "row_id", "task", "split"):
            if c.get(k) is not None:
                res[k] = c[k]
        text = c.get("text")
        if text is not None:
            if return_text:
                res["text"] = text
            else:
                res["snippet"] = text[:360].replace("\n", " ")
        return res

    def search(self, query, k=10, mode="bm25", source=None, sources=None, dtype=None,
               return_text=True):
        """Return a ranked candidate list (evidence only; no answer generation)."""
        k = max(1, min(int(k), 200))
        t0 = time.perf_counter()
        scores, qids = self.bm25_scores(query)
        scores = self._apply_filter(scores, source, sources, dtype)
        bm25 = scores.astype(np.float64)
        allowed = None
        if source or sources or dtype:
            allowed = self._apply_filter(np.ones(self.N, dtype=np.float64), source, sources, dtype) > 0

        if mode == "symbol":
            syms = self.symbol_lookup(query, limit=max(k * 2, 20))
            cand = {}
            for s in syms:
                cid = s.get("chunk_id")
                if cid is None or cid >= self.N:
                    continue
                if allowed is not None and not allowed[cid]:
                    continue
                sc = 2.0 + float(bm25[cid]) + (1.0 if s["name"].lower() == query.strip().lower() else 0.0)
                if cid not in cand or sc > cand[cid][0]:
                    cand[cid] = (sc, True)
            out = []
            for cid, (sc, _) in sorted(cand.items(), key=lambda kv: -kv[1][0])[:k]:
                res = self._format(cid, sc, bm25[cid], True, return_text)
                res["symbol_def"] = [{"name": x["name"], "qualname": x["qualname"], "kind": x["kind"],
                                      "path": x["path"], "start_line": x["start_line"],
                                      "end_line": x["end_line"]}
                                     for x in syms if x.get("chunk_id") == cid][:3]
                out.append(res)
            for i, r in enumerate(out, 1):
                r["rank"] = i
            return {"query": query, "mode": mode, "k": k, "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
                    "candidates": out}

        maxb = float(bm25.max()) if self.N else 0.0
        if mode == "hybrid" and maxb > 0:
            final = bm25 / maxb
        else:
            final = bm25.copy()
        symbol_hit_ids = set()
        if mode == "hybrid" and maxb > 0:
            hits = self._symbol_candidates(query)
            qlow = query.strip().lower()
            for s in hits:
                cid = s.get("chunk_id")
                if cid is None or cid >= self.N:
                    continue
                if allowed is not None and not allowed[cid]:
                    continue
                add = 1.0 if s["name"].lower() == qlow else 0.6
                cid = int(cid)
                if cid not in symbol_hit_ids:
                    symbol_hit_ids.add(cid)
                    final[cid] = final[cid] + add
                else:
                    final[cid] += 0.1
        # top-k
        if k < self.N:
            part = np.argpartition(-final, k - 1)[:k]
            order = part[np.argsort(-final[part])]
        else:
            order = np.argsort(-final)
        out = []
        for rank, idx in enumerate(order, 1):
            if float(final[int(idx)]) <= 0.0:
                continue
            r = self._format(int(idx), float(final[int(idx)]), float(bm25[int(idx)]),
                             int(idx) in symbol_hit_ids, return_text)
            r["rank"] = rank
            out.append(r)
        return {"query": query, "mode": mode, "k": k,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
                "n_terms": len(qids), "candidates": out}

    def get_chunk(self, chunk_id):
        return self.chunk_by_id.get(int(chunk_id))

    def stats(self):
        out = {"root": self.root, "bm25": self.meta, "load_seconds": self.load_seconds,
               "n_chunks_loaded": len(self.chunks), "n_symbols_loaded": len(self.symbols)}
        for fn in ("corpus/manifest.json", "results/eval_results.json"):
            p = os.path.join(self.root, fn)
            if os.path.exists(p):
                try:
                    out[fn] = json.load(open(p, encoding="utf-8"))
                except Exception:
                    pass
        return out


if __name__ == "__main__":
    m = H5Memory()
    print(json.dumps({"load_seconds": m.load_seconds, "N": m.N, "V": len(m.vocab),
                      "symbols": len(m.symbols)}, indent=2))
    r = m.search("ggml_backend_init", k=5, mode="hybrid", return_text=False)
    print(json.dumps(r, ensure_ascii=False, indent=2)[:3000])
