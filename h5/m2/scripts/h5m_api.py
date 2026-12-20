#!/usr/bin/env python3
"""H5-M v2 retrieval API (clean-room memory layer; candidates/evidence only, no answer generation).

Usage as a library:
    from h5m_api import H5Memory
    mem = H5Memory("/ship-ai/Hydrogen/h5/m2")
    res = mem.search("ggml_backend_init", k=10, mode="hybrid")

v2 differences vs v1:
  - lazy text store: corpus/text_store.dat + byte offsets; only top-k text is read;
    metadata comes from corpus/meta_store.jsonl by byte offset (no full-corpus load);
  - source/type filters use uint8 arrays; symbol inventory lives in index/symbols.sqlite;
  - corpus is filtered: identity/refusal/IR-JSON prompts are excluded at build time.

Modes:
    bm25    BM25 Okapi over chunks (default for natural-language queries)
    symbol  symbol-index lookup (exact name then substring), ranked with BM25 as tiebreak
    hybrid  BM25 + exact symbol-definition boost (uses the AST/symbol index)
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time

import numpy as np

from h5m_tokenize import tokenize
from h5m_filter import scan_text_forbidden

DEFAULT_ROOT = os.environ.get("H5M2_ROOT", "/ship-ai/Hydrogen/h5/m2")
_ASCII_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_SYM_COLS = "name,qualname,kind,lang,path,start_line,end_line,chunk_id,ast,signature,doc,args"


class H5Memory:
    def __init__(self, root=DEFAULT_ROOT, load_symbols=True):
        self.root = root
        t0 = time.time()
        idx = os.path.join(root, "index")
        cor = os.path.join(root, "corpus")
        self.meta = json.load(open(os.path.join(idx, "bm25_meta.json"), encoding="utf-8"))
        self.k1 = float(self.meta["k1"])
        self.b = float(self.meta["b"])
        self.avgdl = float(self.meta["avgdl"])
        self.N = int(self.meta["N_chunks"])
        self._vocab_list = json.load(open(os.path.join(idx, "vocab.json"), encoding="utf-8"))
        self.vocab = {t: i for i, t in enumerate(self._vocab_list)}
        self.term_offsets = np.load(os.path.join(idx, "term_offsets.npy"))
        self.doc_ids = np.load(os.path.join(idx, "doc_ids.npy"), mmap_mode="r")
        self.term_freqs = np.load(os.path.join(idx, "term_freqs.npy"), mmap_mode="r")
        self.doc_len = np.load(os.path.join(idx, "doc_len.npy"))
        self.idf = np.load(os.path.join(idx, "idf.npy"))
        self.doc_source = np.load(os.path.join(idx, "doc_source.npy"))
        self.doc_type = np.load(os.path.join(idx, "doc_type.npy"))
        self.text_offsets = np.load(os.path.join(idx, "text_offsets.npy"))
        self.meta_offsets = np.load(os.path.join(idx, "meta_offsets.npy"))
        sj = json.load(open(os.path.join(cor, "sources.json"), encoding="utf-8"))
        self.sources = list(sj["sources"])
        self.types = list(sj["types"])
        self._source_code = {s: i for i, s in enumerate(self.sources)}
        self._type_code = {t: i for i, t in enumerate(self.types)}
        self._text_fd = os.open(os.path.join(cor, "text_store.dat"), os.O_RDONLY)
        self._meta_fd = os.open(os.path.join(cor, "meta_store.jsonl"), os.O_RDONLY)
        self._mask_cache = {}
        self._sym_lock = threading.Lock()
        self._sym_con = None
        self.n_symbols = 0
        if load_symbols:
            sp = os.path.join(idx, "symbols.sqlite")
            if os.path.exists(sp):
                self._sym_con = sqlite3.connect("file:" + sp + "?mode=ro", uri=True,
                                                check_same_thread=False)
                self._sym_con.row_factory = sqlite3.Row
                try:
                    self.n_symbols = int(self._sym_con.execute("SELECT COUNT(*) FROM symbols").fetchone()[0])
                except Exception:
                    self.n_symbols = 0
        self.chunks = None  # not preloaded in v2; see get_chunk()/iter_chunk_ids()
        self.load_seconds = round(time.time() - t0, 3)

    # ---------------- lazy store ----------------
    def _read_text(self, cid, max_chars=None):
        a = int(self.text_offsets[cid]); e = int(self.text_offsets[cid + 1])
        n = e - a
        if max_chars is not None:
            n = min(n, max_chars * 4 + 16)
        raw = os.pread(self._text_fd, n, a)
        s = raw.decode("utf-8", errors="ignore" if max_chars is not None else "replace")
        return s[:max_chars] if max_chars is not None else s

    def _read_meta(self, cid):
        a = int(self.meta_offsets[cid]); e = int(self.meta_offsets[cid + 1])
        return json.loads(os.pread(self._meta_fd, e - a, a).decode("utf-8"))

    def get_chunk(self, chunk_id):
        cid = int(chunk_id)
        if cid < 0 or cid >= self.N:
            return None
        c = self._read_meta(cid)
        c["text"] = self._read_text(cid)
        return c

    def iter_chunk_ids(self, source=None, dtype=None):
        mask = np.ones(self.N, dtype=bool)
        if source:
            mask &= (self.doc_source == self._source_code.get(source, 255))
        if dtype:
            mask &= (self.doc_type == self._type_code.get(dtype, 255))
        return np.nonzero(mask)[0]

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

    def _filter_mask(self, source=None, sources=None, dtype=None):
        mask = np.ones(self.N, dtype=bool)
        if source:
            key = ("source", source)
            if key not in self._mask_cache:
                self._mask_cache[key] = (self.doc_source == self._source_code.get(source, 255))
            mask &= self._mask_cache[key]
        if sources:
            key = ("sources", tuple(sources))
            if key not in self._mask_cache:
                codes = [self._source_code[s] for s in sources if s in self._source_code]
                self._mask_cache[key] = np.isin(self.doc_source, codes) if codes else np.zeros(self.N, dtype=bool)
            mask &= self._mask_cache[key]
        if dtype:
            key = ("type", dtype)
            if key not in self._mask_cache:
                self._mask_cache[key] = (self.doc_type == self._type_code.get(dtype, 255))
            mask &= self._mask_cache[key]
        return mask

    def _apply_filter(self, scores, source=None, sources=None, dtype=None):
        if not source and not sources and not dtype:
            return scores
        mask = self._filter_mask(source, sources, dtype)
        out = np.zeros_like(scores)
        out[mask] = scores[mask]
        return out

    # ---------------- symbols (SQLite) ----------------
    def _sym_query(self, where, params, limit):
        if self._sym_con is None:
            return []
        sql = f"SELECT {_SYM_COLS} FROM symbols {where} LIMIT ?"
        with self._sym_lock:
            rows = self._sym_con.execute(sql, tuple(params) + (int(limit),)).fetchall()
        return [dict(r) for r in rows]

    def _symbol_candidates(self, query):
        keys = []
        q = query.strip().lower()
        if q:
            keys.append(q)
        for m in _ASCII_IDENT.finditer(query):
            w = m.group(0).lower()
            if w != q and len(w) >= 6 and ("_" in w or len(w) >= 10) and w not in keys:
                keys.append(w)
        out = []
        seen = set()
        for key in keys:
            for s in self._sym_query("WHERE name_lower = ?", (key,), 200):
                k = (s["path"], s["start_line"], s["name"])
                if k not in seen:
                    seen.add(k)
                    out.append(s)
        return out

    def symbol_lookup(self, name, limit=20):
        """Exact (case-insensitive) name matches; substring fallback only if none."""
        q = name.strip().lower()
        if not q or self._sym_con is None:
            return []
        exact = self._sym_query("WHERE name_lower = ? ORDER BY id", (q,), limit)
        if exact:
            return exact
        rows = self._sym_query("WHERE instr(name_lower, ?) > 0 ORDER BY id", (q,), limit * 4)
        out = []
        seen = set()
        for s in rows:
            nm = s["name"].lower()
            if q in nm or (len(nm) >= 6 and nm in q):
                k = (s["path"], s["start_line"])
                if k not in seen:
                    seen.add(k)
                    out.append(s)
            if len(out) >= limit:
                break
        return out

    def symbol_count_by(self, col):
        if self._sym_con is None or col not in ("kind", "lang", "ast"):
            return {}
        with self._sym_lock:
            rows = self._sym_con.execute(f"SELECT {col}, COUNT(*) FROM symbols GROUP BY {col}").fetchall()
        return {str(r[0]): int(r[1]) for r in rows}

    # ---------------- search ----------------
    def _format(self, idx, score, bm25, symbol_hit, return_text, snippet=True):
        cid = int(idx)
        c = self._read_meta(cid)
        res = {
            "chunk_id": cid, "score": round(float(score), 6),
            "bm25_score": round(float(bm25), 6), "symbol_hit": bool(symbol_hit),
            "source": c["source"], "type": c["type"], "path": c["path"], "lang": c.get("lang"),
            "start_line": c["start_line"], "end_line": c["end_line"],
            "symbol": c.get("symbol"), "kind": c.get("kind"),
            "n_tokens": int(self.doc_len[cid]),
        }
        for k in ("book", "page", "title", "row_id", "task", "split"):
            if c.get(k) is not None:
                res[k] = c[k]
        if return_text:
            res["text"] = self._read_text(cid)
        elif snippet:
            res["snippet"] = self._read_text(cid, 360).replace("\n", " ")
        return res

    def search(self, query, k=10, mode="bm25", source=None, sources=None, dtype=None,
               return_text=True, snippet=True):
        """Return a ranked candidate list (evidence only; no answer generation)."""
        k = max(1, min(int(k), 200))
        t0 = time.perf_counter()
        scores, qids = self.bm25_scores(query)
        scores = self._apply_filter(scores, source, sources, dtype)
        bm25 = scores.astype(np.float64)
        allowed = None
        if source or sources or dtype:
            allowed = self._filter_mask(source, sources, dtype)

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
                res = self._format(cid, sc, bm25[cid], True, return_text, snippet)
                res["symbol_def"] = [{"name": x["name"], "qualname": x["qualname"], "kind": x["kind"],
                                      "path": x["path"], "start_line": x["start_line"],
                                      "end_line": x["end_line"]}
                                     for x in syms if x.get("chunk_id") == cid][:3]
                out.append(res)
            for i, r in enumerate(out, 1):
                r["rank"] = i
            return {"query": query, "mode": mode, "k": k,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
                    "n_terms": len(qids), "candidates": out}

        maxb = float(bm25.max()) if self.N else 0.0
        if mode == "hybrid":
            final = bm25 / maxb if maxb > 0 else np.zeros_like(bm25)
        else:
            final = bm25.copy()
        symbol_hit_ids = set()
        if mode == "hybrid":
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
                             int(idx) in symbol_hit_ids, return_text, snippet)
            r["rank"] = rank
            out.append(r)
        return {"query": query, "mode": mode, "k": k,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
                "n_terms": len(qids), "candidates": out}

    def stats(self):
        out = {"root": self.root, "bm25": self.meta, "load_seconds": self.load_seconds,
               "n_symbols": self.n_symbols,
               "n_chunks": self.N, "n_terms": len(self.vocab),
               "sources": self.sources, "types": self.types,
               "lazy_store": True}
        for fn in ("corpus/manifest.json", "corpus/filter_report.json", "results/eval_results.json"):
            p = os.path.join(self.root, fn)
            if os.path.exists(p):
                try:
                    out[fn] = json.load(open(p, encoding="utf-8"))
                except Exception:
                    pass
        return out

    def close(self):
        for fd in (self._text_fd, self._meta_fd):
            try:
                os.close(fd)
            except OSError:
                pass
        if self._sym_con is not None:
            self._sym_con.close()


if __name__ == "__main__":
    m = H5Memory()
    print(json.dumps({"load_seconds": m.load_seconds, "N": m.N, "V": len(m.vocab),
                      "symbols": m.n_symbols}, indent=2))
    r = m.search("ggml_backend_init", k=5, mode="hybrid", return_text=False)
    print(json.dumps(r, ensure_ascii=False, indent=2)[:3000])