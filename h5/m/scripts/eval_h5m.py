#!/usr/bin/env python3
"""H5-M retrieval evaluation: recall@k, MRR, latency, symbol-index accuracy.

All query suites are derived from the REAL indexed corpus (no invented queries):
  symbol_def   query = a real symbol name; relevant = the chunk holding its definition
  docstring    query = first sentence of a real Python docstring; relevant = defining chunk
  textbook     query = a real sentence from a textbook chunk; relevant = that chunk
               (verbatim snippet self-retrieval sanity check, not semantic QA)
  h3_qa        query = real h3 prompt; relevant = all chunks with that prompt
Queries are sampled with a fixed seed; index is not modified and queries are not
filtered out of the corpus. Results are honest recall@k for the given ground truth.
"""
from __future__ import annotations

import gzip
import json
import os
import random
import re
import statistics
import subprocess
import sys
import time
from collections import Counter

from h5m_api import H5Memory

ROOT = "/ship-ai/Hydrogen/h5/m"
SEED = 20261220
KS = [1, 5, 10, 20, 50]
EVAL_K = 50


def pct(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    i = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[i]


def r3(x):
    return None if x is None else round(float(x), 4)


def run_suite(mem, items, mode, k=EVAL_K):
    rec = {kk: 0 for kk in KS}
    mrr = 0.0
    lats = []
    misses = []
    for it in items:
        t0 = time.perf_counter()
        res = mem.search(it["query"], k=k, mode=mode, return_text=False)
        lats.append((time.perf_counter() - t0) * 1000.0)
        ids = [c["chunk_id"] for c in res["candidates"]]
        rank = None
        for i, cid in enumerate(ids, 1):
            if cid in it["rel"]:
                rank = i
                break
        for kk in KS:
            if rank is not None and rank <= kk:
                rec[kk] += 1
        if rank is not None:
            mrr += 1.0 / rank
        elif len(misses) < 10:
            misses.append({"query": it["query"], "rel": sorted(it["rel"])[:5],
                           "top1": ids[0] if ids else None})
    n = len(items)
    return {
        "n_queries": n, "mode": mode, "k": k,
        "recall@1": r3(rec[1] / n), "recall@5": r3(rec[5] / n), "recall@10": r3(rec[10] / n),
        "recall@20": r3(rec[20] / n), "recall@50": r3(rec[50] / n),
        "mrr": r3(mrr / n),
        "latency_ms": {"mean": r3(statistics.mean(lats)), "p50": r3(pct(lats, 50)),
                       "p95": r3(pct(lats, 95)), "min": r3(min(lats)), "max": r3(max(lats))},
        "miss_examples": misses[:5],
    }


def main():
    t_start = time.time()
    mem = H5Memory(ROOT)
    rng = random.Random(SEED)
    chunks = mem.chunks
    by_id = mem.chunk_by_id
    print("loaded", len(chunks), "chunks", len(mem.symbols), "symbols in", mem.load_seconds, "s", flush=True)

    # ---------------- sampling ----------------
    suites = {}

    # 1) symbol_def
    syms = [s for s in mem.symbols if s.get("chunk_id") is not None
            and s["kind"] in ("function", "method", "class", "struct", "enum", "interface", "trait")
            and len(s["name"]) >= 5 and s["chunk_id"] in by_id]
    name_count = Counter(s["name"].lower() for s in syms)
    generic = {"main", "setup", "init", "test", "run", "start", "stop", "update", "render", "process"}
    cand = [s for s in syms if name_count[s["name"].lower()] <= 8 and s["name"].lower() not in generic]
    rng.shuffle(cand)
    sel = []
    used_names = set()
    for s in cand:
        if s["name"].lower() in used_names:
            continue
        used_names.add(s["name"].lower())
        sel.append(s)
        if len(sel) >= 250:
            break
    suites["symbol_def"] = [{"query": s["name"], "rel": {s["chunk_id"]},
                             "expected": {"name": s["name"], "kind": s["kind"], "path": s["path"],
                                          "start_line": s["start_line"], "chunk_id": s["chunk_id"]}}
                            for s in sel]
    print("symbol_def queries:", len(suites["symbol_def"]), flush=True)

    # 2) docstring
    ds = [s for s in mem.symbols if s.get("chunk_id") is not None and s["lang"] == "python"
          and s["ast"] and len(s.get("doc", "")) >= 40 and len(s["name"]) >= 4 and s["chunk_id"] in by_id]
    rng.shuffle(ds)
    items = []
    for s in ds:
        q = re.split(r"(?<=[.!?。！？])\s+", s["doc"].strip())[0].strip()
        q = q[:180]
        if len(q) < 15:
            continue
        items.append({"query": q, "rel": {s["chunk_id"]},
                      "expected": {"name": s["name"], "path": s["path"], "start_line": s["start_line"],
                                   "chunk_id": s["chunk_id"]}})
        if len(items) >= 200:
            break
    suites["docstring"] = items
    print("docstring queries:", len(items), flush=True)

    # 3) textbook sentence self-retrieval
    tb = [c for c in chunks if c["source"] == "textbook_ocr" and len(c["text"]) >= 260]
    rng.shuffle(tb)
    items = []
    for c in tb:
        sents = [x.strip() for x in re.split(r"(?<=[。！？；!?;])", c["text"]) if x.strip()]
        sents = [x for x in sents if 18 <= len(x) <= 140]
        if not sents:
            continue
        q = rng.choice(sents)
        items.append({"query": q, "rel": {c["id"]},
                      "expected": {"book": c.get("book"), "page": c.get("page"), "chunk_id": c["id"]}})
        if len(items) >= 200:
            break
    suites["textbook"] = items
    print("textbook queries:", len(items), flush=True)

    # 4) h3 prompt queries
    h3 = [c for c in chunks if c["source"] == "h3_qa"]
    prompt_map = {}
    for c in h3:
        t = c["text"]
        if t.startswith("Q: "):
            p = t[3:].split("\nA: ")[0].strip()
            prompt_map.setdefault(p, set()).add(c["id"])
    plist = [p for p in prompt_map if len(p) >= 6]
    rng.shuffle(plist)
    items = []
    for p in plist:
        if len(p) > 300:
            continue
        items.append({"query": p, "rel": prompt_map[p], "expected": {"prompt": p}})
        if len(items) >= 200:
            break
    suites["h3_qa"] = items
    print("h3_qa queries:", len(items), flush=True)

    # save eval queries (jsonl)
    os.makedirs(ROOT + "/results", exist_ok=True)
    with open(ROOT + "/results/eval_queries.jsonl", "w", encoding="utf-8") as f:
        for suite, items in suites.items():
            for it in items:
                f.write(json.dumps({"suite": suite, "query": it["query"],
                                    "relevant_chunk_ids": sorted(it["rel"]),
                                    "expected": it.get("expected")}, ensure_ascii=False) + "\n")

    # ---------------- run ----------------
    suite_results = {}
    for suite, items in suites.items():
        modes = ["bm25", "hybrid"] + (["symbol"] if suite == "symbol_def" else [])
        suite_results[suite] = {}
        for mode in modes:
            r = run_suite(mem, items, mode)
            suite_results[suite][mode] = r
            print(f"{suite:11s} {mode:6s} R@1={r['recall@1']} R@5={r['recall@5']} R@10={r['recall@10']} "
                  f"R@50={r['recall@50']} MRR={r['mrr']} lat_p50={r['latency_ms']['p50']}ms", flush=True)

    # ---------------- symbol index lookup eval ----------------
    lsyms = [s for s in mem.symbols if s.get("chunk_id") is not None and len(s["name"]) >= 5]
    rng.shuffle(lsyms)
    lsel = []
    seen = set()
    for s in lsyms:
        key = (s["name"].lower(), s["path"], s["start_line"])
        if key in seen:
            continue
        seen.add(key)
        lsel.append(s)
        if len(lsel) >= 200:
            break
    hit1 = hit5 = 0
    u_hit1 = u_hit5 = u_n = 0
    lats = []
    misses = []
    sym_name_freq = Counter(s["name"].lower() for s in mem.symbols)
    for s in lsel:
        ts = time.perf_counter()
        got = mem.symbol_lookup(s["name"], limit=20)
        lats.append((time.perf_counter() - ts) * 1000.0)
        keys = [(g["path"], g["start_line"], g["name"]) for g in got]
        want = (s["path"], s["start_line"], s["name"])
        is_unique = sym_name_freq[s["name"].lower()] == 1
        if is_unique:
            u_n += 1
        if keys and keys[0] == want:
            hit1 += 1
            if is_unique:
                u_hit1 += 1
        if want in keys[:5]:
            hit5 += 1
            if is_unique:
                u_hit5 += 1
        elif len(misses) < 5:
            misses.append({"name": s["name"], "want": want, "top": keys[:3]})
    symbol_lookup_res = {
        "n_queries": len(lsel), "top1_accuracy": r3(hit1 / len(lsel)),
        "top5_accuracy": r3(hit5 / len(lsel)),
        "unique_name_n": u_n,
        "unique_name_top1_accuracy": r3(u_hit1 / u_n) if u_n else None,
        "unique_name_top5_accuracy": r3(u_hit5 / u_n) if u_n else None,
        "note": "symbol_lookup(name) is file-agnostic; duplicate function names across files (e.g. static helpers) lower raw top1/top5. unique_name_* restricts to names that occur once.",
        "latency_ms": {"mean": r3(statistics.mean(lats)), "p50": r3(pct(lats, 50)),
                       "p95": r3(pct(lats, 95))},
        "miss_examples": misses,
    }
    print("symbol_lookup", json.dumps({k: v for k, v in symbol_lookup_res.items() if k != "miss_examples"}), flush=True)

    # ---------------- cold CLI latency ----------------
    cold = []
    qscript = ROOT + "/scripts/query.py"
    for i in range(5):
        tc = time.perf_counter()
        p = subprocess.run([sys.executable, qscript, "--query", "ggml_backend_init", "--k", "10"],
                           capture_output=True, text=True, timeout=180)
        cold.append((time.perf_counter() - tc) * 1000.0)
        if p.returncode != 0:
            print("cold CLI error:", p.stderr[-500:], flush=True)
    cold_res = {"runs": len(cold), "mean_ms": r3(statistics.mean(cold)), "min_ms": r3(min(cold)),
                "max_ms": r3(max(cold)), "note": "includes python start + index load; warm search latency is in suites"}

    # ---------------- totals / index stats ----------------
    manifest = json.load(open(ROOT + "/corpus/manifest.json", encoding="utf-8"))
    bm25_meta = json.load(open(ROOT + "/index/bm25_meta.json", encoding="utf-8"))
    idx_dir = ROOT + "/index"
    idx_files = {fn: os.path.getsize(os.path.join(idx_dir, fn)) for fn in sorted(os.listdir(idx_dir))}
    sym_kind = Counter(s["kind"] for s in mem.symbols)
    sym_lang = Counter(s["lang"] for s in mem.symbols)
    ast_count = sum(1 for s in mem.symbols if s.get("ast"))
    result = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "seed": SEED, "eval_k": EVAL_K,
        "index": {
            "root": ROOT,
            "chunks": manifest["chunks"], "tokens": manifest["tokens"], "chars": manifest["chars"],
            "corpus_sources": manifest["sources"],
            "bm25": {k: bm25_meta[k] for k in ("N_chunks", "V_terms", "P_postings", "total_tokens",
                                               "avgdl", "k1", "b", "idf_formula", "build_seconds")},
            "index_bytes": sum(idx_files.values()), "index_files_bytes": idx_files,
            "symbols_total": len(mem.symbols),
            "symbols_ast": ast_count,
            "symbols_by_kind": dict(sym_kind.most_common()),
            "symbols_by_lang": dict(sym_lang.most_common()),
            "symbols_with_chunk": sum(1 for s in mem.symbols if s.get("chunk_id") is not None),
        },
        "api_load_seconds": mem.load_seconds,
        "suites": suite_results,
        "symbol_lookup": symbol_lookup_res,
        "cold_cli": cold_res,
        "notes": [
            "Queries are derived from real corpus content; no query was removed from the index.",
            "symbol_def: BM25 vs hybrid (AST symbol boost) vs symbol-only lookup, same relevant set.",
            "docstring / textbook / h3_qa: BM25 and hybrid; textbook queries are verbatim sentences from the target chunk (self-retrieval sanity, not semantic QA).",
            "h3_qa relevance includes all rows sharing the exact prompt (duplicate prompts exist in h3/data).",
            "Recall@k = fraction of queries whose relevant chunk is in top-k; MRR@k uses first relevant rank.",
        ],
        "elapsed_s": round(time.time() - t_start, 1),
    }
    json.dump(result, open(ROOT + "/results/eval_results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("DONE eval in", result["elapsed_s"], "s; results ->", ROOT + "/results/eval_results.json", flush=True)


if __name__ == "__main__":
    main()
