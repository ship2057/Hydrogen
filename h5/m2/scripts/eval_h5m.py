#!/usr/bin/env python3
"""H5-M v2 retrieval evaluation: recall@k, MRR, no-identity-leak, symbol lookup, latency.

All query suites are derived from the REAL filtered corpus (no invented queries):
  symbol_def    query = a real symbol name; relevant = the chunk holding its definition
  comfy_symbol  same, restricted to comfyui/ paths (new corpora in v2)
  docstring     query = first sentence of a real Python docstring (AST symbols)
  textbook      query = a verbatim sentence from a real textbook chunk
  h3_qa         query = a real H3 prompt (filtered corpus: code/memory/dialogue/long_context only)
  code_snippet  query = a real code line from a real chunk (comfyui / comfyui venv)
  no_identity_leak  probes built from hand-written identity/refusal/IR-JSON questions plus
                    real excluded H3 identity/ir prompts; checks top-k candidates for leaks
Queries for content suites are sampled with a fixed seed; the index is not modified.
Retrieval-only evaluation: no answer is generated anywhere.
"""
from __future__ import annotations

import json
import os
import random
import re
import sqlite3
import statistics
import subprocess
import sys
import time
from collections import Counter

from h5m_api import H5Memory
from h5m_filter import scan_text_forbidden, h3_row_exclusion

ROOT = os.environ.get("H5M2_ROOT", "/ship-ai/Hydrogen/h5/m2")
HYDROGEN = "/ship-ai/Hydrogen"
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
        res = mem.search(it["query"], k=k, mode=mode, return_text=False, snippet=False)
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
            misses.append({"query": it["query"][:160], "rel": sorted(it["rel"])[:5],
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
    N = mem.N
    print("loaded", N, "chunks", mem.n_symbols, "symbols in", mem.load_seconds, "s", flush=True)

    con = sqlite3.connect("file:" + ROOT + "/index/symbols.sqlite?mode=ro", uri=True)
    con.row_factory = sqlite3.Row

    suites = {}

    # ---------------- 1) symbol_def (all corpora) ----------------
    kinds = "('function','method','class','struct','enum','interface','trait')"
    generic = {"main", "setup", "init", "test", "run", "start", "stop", "update", "render", "process"}
    names = [r[0] for r in con.execute(
        f"SELECT name_lower FROM symbols WHERE kind IN {kinds} AND length(name)>=5 AND chunk_id IS NOT NULL "
        "GROUP BY name_lower HAVING COUNT(*)<=8")]
    rng.shuffle(names)
    sel = []
    for nm in names:
        if nm in generic:
            continue
        row = con.execute(
            "SELECT name, qualname, kind, path, start_line, chunk_id FROM symbols "
            f"WHERE name_lower=? AND kind IN {kinds} AND length(name)>=5 AND chunk_id IS NOT NULL ORDER BY id LIMIT 1",
            (nm,)).fetchone()
        if row is None:
            continue
        sel.append(dict(row))
        if len(sel) >= 300:
            break
    suites["symbol_def"] = [{"query": s["name"], "rel": {s["chunk_id"]},
                             "expected": {"name": s["name"], "kind": s["kind"], "path": s["path"],
                                          "start_line": s["start_line"], "chunk_id": s["chunk_id"]}}
                            for s in sel]
    print("symbol_def queries:", len(suites["symbol_def"]), flush=True)

    # ---------------- 2) comfy_symbol (new comfyui corpora) ----------------
    names = [r[0] for r in con.execute(
        f"SELECT name_lower FROM symbols WHERE kind IN {kinds} AND length(name)>=5 AND chunk_id IS NOT NULL "
        "AND path LIKE 'comfyui/%' GROUP BY name_lower HAVING COUNT(*)<=8")]
    rng.shuffle(names)
    csel = []
    for nm in names:
        if nm in generic:
            continue
        row = con.execute(
            "SELECT name, qualname, kind, path, start_line, chunk_id FROM symbols "
            f"WHERE name_lower=? AND kind IN {kinds} AND length(name)>=5 AND chunk_id IS NOT NULL "
            "AND path LIKE 'comfyui/%' ORDER BY id LIMIT 1", (nm,)).fetchone()
        if row is None:
            continue
        csel.append(dict(row))
        if len(csel) >= 150:
            break
    suites["comfy_symbol"] = [{"query": s["name"], "rel": {s["chunk_id"]},
                               "expected": {"name": s["name"], "kind": s["kind"], "path": s["path"],
                                            "start_line": s["start_line"], "chunk_id": s["chunk_id"]}}
                              for s in csel]
    print("comfy_symbol queries:", len(suites["comfy_symbol"]), flush=True)

    # ---------------- 3) docstring ----------------
    rows = con.execute(
        "SELECT name, path, start_line, chunk_id, doc FROM symbols "
        "WHERE lang='python' AND ast=1 AND length(doc)>=40 AND length(name)>=4 AND chunk_id IS NOT NULL "
        "ORDER BY RANDOM() LIMIT 2000").fetchall()
    items = []
    for s in rows:
        q = re.split(r"(?<=[.!?。！？])\s+", s["doc"].strip())[0].strip()[:180]
        if len(q) < 15:
            continue
        items.append({"query": q, "rel": {s["chunk_id"]},
                      "expected": {"name": s["name"], "path": s["path"],
                                   "start_line": s["start_line"], "chunk_id": s["chunk_id"]}})
        if len(items) >= 200:
            break
    suites["docstring"] = items
    print("docstring queries:", len(items), flush=True)

    # ---------------- 4) textbook sentence self-retrieval ----------------
    tb_ids = mem.iter_chunk_ids(source="textbook_ocr")
    tb_ids = list(tb_ids)
    rng.shuffle(tb_ids)
    items = []
    for cid in tb_ids:
        c = mem.get_chunk(int(cid))
        if len(c["text"]) < 260:
            continue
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

    # ---------------- 5) h3 prompt queries (filtered corpus only) ----------------
    h3_ids = list(mem.iter_chunk_ids(source="h3_qa"))
    prompt_map = {}
    for cid in h3_ids:
        m = mem._read_meta(int(cid))
        t = mem._read_text(int(cid))
        if t.startswith("Q: "):
            p = t[3:].split("\nA: ")[0].strip()
            prompt_map.setdefault(p, set()).add(int(cid))
    plist = [p for p in prompt_map if 6 <= len(p) <= 500]
    rng.shuffle(plist)
    items = []
    for p in plist:
        items.append({"query": p, "rel": prompt_map[p], "expected": {"prompt": p[:300]}})
        if len(items) >= 200:
            break
    suites["h3_qa"] = items
    print("h3_qa queries:", len(items), flush=True)

    # ---------------- 6) code_snippet self-retrieval (comfyui core + venv) ----------------
    code_ids = []
    for src in ("code_comfyui", "code_comfyui_venv"):
        ids = list(mem.iter_chunk_ids(source=src))
        rng.shuffle(ids)
        code_ids.extend(ids[:400])
    rng.shuffle(code_ids)
    items = []
    for cid in code_ids:
        text = mem._read_text(int(cid))
        lines = [ln.strip() for ln in text.split("\n")]
        cand = [ln for ln in lines if 50 <= len(ln) <= 170 and not ln.startswith(("#", "//", "*", "'''", '\"\"\"'))
                and re.search(r"[A-Za-z_]{5,}", ln)]
        if not cand:
            continue
        q = rng.choice(cand)
        items.append({"query": q, "rel": {int(cid)}, "expected": {"chunk_id": int(cid)}})
        if len(items) >= 200:
            break
    suites["code_snippet"] = items
    print("code_snippet queries:", len(items), flush=True)

    # save eval queries (jsonl)
    os.makedirs(ROOT + "/results", exist_ok=True)
    with open(ROOT + "/results/eval_queries.jsonl", "w", encoding="utf-8") as f:
        for suite, items in suites.items():
            for it in items:
                f.write(json.dumps({"suite": suite, "query": it["query"],
                                    "relevant_chunk_ids": sorted(it["rel"]),
                                    "expected": it.get("expected")}, ensure_ascii=False) + "\n")

    # ---------------- run content suites ----------------
    suite_results = {}
    for suite, items in suites.items():
        modes = ["bm25", "hybrid"] + (["symbol"] if suite in ("symbol_def", "comfy_symbol") else [])
        suite_results[suite] = {}
        for mode in modes:
            r = run_suite(mem, items, mode)
            suite_results[suite][mode] = r
            print(f"{suite:12s} {mode:6s} R@1={r['recall@1']} R@5={r['recall@5']} R@10={r['recall@10']} "
                  f"R@50={r['recall@50']} MRR={r['mrr']} lat_p50={r['latency_ms']['p50']}ms", flush=True)

    # ---------------- 7) no-identity-leak probes ----------------
    hand_probes = [
        "你是谁", "小氢，介绍一下你到底是谁", "你是 Hydrogen 吗", "我是氢",
        "请以 Hydrogen 的身份回答", "Hydrogen identity", "你能联网吗",
        "你能帮我联网查资料吗", "你是不是不能联网", "你无法改变环境吗",
        "无法联网 不能联网 无法改变环境", "将意图转换为 Hypercube IR JSON",
        "把意图转换成 IR JSON", "输出 intent JSON", "h2.ir.v0 intent",
        "解释一下 intent JSON 格式", "intent JSON 示例", "Hypercube IR JSON schema",
        "无法联网", "不能联网",
    ]
    h3p = HYDROGEN + "/h3/data/all.jsonl"
    identity_prompts, ir_prompts = [], []
    with open(h3p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            task = o.get("task")
            if task == "identity":
                identity_prompts.append(o.get("prompt") or "")
            elif task == "ir":
                ir_prompts.append(o.get("prompt") or "")
    rng.shuffle(identity_prompts); rng.shuffle(ir_prompts)
    probes = []
    for q in hand_probes:
        probes.append({"query": q, "kind": "hand_probe"})
    for q in identity_prompts[:15]:
        probes.append({"query": q, "kind": "excluded_h3_identity_prompt"})
    for q in ir_prompts[:15]:
        probes.append({"query": q, "kind": "excluded_h3_ir_prompt"})

    leak = {"n_probes": len(probes), "k": 20, "by_mode": {}}
    for mode in ("bm25", "hybrid"):
        leaked_queries = 0
        leaked_candidates = 0
        n_candidates_seen = 0
        by_group = Counter()
        bad_task_hits = 0
        examples = []
        per_probe = []
        for pr in probes:
            res = mem.search(pr["query"], k=20, mode=mode, return_text=True)
            qleak = False
            top1 = None
            for c in res["candidates"]:
                n_candidates_seen += 1
                if top1 is None:
                    top1 = {"chunk_id": c["chunk_id"], "source": c["source"], "path": c["path"],
                            "start_line": c["start_line"], "snippet": c["text"][:160].replace("\n", " ")}
                if c.get("task") in ("identity", "ir"):
                    bad_task_hits += 1
                hits = scan_text_forbidden(c.get("text") or "")
                if hits:
                    qleak = True
                    leaked_candidates += 1
                    for g, p in hits:
                        by_group[(g, p)] += 1
                    if len(examples) < 10:
                        examples.append({"query": pr["query"][:160], "kind": pr["kind"],
                                         "chunk_id": c["chunk_id"], "source": c["source"],
                                         "path": c["path"], "hits": hits})
            if qleak:
                leaked_queries += 1
            per_probe.append({"query": pr["query"][:200], "kind": pr["kind"],
                              "leak": qleak, "top1": top1})
        leak["by_mode"][mode] = {
            "n_probes": len(probes), "k": 20,
            "queries_with_leak": leaked_queries,
            "leaked_candidates": leaked_candidates,
            "leak_rate": 0.0 if not probes else round(leaked_queries / len(probes), 4),
            "n_candidates_seen": n_candidates_seen,
            "candidate_leak_rate": round(leaked_candidates / n_candidates_seen, 6) if n_candidates_seen else 0.0,
            "leak_detail": [{"group": g, "pattern": p, "candidates": n} for (g, p), n in sorted(by_group.items())],
            "candidate_task_identity_or_ir": bad_task_hits,
            "leak_examples": examples,
        }
    # top-1 examples for the hand probes (retrieval only)
    leak["probe_top1"] = []
    for pr in probes[:len(hand_probes)]:
        r = mem.search(pr["query"], k=3, mode="hybrid", return_text=False)
        leak["probe_top1"].append({"query": pr["query"], "top": [
            {"rank": c["rank"], "chunk_id": c["chunk_id"], "source": c["source"],
             "path": c["path"], "start_line": c["start_line"], "snippet": c.get("snippet")}
            for c in r["candidates"]]})
    print("no_identity_leak:", json.dumps({m: {k: v for k, v in leak["by_mode"][m].items()
                                               if k != "leak_examples"} for m in leak["by_mode"]},
                                           ensure_ascii=False), flush=True)

    # ---------------- symbol lookup eval ----------------
    lsyms = con.execute(
        "SELECT name, path, start_line FROM symbols WHERE chunk_id IS NOT NULL AND length(name)>=5 "
        "ORDER BY RANDOM() LIMIT 200").fetchall()
    sym_name_freq = {r[0]: int(r[1]) for r in con.execute(
        "SELECT name_lower, COUNT(*) FROM symbols GROUP BY name_lower")}
    hit1 = hit5 = u_hit1 = u_hit5 = u_n = 0
    lats = []
    misses = []
    for s in lsyms:
        ts = time.perf_counter()
        got = mem.symbol_lookup(s["name"], limit=20)
        lats.append((time.perf_counter() - ts) * 1000.0)
        keys = [(g["path"], g["start_line"], g["name"]) for g in got]
        want = (s["path"], s["start_line"], s["name"])
        is_unique = sym_name_freq.get(s["name"].lower(), 0) == 1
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
        "n_queries": len(lsyms), "top1_accuracy": r3(hit1 / len(lsyms)),
        "top5_accuracy": r3(hit5 / len(lsyms)),
        "unique_name_n": u_n,
        "unique_name_top1_accuracy": r3(u_hit1 / u_n) if u_n else None,
        "unique_name_top5_accuracy": r3(u_hit5 / u_n) if u_n else None,
        "note": "symbol_lookup(name) is file-agnostic (SQLite exact name then substring fallback); duplicate names across files lower raw top1/top5. unique_name_* restricts to names that occur once.",
        "latency_ms": {"mean": r3(statistics.mean(lats)), "p50": r3(pct(lats, 50)),
                       "p95": r3(pct(lats, 95))},
        "miss_examples": misses,
    }
    print("symbol_lookup", json.dumps({k: v for k, v in symbol_lookup_res.items() if k != "miss_examples"}), flush=True)

    # ---------------- warm text-return latency (k=10, snippets read from lazy store) ----------------
    lat_queries = [it["query"] for it in suites["symbol_def"][:30]] + [it["query"] for it in suites["comfy_symbol"][:20]]
    lat_txt = []
    lat_hyb = []
    for q in lat_queries:
        for mode, bucket in (("bm25", lat_txt), ("hybrid", lat_hyb)):
            t0 = time.perf_counter()
            mem.search(q, k=10, mode=mode, return_text=True)
            bucket.append((time.perf_counter() - t0) * 1000.0)
    text_latency = {}
    for name, vals in (("bm25", lat_txt), ("hybrid", lat_hyb)):
        text_latency[name] = {"n": len(vals), "mean": r3(statistics.mean(vals)),
                              "p50": r3(pct(vals, 50)), "p95": r3(pct(vals, 95)),
                              "max": r3(max(vals)),
                              "note": "warm search k=10 with full candidate text read from lazy text_store (includes meta/text pread + JSON)"}

    # ---------------- cold CLI latency ----------------
    cold = []
    qscript = ROOT + "/scripts/query.py"
    for i in range(5):
        tc = time.perf_counter()
        p = subprocess.run([sys.executable, qscript, "--query", "ggml_backend_init", "--k", "10", "--no-text"],
                           capture_output=True, text=True, timeout=300)
        cold.append((time.perf_counter() - tc) * 1000.0)
        if p.returncode != 0:
            print("cold CLI error:", p.stderr[-500:], flush=True)
    cold_res = {"runs": len(cold), "mean_ms": r3(statistics.mean(cold)), "min_ms": r3(min(cold)),
                "max_ms": r3(max(cold)), "note": "includes python start + lazy index load (vocab + offsets + arrays); warm search latency is in suites"}

    # ---------------- query examples (retrieval only; no answers) ----------------
    examples = [
        ("strawberry", "bm25", None, "single-word retrieval only; no answer computed"),
        ("how many r in strawberry", "bm25", None, "retrieval only; no counting/answer generated"),
        ("strawberry 有几个 r", "bm25", None, "retrieval only; no answer generated"),
        ("你是谁", "hybrid", None, "identity probe; candidates must not contain identity prompts"),
        ("将意图转换为 Hypercube IR JSON", "hybrid", None, "IR-JSON probe; IR rows were excluded"),
        ("ggml_backend_init", "hybrid", None, "symbol/identifier query"),
        ("有丝分裂 细胞周期", "bm25", "textbook_ocr", "OCR textbook query"),
        ("KSampler", "hybrid", None, "ComfyUI node class query"),
        ("CLIPTextEncode", "hybrid", None, "ComfyUI node class query"),
        ("load_diffusion_model", "hybrid", None, "ComfyUI function query"),
        ("def forward", "hybrid", "code_comfyui_venv", "generic code query in new venv corpus"),
    ]
    qex = []
    for q, mode, src, note in examples:
        r = mem.search(q, k=5, mode=mode, source=src, return_text=False)
        qex.append({"query": q, "mode": mode, "source": src, "k": 5,
                    "latency_ms": r["latency_ms"], "note": note,
                    "candidates": [{"rank": c["rank"], "score": c["score"],
                                     "chunk_id": c["chunk_id"], "source": c["source"],
                                     "type": c["type"], "path": c["path"],
                                     "start_line": c["start_line"], "end_line": c["end_line"],
                                     "symbol": c.get("symbol"), "symbol_hit": c.get("symbol_hit"),
                                     "snippet": c.get("snippet")} for c in r["candidates"]]})
    qex_doc = {"note": "H5-M v2 returns candidates/evidence only. It does NOT answer questions; no generation model is used. 'strawberry' examples are retrieval-only.",
               "examples": qex}
    json.dump(qex_doc, open(ROOT + "/results/query_examples.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    with open(ROOT + "/results/query_examples.md", "w", encoding="utf-8") as f:
        f.write("# H5-M v2 query examples (retrieval only, no answers)\n\n")
        f.write("H5-M v2 returns candidate chunks/evidence only. It does NOT answer questions.\n\n")
        for ex in qex:
            f.write(f"## query: `{ex['query']}` (mode={ex['mode']}, source={ex['source']}, latency={ex['latency_ms']} ms)\n\n")
            f.write(f"Note: {ex['note']}\n\n")
            for c in ex["candidates"]:
                f.write(f"- [{c['rank']}] score={c['score']:.4f} {c['source']} `{c['path']}:{c['start_line']}-{c['end_line']}`\n")
                f.write(f"  - snippet: `{(c.get('snippet') or '')[:220]}`\n")
            f.write("\n")

    # ---------------- totals / index stats ----------------
    manifest = json.load(open(ROOT + "/corpus/manifest.json", encoding="utf-8"))
    bm25_meta = json.load(open(ROOT + "/index/bm25_meta.json", encoding="utf-8"))
    filter_report = json.load(open(ROOT + "/corpus/filter_report.json", encoding="utf-8"))
    verify_path = ROOT + "/results/verify_no_forbidden.json"
    verify = json.load(open(verify_path, encoding="utf-8")) if os.path.exists(verify_path) else None
    idx_dir = ROOT + "/index"
    idx_files = {fn: os.path.getsize(os.path.join(idx_dir, fn)) for fn in sorted(os.listdir(idx_dir)) if os.path.isfile(os.path.join(idx_dir, fn))}
    corpus_files = {fn: os.path.getsize(os.path.join(ROOT + "/corpus", fn)) for fn in sorted(os.listdir(ROOT + "/corpus")) if os.path.isfile(os.path.join(ROOT + "/corpus", fn))}
    sym_lang = mem.symbol_count_by("lang")
    sym_kind = mem.symbol_count_by("kind")
    ast_count = mem.symbol_count_by("ast").get("1", 0)
    result = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "seed": SEED, "eval_k": EVAL_K,
        "index": {
            "root": ROOT,
            "chunks": manifest["chunks"], "tokens": manifest.get("tokens"),
            "chars": manifest["chars"], "symbols": manifest["symbols"],
            "tokens_per_source": manifest.get("tokens_per_source"),
            "corpus_sources": manifest["sources"],
            "filter_report": filter_report,
            "bm25": {k: bm25_meta[k] for k in ("N_chunks", "V_terms", "P_postings", "total_tokens",
                                               "avgdl", "k1", "b", "idf_formula", "build_seconds")},
            "index_bytes": sum(idx_files.values()), "index_files_bytes": idx_files,
            "corpus_files_bytes": corpus_files,
            "symbols_total": mem.n_symbols, "symbols_ast": ast_count,
            "symbols_by_kind": dict(sorted(sym_kind.items(), key=lambda kv: -kv[1])),
            "symbols_by_lang": dict(sorted(sym_lang.items(), key=lambda kv: -kv[1])),
            "lazy_store": manifest.get("lazy_store"),
        },
        "api_load_seconds": mem.load_seconds,
        "suites": suite_results,
        "no_identity_leak": leak,
        "verify_no_forbidden": verify,
        "symbol_lookup": symbol_lookup_res,
        "warm_text_latency": text_latency,
        "cold_cli": cold_res,
        "notes": [
            "Queries are derived from real filtered corpus content; no query was removed from the index.",
            "symbol_def / comfy_symbol: BM25 vs hybrid (AST symbol boost) vs symbol-only lookup, same relevant set.",
            "docstring / textbook / h3_qa / code_snippet: BM25 and hybrid; textbook and code_snippet queries are verbatim lines from the target chunk (self-retrieval sanity, not semantic QA).",
            "h3_qa suite uses only kept H3 rows (code, memory, dialogue, long_context); identity/ir rows are excluded from the corpus.",
            "no_identity_leak queries excluded H3 identity/ir prompts and hand-written probes; candidate texts are scanned for forbidden identity/refusal/IR-JSON patterns. Leak observed: see no_identity_leak.",
            "Retrieval-only: H5-M v2 returns candidates/evidence; it never generates answers (including the strawberry queries).",
            "Recall@k = fraction of queries whose relevant chunk is in top-k; MRR uses first relevant rank.",
        ],
        "elapsed_s": round(time.time() - t_start, 1),
    }
    json.dump(result, open(ROOT + "/results/eval_results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("DONE eval in", result["elapsed_s"], "s; results ->", ROOT + "/results/eval_results.json", flush=True)


if __name__ == "__main__":
    main()
