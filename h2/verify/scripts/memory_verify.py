#!/usr/bin/env python3
"""Independent H2 memory verifier: corpus/manifest hashes, 1M tokens, BM25/AST hit@k recompute from
h2mem binary on stripped queries, raw vs summary compression, latency, label-leak checks. Stdlib only."""
import hashlib, json, os, re, subprocess, time
from pathlib import Path
H2 = Path("/ship-ai/Hydrogen/h2"); MEM = H2 / "memory"; OUT = H2 / "verify/out"; OUT.mkdir(parents=True, exist_ok=True)
BIN = MEM / "bin/h2mem-linux-amd64"; WORK = Path("/tmp/h2_mem_verify"); WORK.mkdir(parents=True, exist_ok=True)
res = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "issues": [], "observations": []}
def sha(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""): h.update(b)
    return h.hexdigest()
def jl(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
man = json.load(open(MEM / "corpus/manifest.json")); res["manifest"] = {k: man.get(k) for k in ("corpus", "seed", "doc_count", "query_count", "total_tokens_h2tok", "kinds", "langs", "query_types", "corpus_sha256", "queries_sha256", "generator_sha256", "provenance")}
corpus = jl(MEM / "corpus/corpus.jsonl"); queries = jl(MEM / "corpus/eval_queries.jsonl"); gt = jl(MEM / "corpus/ground_truth.jsonl")
res["counts"] = {"corpus_docs": len(corpus), "eval_queries": len(queries), "ground_truth_rows": len(gt), "manifest_doc_count": man["doc_count"], "manifest_query_count": man["query_count"]}
for k, p, mh in (("corpus_sha256", MEM / "corpus/corpus.jsonl", "corpus_sha256"), ("queries_sha256", MEM / "corpus/eval_queries.jsonl", "queries_sha256")):
    actual = sha(p)
    res["counts"][k + "_actual"] = actual; res["counts"][k + "_match"] = actual == man.get(mh)
    if actual != man.get(mh): res["issues"].append(f"{k} mismatch")
if len(corpus) != man["doc_count"]: res["issues"].append(f"corpus count {len(corpus)} != manifest {man['doc_count']}")
if len(queries) != man["query_count"]: res["issues"].append(f"query count {len(queries)} != manifest {man['query_count']}")
ids = {d["doc_id"] for d in corpus}; qids = [q["qid"] for q in queries]
if len(ids) != len(corpus): res["issues"].append("duplicate doc_id in corpus")
if len(set(qids)) != len(qids): res["issues"].append("duplicate qid in queries")
# gold existence
no_gold = [q["qid"] for q in queries if not q.get("gold_doc_ids")]; missing_gold = [q["qid"] for q in queries if q.get("gold_doc_ids") and not all(g in ids for g in q["gold_doc_ids"])]
qt = {}
for q in queries: qt.setdefault(q["query_type"], []).append(q)
gt_t = {}
for g in gt: gt_t[g.get("type")] = gt_t.get(g.get("type"), 0) + 1
res["composition"] = {"by_query_type": {k: len(v) for k, v in qt.items()}, "gold_missing": missing_gold[:10], "n_gold_missing": len(missing_gold), "queries_without_gold": no_gold[:10], "ground_truth_types": gt_t,
                      "langs": man.get("langs"), "kinds": man.get("kinds")}
# stripped queries (qid+query only) → provably no labels passed
stripped = WORK / "queries_stripped.jsonl"
with open(stripped, "w", encoding="utf-8") as f:
    for q in queries: f.write(json.dumps({"qid": q["qid"], "query": q["query"]}, ensure_ascii=False) + "\n")
def run_search(index, qfile, outname, topk=10):
    out = WORK / outname; t0 = time.time()
    r = subprocess.run([str(BIN), "-index", str(index), "-queries", str(qfile), "-topk", str(topk), "-out", str(out)], capture_output=True, text=True, timeout=300)
    wall = time.time() - t0
    summary = None
    try: summary = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception: pass
    rows = jl(out) if out.exists() else []
    return {"rc": r.returncode, "stderr": r.stderr[-300:], "wall_s": round(wall, 3), "summary": summary, "rows": rows, "out": str(out), "out_sha256": sha(out) if out.exists() else None}
def hit_stats(rows, topk=10):
    byq = {r["qid"]: r for r in rows}; stats = {}; by_type = {}; ast = {"n": 0, "hit_sym": 0, "route_ast": 0, "hit_doc": 0}; miss = []
    h1 = h5 = h10 = n = 0
    for q in queries:
        if q.get("gold_doc_ids") and not all(g in ids for g in q["gold_doc_ids"]): continue
        r = byq.get(q["qid"]);
        if r is None: continue
        docs = [h.get("doc_id") for h in r.get("hits", [])]
        gold = q.get("gold_doc_ids", [])
        n += 1
        a1 = any(g in docs[:1] for g in gold); a5 = any(g in docs[:5] for g in gold); a10 = any(g in docs[:10] for g in gold)
        h1 += a1; h5 += a5; h10 += a10
        t = by_type.setdefault(q["query_type"], [0, 0, 0, 0]); t[0] += 1; t[1] += a1; t[2] += a5; t[3] += a10
        if not a5 and len(miss) < 8: miss.append({"qid": q["qid"], "type": q["query_type"], "gold": gold, "top5": docs[:5]})
        if q.get("gold_symbol"):
            ast["n"] += 1; ast["hit_doc"] += a5
            syms = [s for h in r.get("hits", [])[:5] for s in (h.get("symbols") or [])]
            ast["hit_sym"] += (q["gold_symbol"] in syms)
            if r.get("mode") == "ast": ast["route_ast"] += 1
    stats["n"] = n; stats["hit@1"] = round(100 * h1 / n, 2) if n else None; stats["hit@5"] = round(100 * h5 / n, 2) if n else None; stats["hit@10"] = round(100 * h10 / n, 2) if n else None
    stats["by_type"] = {k: {"n": v[0], "hit@1": round(100 * v[1] / v[0], 2), "hit@5": round(100 * v[2] / v[0], 2), "hit@10": round(100 * v[3] / v[0], 2)} for k, v in sorted(by_type.items())}
    stats["ast"] = ast; stats["misses"] = miss
    return stats
raw = run_search(MEM / "index/h2_index_raw.h2mi", stripped, "out_raw.jsonl")
res["raw"] = {"rc": raw["rc"], "wall_s": raw["wall_s"], "summary": raw["summary"], "out_sha256": raw["out_sha256"], "n_rows": len(raw["rows"])}
res["raw"]["hits"] = hit_stats(raw["rows"])
# label-leak: same queries with gold fields present must give identical results (doc/score/order/routing/mode; exclude timing+snippet)
def strip_payload(rows):
    def s(o):
        if isinstance(o, dict): return {k: s(v) for k, v in o.items() if k not in ("latency_ms", "snippet")}
        if isinstance(o, list): return [s(x) for x in o]
        return o
    return [s(r) for r in rows]
fullq = WORK / "queries_full.jsonl"
with open(fullq, "w", encoding="utf-8") as f:
    for q in queries: f.write(json.dumps(q, ensure_ascii=False) + "\n")
raw_full = run_search(MEM / "index/h2_index_raw.h2mi", fullq, "out_raw_full.jsonl")
raw2 = run_search(MEM / "index/h2_index_raw.h2mi", stripped, "out_raw2.jsonl")
same = strip_payload(raw["rows"]) == strip_payload(raw_full["rows"])
same_run2 = strip_payload(raw["rows"]) == strip_payload(raw2["rows"])
snip_diff = sum(1 for a, b in zip(raw["rows"], raw2["rows"]) if any(x.get("snippet") != y.get("snippet") for x, y in zip(a.get("hits", []), b.get("hits", []))))
same_full_snip = [ {k:v for k,v in r.items() if k!="latency_ms"} for r in raw["rows"]] == [ {k:v for k,v in r.items() if k!="latency_ms"} for r in raw_full["rows"]]
same_run2_snip = [ {k:v for k,v in r.items() if k!="latency_ms"} for r in raw["rows"]] == [ {k:v for k,v in r.items() if k!="latency_ms"} for r in raw2["rows"]]
res["label_leak"] = {"stripped_vs_full_identical_payload": same, "run2_identical_payload": same_run2, "stripped_vs_full_identical_incl_snippet": same_full_snip, "run2_identical_incl_snippet": same_run2_snip, "n_queries_with_snippet_variation_between_runs": snip_diff, "stripped_sha": raw["out_sha256"], "full_sha": raw_full["out_sha256"], "note": "payload excludes latency_ms and snippet; incl-snippet excludes only latency_ms"}
if not same: res["issues"].append("h2mem results differ when gold fields present (label dependence!)")
if snip_diff: res["issues"].append(f"snippet excerpt selection varies across runs for {snip_diff} queries")
elif same_run2_snip: res["observations"].append("hit/scores/order/mode/routing/snippets deterministic across runs (only latency_ms varies)")
# summary (compressed) index
summ = run_search(MEM / "index/h2_index_summary.h2mi", stripped, "out_summary.jsonl")
res["summary_index"] = {"rc": summ["rc"], "wall_s": summ["wall_s"], "summary": summ["summary"], "out_sha256": summ["out_sha256"], "n_rows": len(summ["rows"])}
res["summary_index"]["hits"] = hit_stats(summ["rows"])
# compression stats
raw_stats = subprocess.run([str(BIN), "-index", str(MEM / "index/h2_index_raw.h2mi"), "-stats", "-json"], capture_output=True, text=True).stdout
sum_stats = subprocess.run([str(BIN), "-index", str(MEM / "index/h2_index_summary.h2mi"), "-stats", "-json"], capture_output=True, text=True).stdout
def pj(s):
    try: return json.loads(s.strip().splitlines()[-1])
    except Exception: return {}
rs, ss = pj(raw_stats), pj(sum_stats)
res["index_stats"] = {"raw": {k: rs.get(k) for k in ("index_bytes", "doc_count", "term_count", "posting_count", "raw_tokens", "stored_tokens", "storage_token_ratio", "symbol_count", "compressed", "index_sha256")},
                      "summary": {k: ss.get(k) for k in ("index_bytes", "doc_count", "term_count", "posting_count", "raw_tokens", "stored_tokens", "storage_token_ratio", "symbol_count", "compressed", "index_sha256")}}
if rs.get("index_bytes") != (MEM / "index/h2_index_raw.h2mi").stat().st_size: res["issues"].append("raw index bytes != stats")
if ss.get("index_bytes") != (MEM / "index/h2_index_summary.h2mi").stat().st_size: res["issues"].append("summary index bytes != stats")
if rs.get("raw_tokens") != man.get("total_tokens_h2tok"): res["observations"].append(f"raw_tokens {rs.get('raw_tokens')} != manifest total_tokens_h2tok {man.get('total_tokens_h2tok')} (check token count method)")
# independent corpus token-ish sanity: sum of len(text) chars vs total tokens (ratio) & tokenizer-free bounds
tot_chars = sum(len(d.get("text", "")) for d in corpus)
res["token_sanity"] = {"total_chars": tot_chars, "chars_per_token": round(tot_chars / max(1, man["total_tokens_h2tok"]), 3), "note": "h2tok is own tokenizer; verify via h2mem stats + manifest; independent tokenizer re-count not rerun" }
# latency independent: 20 single-query runs (cold process, index load included) + batch wall per query
singles = []
for q in queries[:12]:
    t0 = time.time()
    r = subprocess.run([str(BIN), "-index", str(MEM / "index/h2_index_raw.h2mi"), "-query", q["query"], "-topk", "10"], capture_output=True, text=True, timeout=30)
    singles.append(round((time.time() - t0) * 1000, 1))
    if r.returncode != 0: res["issues"].append(f"single query failed {q['qid']}")
res["latency"] = {"batch_wall_s": raw["wall_s"], "batch_per_query_ms": round(1000 * raw["wall_s"] / max(1, len(raw["rows"])), 3), "binary_reported": raw["summary"].get("latency_ms") if raw["summary"] else None,
                  "single_process_wall_ms": {"n": len(singles), "min": min(singles), "median": sorted(singles)[len(singles) // 2], "max": max(singles), "note": "includes process start + index load"}}
# label/leak scans
leaks = []
for p in (MEM / "go/h2mem").glob("*.go"):
    t = p.read_text(encoding="utf-8", errors="replace")
    for kw in ("gold_", "ground_truth", "eval_queries", "gold_answer", "gold_doc"):
        if kw in t: leaks.append(f"{p.name}:{kw}")
res["source_scan"] = {"go_label_hits": leaks}
if leaks: res["issues"].append(f"memory Go source references eval labels: {leaks[:5]}")
idx_gold = {}
for name in ("h2_index_raw.h2mi", "h2_index_summary.h2mi"):
    b = (MEM / "index" / name).read_bytes()
    for kw in (b"gold_doc_ids", b"gold_answer", b"q0001", b"eval_queries"):
        if kw in b: idx_gold[name + ":" + kw.decode()] = True
res["index_label_scan"] = {"hits": idx_gold}
if idx_gold: res["issues"].append(f"label-like strings in index: {list(idx_gold)}")
# query text vs corpus (non-symbol queries should not appear verbatim)
corpus_text = "\n".join(d.get("text", "") for d in corpus)
leak_q = []
for q in queries:
    qs = q["query"]
    if len(qs) >= 25 and qs in corpus_text: leak_q.append(q["qid"])
res["query_in_corpus"] = {"n": len(leak_q), "qids": leak_q[:10]}
# go deps/no net
deps = subprocess.run(["go", "list", "-deps", "./..."], cwd=str(MEM / "go/h2mem"), capture_output=True, text=True)
net = [l for l in deps.stdout.splitlines() if l.startswith("net/") or l == "net"]
res["go_deps"] = {"rc": deps.returncode, "n": len(deps.stdout.splitlines()), "net_deps": net, "stderr": deps.stderr[-200:]}
if net: res["issues"].append(f"net deps in h2mem: {net}")

# ---------- data_agent_1m (100 queries; 80 base + 20 teacher_long_context) ----------
dq_path = H2 / "data/retrieval_queries.jsonl"
if dq_path.exists():
    dq = jl(dq_path)
    st2 = WORK / "queries_data_agent_stripped.jsonl"
    with open(st2, "w", encoding="utf-8") as f:
        for q in dq: f.write(json.dumps({"qid": q["qid"], "query": q["query"]}, ensure_ascii=False) + "\n")
    da = {"queries": len(dq), "queries_sha256": sha(dq_path), "types": {t: sum(1 for q in dq if q.get("query_type") == t) for t in sorted(set(q.get("query_type") for q in dq))}, "indices": {}}
    for label, idxname in (("raw", "memory/index/h2_data_raw.h2mi"), ("summary", "memory/index/h2_data_summary.h2mi")):
        idxp = H2 / idxname
        if not idxp.exists(): da["indices"][label] = {"missing": True}; continue
        rr = run_search(idxp, st2, f"data_agent_{label}_out.jsonl")
        byq = {r["qid"]: r for r in rr["rows"]}; n = h1 = h5 = h10 = 0; by_type = {}
        for q in dq:
            r = byq.get(q["qid"])
            if r is None: continue
            docs = [h.get("doc_id") for h in r.get("hits", [])]; gold = q.get("gold_doc_ids") or []
            n += 1; a1 = any(g in docs[:1] for g in gold); a5 = any(g in docs[:5] for g in gold); a10 = any(g in docs[:10] for g in gold)
            h1 += a1; h5 += a5; h10 += a10
            t = by_type.setdefault(q["query_type"], [0, 0, 0, 0]); t[0] += 1; t[1] += a1; t[2] += a5; t[3] += a10
        da["indices"][label] = {"index_bytes": idxp.stat().st_size, "index_sha256": sha(idxp), "n": n, "hit@1": round(100 * h1 / n, 2) if n else None, "hit@5": round(100 * h5 / n, 2) if n else None, "hit@10": round(100 * h10 / n, 2) if n else None,
                                "by_type": {k: {"n": v[0], "hit@1": round(100 * v[1] / v[0], 2), "hit@5": round(100 * v[2] / v[0], 2), "hit@10": round(100 * v[3] / v[0], 2)} for k, v in sorted(by_type.items())}}
        # compare with results/memory/retrieval_accuracy.csv data_agent rows
        acc_p = H2 / "results/memory/retrieval_accuracy.csv"
        if acc_p.exists():
            import csv
            csvrows = list(csv.DictReader(open(acc_p)))
            match = [x for x in csvrows if x.get("subset") == "data_agent_1m" and x.get("query_type") == "ALL" and x.get("index") == label]
            if match:
                m = match[0]; mine = da["indices"][label]
                da["indices"][label]["csv_check"] = {"rep_hit1": round(100 * float(m["hit@1"]), 2), "rep_hit5": round(100 * float(m["hit@5"]), 2), "rep_hit10": round(100 * float(m["hit@10"]), 2),
                                                      "ok": abs(100 * float(m["hit@1"]) - mine["hit@1"]) < 0.15 and abs(100 * float(m["hit@5"]) - mine["hit@5"]) < 0.15 and abs(100 * float(m["hit@10"]) - mine["hit@10"]) < 0.15}
                if not da["indices"][label]["csv_check"]["ok"]: res["issues"].append(f"data_agent_1m {label}: retrieval_accuracy.csv mismatch {mine}")
    res["data_agent_1m"] = da
else:
    res["observations"].append("data/retrieval_queries.jsonl missing; data_agent subset not audited")
json.dump(res, open(OUT / "memory_verify.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in res.items() if k not in ("manifest",)}, indent=1, ensure_ascii=False)[:8000])
