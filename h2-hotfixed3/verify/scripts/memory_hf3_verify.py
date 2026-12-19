#!/usr/bin/env python3
"""H2-hotfixed verifier: RAG index/corpus train-only & no-eval-leak, prompt template/context exactness,
retrieval determinism (direct h2mem vs stored contexts), ablation context differences & coverage drops,
random-retrieval deterministic recompute, compression index stats."""
import argparse, csv, hashlib, json, os, re, shutil, subprocess, sys, tempfile, time
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path("/ship-ai/Hydrogen/h2-hotfixed3"); OLD = Path("/ship-ai/Hydrogen/h2-hotfixed2"); OLD1 = Path("/ship-ai/Hydrogen/h2-hotfixed"); OUT = ROOT / "verify/out"; OUT.mkdir(parents=True, exist_ok=True)
def sha(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""): h.update(b)
    return h.hexdigest()
def jl(p):
    out = []
    try:
        for l in open(p, encoding="utf-8", errors="replace"):
            l = l.strip()
            if l:
                try: out.append(json.loads(l))
                except Exception: pass
    except Exception: pass
    return out
def norm(s): return re.sub(r"\s+", " ", str(s or "").strip().lower())
def fnv1a64(s):
    h = 0xcbf29ce484222325
    for b in s.encode("utf-8"):
        h ^= b; h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h
def splitmix64(x):
    # exact port of Go splitmix64(): returns mixed value; caller uses returned value as next state (x = splitmix64(x))
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = x; z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF; z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
def pick_random_docs(query, docs, k=3):
    n = len(docs); x = (fnv1a64(query) ^ 0xA11CE) & 0xFFFFFFFFFFFFFFFF; out = []; seen = set()
    guard = 0
    while len(out) < k and guard < 100000:
        x = splitmix64(x); idx = x % n; guard += 1
        if idx in seen: continue
        seen.add(idx); out.append(idx)
    return out
def build_context(hits, max_hits=3, max_chars=600):
    parts = []; used = 0
    for i, h in enumerate(hits[:max_hits]):
        line = f"[{i+1}] {h.get('path','')} — {h.get('snippet','')}"
        if i > 0 and used + len(line.encode("utf-8")) + 1 > max_chars: break
        parts.append(line); used += len(line.encode("utf-8")) + 1
    ctx = "\n".join(parts)
    if len(ctx.encode("utf-8")) > max_chars: ctx = ctx.encode("utf-8")[:max_chars].decode("utf-8", "ignore")
    return ctx
def format_context_go(hits, max_hits=3, max_chars=600):
    """Independent replica of h2_base runtime mem.Result.Context(maxHits,maxChars) (byte budget; rune truncation quirk; prefix not counted)."""
    parts = []; used = 0
    for i in range(min(max_hits, len(hits))):
        h = hits[i]; txt = h.get("snippet") or ""
        sym = h.get("symbol") or ""
        if sym: txt = sym + ": " + txt
        path = h.get("path") or ""
        if path: txt = path + " — " + txt
        if max_chars > 0 and used + len(txt.encode("utf-8")) > max_chars:
            rem = max_chars - used
            if rem <= 0: break
            rr = list(txt)
            if len(rr) > rem: txt = "".join(rr[:rem])
        parts.append("[%d] %s\n" % (i + 1, txt)); used += len(txt.encode("utf-8"))
        if max_chars > 0 and used >= max_chars: break
    return "".join(parts).rstrip("\n")
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="")
    ap.add_argument("--index-raw", default=str(ROOT / "memory/index/h2_hotfixed3_rag_raw.h2mi"))
    ap.add_argument("--index-summary", default="")
    ap.add_argument("--index-broken", default="")
    ap.add_argument("--corpus-docs", default="")
    ap.add_argument("--h2mem", default=str(ROOT / "memory/bin/h2mem-linux-amd64"))
    ap.add_argument("--out", default=str(OUT / "memory_rag_verify.json"))
    ap.add_argument("--sample", type=int, default=40)
    args = ap.parse_args()
    res = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "issues": [], "warnings": [], "observations": []}
    # locate results dir
    rd = Path(args.results_dir) if args.results_dir else None
    if rd is None or not (rd / "rag_prompts_full.jsonl").exists():
        cands = ([ROOT / "results/memory"] if (ROOT / "results/memory/rag_prompts_full.jsonl").exists() else []) + [d for d in (ROOT / "results/memory").glob("*") if (d / "rag_prompts_full.jsonl").exists()] if (ROOT / "results/memory").is_dir() else []
        cands.sort(key=lambda d: d.stat().st_mtime, reverse=True)
        rd = cands[0] if cands else None
    if rd is None or not (rd / "rag_prompts_full.jsonl").exists():
        res["issues"].append("no RAG results dir with rag_prompts_full.jsonl yet"); json.dump(res, open(args.out, "w"), indent=1); print(json.dumps(res, indent=1)); return
    res["results_dir"] = str(rd.relative_to(ROOT))
    prompts = {c: jl(rd / f"rag_prompts_{c}.jsonl") for c in ("full", "no_memory", "random_retrieval", "summary", "broken_compress") if (rd / f"rag_prompts_{c}.jsonl").exists()}
    res["prompt_counts"] = {c: len(v) for c, v in prompts.items()}
    full = prompts.get("full", [])
    res["dataset"] = full[0].get("dataset") if full else None
    # template/context checks
    tmpl = json.load(open(rd / "template.json")) if (rd / "template.json").exists() else {}
    res["template"] = {"spec": tmpl.get("spec"), "template": tmpl.get("template"), "k": tmpl.get("context_hits"), "c": tmpl.get("context_chars")}
    expected_tmpl = "Context:\n{context}\n\nQuestion: {prompt}\nAnswer:"
    if tmpl.get("template") != expected_tmpl: res["issues"].append(f"template mismatch: {tmpl.get('template')!r}")
    bad_aug = 0; bad_ctx = 0; bad_len = 0; bad_k = 0; bad_prompt = 0
    docids = set(); ctx_docids = {}
    for r in full:
        prompt = r.get("query", ""); ctx = r.get("context", "")
        if r.get("context_hits_k") != 3 or r.get("context_chars_c") != 600: res["warnings"].append("k/c fields != 3/600") if len(res["warnings"]) < 3 else None
        if r.get("augmented_prompt") != expected_tmpl.replace("{context}", ctx).replace("{prompt}", prompt): bad_aug += 1
        if len(ctx.encode("utf-8")) > 600: bad_len += 1
        hits = r.get("hits_included") if isinstance(r.get("hits_included"), list) else []
        if isinstance(hits, list) and len(hits) > 3: bad_k += 1
        ids = r.get("context_doc_ids") or []
        ctx_docids[r.get("qid")] = ids
        docids.update(ids)
    import statistics
    cbs = [len(r.get("context", "").encode("utf-8")) for r in full]
    res["prompt_checks"] = {"bad_augmented": bad_aug, "context_over_600B": bad_len, "hits_over_3": bad_k, "n_distinct_context_docs": len(docids), "context_bytes": {"min": min(cbs) if cbs else None, "max": max(cbs) if cbs else None, "median": statistics.median(cbs) if cbs else None}, "note": "context_chars budget is byte-based in context builder but h2_base runtime truncates by runes (documented quirk); over-600B contexts are expected if runtime matches Go; verify runtime augmented_prompt matches stored"}
    if bad_aug: res["issues"].append(f"{bad_aug} prompts augmented_prompt != template(context,prompt)")
    if bad_len: res["warnings"].append(f"{bad_len} contexts exceed 600 bytes (C=600 byte budget/rune-truncation quirk; matches base runtime)")
    nl = prompts.get("no_memory", [])
    bad_nm = sum(1 for r in nl if r.get("context") not in ("", None) or r.get("augmented_prompt") != r.get("query"))
    res["no_memory_check"] = {"n": len(nl), "bad": bad_nm}
    if bad_nm: res["issues"].append(f"no_memory: {bad_nm} rows have non-empty context/augmented!=prompt")
    for c in ("random_retrieval", "summary", "broken_compress"):
        rows = prompts.get(c, [])
        if rows and full:
            same = sum(1 for a, b in zip(rows, full) if (a.get("context_doc_ids") or []) == (b.get("context_doc_ids") or []))
            res[f"{c}_vs_full"] = {"n": len(rows), "same_docids": same, "diff_docids": len(rows) - same}
            if same == len(rows): res["issues"].append(f"{c} context_doc_ids identical to full for all rows (ablation ineffective)")
    # corpus docs train-only + no eval leak
    docs = []
    cp = Path(args.corpus_docs) if args.corpus_docs else None
    if cp is None:
        for c in ("memory/corpus/hotfixed3/train_docs.jsonl", "memory/corpus/hotfixed3_all/train_docs.jsonl", "memory/corpus/hotfixed3_llm/train_docs.jsonl"):
            if (ROOT / c).exists(): cp = ROOT / c; break
    if cp and cp.exists():
        docs = jl(cp)
        def _toks(x): return re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", (x or "").lower())
        def _tril(x):
            t = _toks(x); return [tuple(t[i:i+3]) for i in range(max(0, len(t)-2))]
        class _TIdx:
            def __init__(self, texts):
                self.tri=[]; self.inv={}
                for i,t in enumerate(texts):
                    tl=_tril(t); self.tri.append(tl)
                    for x in set(tl): self.inv.setdefault(x,[]).append(i)
            def containing(self, prompt):
                L=_tril(prompt)
                if not L: return []
                cnt={}; uniq=set(L)
                for x in uniq:
                    for i in self.inv.get(x,()): cnt[i]=cnt.get(i,0)+1
                out=[]
                for i,c in cnt.items():
                    if c<len(uniq): continue
                    tl=self.tri[i]; n=len(L)
                    for j in range(0,len(tl)-n+1):
                        if tl[j:j+n]==L: out.append(i); break
                return out
        _corpus_idx = _TIdx([x.get("text") or "" for x in docs])
        _idx_txt = {k: v.decode("utf-8","ignore") for k,v in idxraw.items()} if False else {}
        res["corpus"] = {"file": str(cp.relative_to(ROOT)), "n_docs": len(docs), "sha256": sha(cp), "keys": sorted(docs[0].keys()) if docs else []}
        docid2 = {}
        for d in docs:
            did = d.get("doc_id") or d.get("id"); docid2[str(did)] = d
        # context doc ids must be in corpus
        missing = [i for i in docids if str(i) not in docid2]
        res["corpus"]["context_docids_missing_in_corpus"] = missing[:5]
        if missing: res["issues"].append(f"{len(missing)} context_doc_ids not in train corpus (e.g. {missing[:3]})")
        # train-only / no eval leak
        train_ids = set(); train_prom = set()
        for f in ("data/teacher_train.jsonl", "data/teacher/train.jsonl", "data/lead_identity/lead_identity.jsonl", "data/code_train_synth.jsonl"):
            for r in jl(ROOT / f): train_ids.add(str(r.get("id"))); train_prom.add(norm(r.get("prompt") or r.get("query")))
        srcs = [{str(d.get(k)) for k in ("id", "source_id", "row_id", "teacher_id", "src_id") if d.get(k) is not None} for d in docs]
        src_flat = set().union(*srcs) if srcs else set()
        res["corpus"]["train_row_id_match"] = len(src_flat & train_ids) if train_ids else None
        res["corpus"]["n_docs_with_known_train_id"] = sum(1 for s in srcs if s & train_ids)
        if train_ids and srcs and res["corpus"]["n_docs_with_known_train_id"] == 0:
            res["warnings"].append("could not map corpus docs to teacher_train ids via id fields; check manifest/guard_report")
        # eval/val/test leak scan in corpus text + index bytes
        ev_rows = []
        for f in list((ROOT / "data/eval").glob("*.jsonl")) + list((ROOT / "data/code_eval").glob("*.jsonl")) + list((ROOT / "eval/data").glob("*.jsonl")) + list((OLD / "data/eval").glob("*.jsonl")) + list((OLD / "data/code_eval").glob("*.jsonl")) + list((OLD / "eval/data").glob("*.jsonl")) + list((OLD1 / "data/eval").glob("*.jsonl")) + list((OLD1 / "data/code_eval").glob("*.jsonl")) + list((OLD1 / "eval/data").glob("*.jsonl")):
            ev_rows.extend(jl(f))
        va, te = jl(ROOT / "data/teacher_val.jsonl"), jl(ROOT / "data/teacher_test.jsonl")
        blob = b"".join(json.dumps(d, ensure_ascii=False).encode() for d in docs)
        idxraw = Path(args.index_raw).read_bytes() if Path(args.index_raw).exists() else b""
        leak_c = {"eval_prompt_in_corpus": [], "eval_prompt_in_index": [], "eval_id_in_corpus": [], "eval_id_in_index": [], "valtest_prompt_in_corpus": [], "valtest_prompt_in_index": [], "valtest_id_in_corpus": [], "valtest_id_in_index": []}
        doc_idset = {str(x.get("doc_id") or "") for x in docs}
        idx_txt = idxraw.decode("utf-8", "ignore")
        idx_tokset = set(re.findall(r"[A-Za-z0-9_-]+", idx_txt))
        for r in ev_rows:
            pr = (r.get("prompt") or "").strip(); rid = str(r.get("id") or "")
            bp = pr.encode("utf-8") if len(pr) >= 12 else None
            if bp and bp in blob: leak_c["eval_prompt_in_corpus"].append((rid, pr[:40]))
            if bp and bp in idxraw: leak_c["eval_prompt_in_index"].append((rid, pr[:40]))
            if rid and len(rid) >= 4:
                if rid in doc_idset: leak_c["eval_id_in_corpus"].append(rid)
                if rid in idx_tokset: leak_c["eval_id_in_index"].append(rid)
        for r in va + te:
            pr = (r.get("prompt") or "").strip(); rid = str(r.get("id") or "")
            bp = pr.encode("utf-8") if len(pr) >= 12 else None
            if bp and bp in blob: leak_c["valtest_prompt_in_corpus"].append((rid, pr[:40]))
            if bp and bp in idxraw: leak_c["valtest_prompt_in_index"].append((rid, pr[:40]))
            if rid and len(rid) >= 4:
                if rid in doc_idset: leak_c["valtest_id_in_corpus"].append(rid)
                if rid in idx_tokset: leak_c["valtest_id_in_index"].append(rid)
        # containment: raw prompt in doc text (already), strip-punct in strip blob, contiguous token3 via TIdx, Q-line, answer strings
        strip_blob = "\n".join(re.sub(r"[\s\.,;:!?\'\"\x60~\-_/\(\)\[\]\{\}<>，。；：！？、（）【】《》“”‘’]+","",(x.get("text") or "").lower()) for x in docs)
        raw_doc_ids = {str(x.get("doc_id") or "") for x in docs}
        g_list = []
        for r in ev_rows:
            pr = (r.get("prompt") or "").strip()
            if pr: g_list.append((str(r.get("id") or ""), pr, "eval"))
        for r in va + te:
            pr = (r.get("prompt") or "").strip()
            if pr: g_list.append((str(r.get("id") or ""), pr, "valtest"))
        for gid, pr, src in g_list:
            if len(pr) < 8: continue
            psp = re.sub(r"[\s\.,;:!?\'\"\x60~\-_/\(\)\[\]\{\}<>，。；：！？、（）【】《》“”‘’]+","",pr.lower())
            if psp and psp in strip_blob: leak_c.setdefault("eval_prompt_strip_in_corpus" if src=="eval" else "valtest_prompt_strip_in_corpus", []).append((gid, pr[:40]))
            ci = _corpus_idx.containing(pr)
            if ci: leak_c.setdefault("eval_prompt_token3_in_corpus" if src=="eval" else "valtest_prompt_token3_in_corpus", []).append((gid, pr[:40], docs[ci[0]].get("doc_id")))
            for qp in ("q: "+pr, "question: "+pr):
                if qp in blob.decode("utf-8","ignore").lower() or re.sub(r"\s+","",qp.lower()) in strip_blob: leak_c.setdefault("eval_prompt_qline_in_corpus" if src=="eval" else "valtest_qline_in_corpus", []).append((gid, pr[:40])); break
        res["leak_counts"] = {k: len(v) for k, v in leak_c.items()}; res["leak_examples"] = {k: v[:4] for k, v in leak_c.items() if v}
        for k, v in leak_c.items():
            if v: res["issues"].append(f"RAG leak {k}: {len(v)} e.g. {v[:3]}")
        # random retrieval deterministic recompute (index doc order = corpus order assumption)
        ran = prompts.get("random_retrieval", [])
        if ran and docs:
            ids_order = [str(d.get("doc_id") or d.get("id")) for d in docs]
            ok = 0; tried = 0; mism = []
            for r in ran[:60]:
                q = r.get("query", ""); got = [str(x) for x in (r.get("context_doc_ids") or [])]
                exp = [ids_order[i] for i in pick_random_docs(q, ids_order, k=min(3, len(ids_order)))]
                tried += 1
                if got == exp[:len(got)] and len(got) <= 3: ok += 1
                elif len(mism) < 4: mism.append((r.get("qid"), got, exp))
            res["random_recompute"] = {"assumption": "seed=fnv1a64(query)^0xA11CE; Go splitmix64 state=returned mixed; idx=x%n; corpus order == index order; stored context_doc_ids is prefix fitting 600B context", "tried": tried, "match": ok, "mismatch_examples": mism}
            if ok < tried: res["warnings"].append(f"random_retrieval recompute matched {ok}/{tried} (prefix)")
        # direct h2mem retrieval vs stored context docs (sample)
        h2mem = Path(args.h2mem); idx = Path(args.index_raw)
        if h2mem.exists() and idx.exists() and full:
            sample = full[:args.sample] if len(full) > args.sample else full
            with tempfile.TemporaryDirectory(prefix="hfxmem_") as td:
                qf = Path(td) / "q.jsonl"; of = Path(td) / "o.jsonl"
                with open(qf, "w", encoding="utf-8") as f:
                    for r in sample: f.write(json.dumps({"qid": r.get("qid"), "query": r.get("query")}, ensure_ascii=False) + "\n")
                r1 = subprocess.run([str(h2mem), "-index", str(idx), "-queries", str(qf), "-topk", "10", "-out", str(of)], capture_output=True, text=True, timeout=300)
                rows2 = jl(of); r2 = subprocess.run([str(h2mem), "-index", str(idx), "-queries", str(qf), "-topk", "10", "-out", str(of) + ".2"], capture_output=True, text=True, timeout=300)
                rows2b = jl(str(of) + ".2")
                def strip_lat(rows):
                    return [{k: v for k, v in r.items() if k != "latency_ms"} for r in rows]
                res["direct_retrieval"] = {"rc": r1.returncode, "n": len(len(rows2)) if False else len(rows2), "deterministic_repeat_excl_latency": (strip_lat(rows2) == strip_lat(rows2b)) if rows2 and rows2b else None}
                if rows2 and sample:
                    byq = {str(x.get("qid")): x for x in rows2}; match = 0; diffex = []
                    for r in sample:
                        got = [str(x.get("doc_id")) for x in (byq.get(str(r.get("qid")), {}).get("hits") or [])][:len(r.get("context_doc_ids") or [])]
                        exp = [str(x) for x in (r.get("context_doc_ids") or [])]
                        if got == exp: match += 1
                        elif len(diffex) < 4: diffex.append((r.get("qid"), got, exp))
                    res["direct_retrieval"]["context_docids_match"] = f"{match}/{len(sample)}"; res["direct_retrieval"]["mismatch_examples"] = diffex
                    ex_tmpl = "Context:\n{context}\n\nQuestion: {prompt}\nAnswer:"
                    cok = aok = 0; cbad = []
                    for r in sample:
                        hits = byq.get(str(r.get("qid")), {}).get("hits") or []
                        ctx_mine = format_context_go(hits, 3, 600)
                        aug_mine = ex_tmpl.replace("{context}", ctx_mine).replace("{prompt}", r.get("query", "")) if ctx_mine else r.get("query", "")
                        if ctx_mine == (r.get("context") or ""): cok += 1
                        elif len(cbad) < 3: cbad.append((r.get("qid"), ctx_mine[:120], (r.get("context") or "")[:120]))
                        if aug_mine == (r.get("augmented_prompt") or ""): aok += 1
                    res["direct_retrieval"]["context_exact_match_vs_fresh_h2mem"] = f"{cok}/{len(sample)}"
                    res["direct_retrieval"]["augmented_prompt_exact_match"] = f"{aok}/{len(sample)}"
                    res["direct_retrieval"]["context_mismatch_examples"] = cbad
                    if cok < len(sample): res["warnings"].append(f"stored contexts != fresh h2mem+native-Context replica for {len(sample)-cok}/{len(sample)}")
                    if aok < len(sample): res["warnings"].append(f"stored augmented_prompt != replica for {len(sample)-aok}/{len(sample)}")
                    if match < len(sample): res["warnings"].append(f"direct h2mem retrieval vs stored contexts matched {match}/{len(sample)}")
                    if res["direct_retrieval"].get("deterministic_repeat_excl_latency") is False: res["issues"].append("h2mem repeat batch differs (excl latency)")
    else:
        res["warnings"].append("RAG corpus jsonl not found; corpus/core checks skipped")
    # answer coverage recompute vs CSV (identity/dialogue keywords & IR/code expected tokens)
    covp = rd / "rag_answer_coverage.csv"
    if covp.exists() and full:
        rep = {(r["dataset"], r["condition"], r["query_type"]): r for r in csv.DictReader(open(covp))}
        # eval keyword golds
        kw = {}
        for f in list((ROOT / "data/eval").glob("*.jsonl")) + list((ROOT / "eval/data").glob("*.jsonl")):
            for r in jl(f):
                rid = str(r.get("id") or r.get("qid")); ks = r.get("expected_contains") or r.get("keywords") or []
                if isinstance(r.get("expected"), list): ks = list(ks) + list(r["expected"])
                elif isinstance(r.get("expected"), str) and r["expected"]: ks = list(ks) + [r["expected"]]
                if r.get("expected") and isinstance(r.get("expected"), dict):
                    e = r["expected"]; ks = list(ks) + [str(e.get("intent"))] if e.get("intent") else list(ks)
                    for st in (e.get("steps") or []):
                        for v in (st.get("args") or {}).values():
                            if isinstance(v, (str, int, float)) and len(str(v)) <= 40: ks.append(str(v))
                if r.get("entrypoint"): ks = list(ks) + [str(r["entrypoint"])]
                kw[rid] = sorted(set(str(k) for k in ks if str(k).strip()))
        def cov_of(rows):
            by = defaultdict(lambda: [0, 0]); byhit = defaultdict(lambda: [0, 0])
            for r in rows:
                qid = str(r.get("qid")); qt = r.get("query_type") or "?"; ks = kw.get(qid, [])
                ctx = r.get("context", "") or ""
                if not ks: continue
                hit = any(norm(k) in norm(ctx) for k in ks)
                by[qt][0] += 1; by[qt][1] += int(hit)
            return by
        rep_cmp = {}
        for c, rows in prompts.items():
            by = cov_of(rows)
            for qt, (n, h) in by.items():
                key = (res["dataset"], c, qt)
                rr = rep.get(key)
                if rr and n:
                    mine = round(100.0 * h / n, 2); repv = round(100.0 * float(rr.get("answer_in_context_rate") or 0), 2)
                    rep_cmp[f"{c}|{qt}"] = {"n": n, "mine": mine, "rep": repv, "diff_pp": round(mine - repv, 2)}
        res["answer_coverage_recompute"] = rep_cmp
    json.dump(res, open(args.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False)[:6500])
if __name__ == "__main__":
    main()
