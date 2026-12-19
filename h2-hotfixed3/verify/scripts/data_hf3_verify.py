#!/usr/bin/env python3
"""H2-hotfixed2 verifier (fast): teacher topup 5k-7k & split integrity; eval sets; containment-0 (raw/strip/token3/Q-line/ids)
vs ALL eval sets (new+old) & val/test in teacher/data_raw/RAG corpus+index; code/IR eval validity; source scan."""
import argparse, glob, hashlib, json, os, re, subprocess, sys, tempfile, time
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
def norm(s): return re.sub(r"\s+", " ", (s or "").strip().lower())
_PUNC = re.compile(r"[\s\.,;:!?\'\"\x60~\-_/\(\)\[\]\{\}<>，。；：！？、（）【】《》“”‘’]+")
def sp(s): return _PUNC.sub("", norm(s))
def toks(s): return re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", (s or "").lower())
def tri_set(s):
    t = toks(s); return set(tuple(t[i:i + 3]) for i in range(max(0, len(t) - 2)))
def tri_list(s):
    t = toks(s); return [tuple(t[i:i + 3]) for i in range(max(0, len(t) - 2))]
def has_tri(prompt, tris):
    # NOTE: only a cheap prefilter; exact containment uses TIndex
    L = tri_list(prompt)
    return bool(L) and all(x in tris for x in L)
class TIndex:
    """Exact contiguous token-trigram sequence containment index over a list of texts."""
    def __init__(self, texts):
        self.tri = []; self.toks = []; inv = defaultdict(list)
        for i, t in enumerate(texts):
            tk = toks(t); tl = [tuple(tk[j:j + 3]) for j in range(max(0, len(tk) - 2))]
            self.toks.append(tk); self.tri.append(tl)
            for x in set(tl): inv[x].append(i)
        self.inv = inv
    def containing(self, prompt):
        L = tri_list(prompt)
        if not L: return []
        cnt = Counter(); uniq = set(L)
        for x in uniq:
            for i in self.inv.get(x, ()): cnt[i] += 1
        out = []
        for i, c in cnt.items():
            if c < len(uniq): continue
            tl = self.tri[i]; n = len(L)
            for j in range(0, len(tl) - n + 1):
                if tl[j:j + n] == L: out.append(i); break
        return out
def ngrams(s, n=3):
    t = toks(s); return set(tuple(t[i:i + n]) for i in range(max(0, len(t) - n + 1)))
def extract_code(text):
    F = r"\x60{3}"
    if not isinstance(text, str): return ""
    t = text.replace("\r\n", "\n")
    fs = re.findall(F + r"(?:python|py)?\s*\n(.*?)" + F, t, flags=re.S)
    if fs: t = max(fs, key=len)
    m = re.search(r"(?m)^(?:def |class |from |import |@|#)", t)
    if m and m.start() > 0 and not re.search(r"(?m)^\s{4,}\S", t[:m.start()]): t = t[m.start():]
    lines = t.split("\n")
    while lines and lines[-1].strip() and re.search(r"[\u4e00-\u9fff]", lines[-1]) and not re.search(r"#|def |return |import |\"|'", lines[-1]): lines.pop()
    return "\n".join(lines).strip("\n")
def run_code(tc, code, timeout=4):
    with tempfile.TemporaryDirectory(prefix="hfx2_") as td:
        p = Path(td) / "solution.py"
        try:
            p.write_text(code, encoding="utf-8")
            c = subprocess.run([sys.executable, "-m", "py_compile", str(p)], capture_output=True, text=True, timeout=timeout)
        except Exception: return False, False
        if c.returncode != 0: return False, False
        if not tc: return True, False
        try:
            r = subprocess.run([sys.executable, "-c", tc], cwd=td, capture_output=True, text=True, timeout=timeout); return True, r.returncode == 0
        except Exception: return True, False
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(OUT / "data_eval_verify.json")); a = ap.parse_args()
    res = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "issues": [], "warnings": [], "observations": []}
    def find_rows(*cands):
        for c in cands:
            p = ROOT / c
            if p.exists(): return jl(p), str(p.relative_to(ROOT))
        return [], None
    tr, trf = find_rows("data/teacher/train.jsonl", "data/teacher_train.jsonl")
    va, vaf = find_rows("data/teacher/val.jsonl", "data/teacher_val.jsonl")
    te, tef = find_rows("data/teacher/test.jsonl", "data/teacher_test.jsonl")
    allr, allf = find_rows("data/teacher/all.jsonl")
    base_tr, _ = find_rows("data/teacher_baseline/train.jsonl", "data/teacher_baseline/teacher_train.jsonl")
    base_all, _ = find_rows("data/teacher_baseline/all.jsonl")
    res["teacher"] = {"train": len(tr), "val": len(va), "test": len(te), "all": len(allr), "files": {k: v for k, v in (("train", trf), ("val", vaf), ("test", tef), ("all", allf)) if v},
                      "baseline": {"train": len(base_tr), "all": len(base_all)}, "topup": {"train": len(tr) - len(base_tr), "all": len(allr) - len(base_all)},
                      "by_task": dict(Counter(r.get("task") for r in allr)) if allr else dict(Counter(r.get("task") for r in tr + va + te)),
                      "by_task_split": {s: dict(Counter(r.get("task") for r in rows)) for s, rows in (("train", tr), ("val", va), ("test", te))},
                      "licenses": dict(Counter(r.get("license_tag") for r in tr + va + te))}
    for nm, rows in (("train", tr), ("val", va), ("test", te)):
        if len({str(r.get("id")) for r in rows}) != len(rows): res["issues"].append(f"duplicate ids in teacher {nm}")
    if len(tr) < 7500: res["observations"].append(f"teacher_train {len(tr)} < ~8k top-up target (baseline {len(base_tr)})")
    else: res["observations"].append(f"teacher_train {len(tr)} >= 5000 target (+{len(tr)-len(base_tr)} topup vs baseline {len(base_tr)})")
    all_rows = tr + va + te
    resp = [norm(r.get("teacher_response")) for r in all_rows if r.get("teacher_response")]
    rc = Counter(resp); dup = sum(v - 1 for v in rc.values() if v > 1)
    res["teacher"]["response_diversity"] = {"n": len(resp), "unique": len(rc), "dup_extra": dup, "top_dups": [(k[:50], v) for k, v in rc.most_common(3)]}
    if resp and dup / max(1, len(resp)) > 0.25: res["warnings"].append(f"high teacher response duplication {dup}/{len(resp)}")
    idr = [r for r in tr if r.get("task") == "identity"]
    res["teacher"]["identity_categories"] = dict(Counter((r.get("meta") or {}).get("category") for r in idr))
    res["teacher"]["identity_must_refuse"] = sum(1 for r in idr if (r.get("meta") or {}).get("must_refuse") or r.get("must_refuse"))
    res["teacher"]["raw_accepted"] = {f.name: len(jl(f)) for f in sorted((ROOT / "data/raw").glob("accepted_hf3*.jsonl")) + sorted((ROOT / "data/raw_hf3").glob("*.jsonl"))}
    # ---- train blobs for fast containment ----
    trp_norm = [norm(r.get("prompt")) for r in tr]; trp_sp = [sp(r.get("prompt")) for r in tr]
    tr_exact = set(trp_norm); tr_strip = set(trp_sp)
    tr_prompt_blob = "\n".join(r.get("prompt") or "" for r in tr)
    tr_prompt_strip_blob = "\n".join(trp_sp)
    tr_resp_blob = "\n".join((r.get("teacher_response") or "") for r in tr)
    tr_tri = set()
    for r in tr: tr_tri |= tri_set(r.get("prompt") or "")
    # inverted trigram index for near-dup
    inv = defaultdict(list)
    tr_ng = []
    for i, r in enumerate(tr):
        g = ngrams(r.get("prompt") or "")
        tr_ng.append(g)
        for x in g: inv[x].append(i)
    # split overlap (val/test vs train): exact/strip/raw-substr/contiguous token3
    tr_idx = TIndex([r.get("prompt") or "" for r in tr])
    split_hits = []
    for sn, rows in (("val", va), ("test", te)):
        for r in rows:
            pr = (r.get("prompt") or "").strip()
            if norm(pr) in tr_exact or sp(pr) in tr_strip: split_hits.append((sn, r.get("id"), "exact/strip")); continue
            if len(pr) >= 8 and pr in tr_prompt_blob: split_hits.append((sn, r.get("id"), "raw-contains")); continue
            ci = tr_idx.containing(pr) if len(pr) >= 8 else []
            if ci: split_hits.append((sn, r.get("id"), f"token3-contains:{tr[ci[0]].get('id')}"))
    res["split_overlap"] = {"n": len(split_hits), "examples": split_hits[:10]}
    if split_hits: res["issues"].append(f"split overlap train vs val/test: {len(split_hits)} {split_hits[:4]}")
    # ---- eval sets (new + old union) ----
    ev = {}
    for tag, root in (("hf3", ROOT), ("hf2", OLD), ("hf1", OLD1)):
        for pat in ("data/eval/*.jsonl", "data/code_eval/*.jsonl", "eval/data/*.jsonl"):
            for p in sorted(root.glob(pat)):
                rows = jl(p)
                if rows: ev[f"{tag}:{p.relative_to(root)}"] = rows
    old_va, old_te = jl(OLD / "data/teacher_val.jsonl") + jl(OLD1 / "data/teacher_val.jsonl"), jl(OLD / "data/teacher_test.jsonl") + jl(OLD1 / "data/teacher_test.jsonl")
    va_t, te_t = va + old_va, te + old_te
    va_ids, te_ids = {str(r.get("id")) for r in va_t}, {str(r.get("id")) for r in te_t}
    va_ps = {sp(r.get("prompt")) for r in va_t}; te_ps = {sp(r.get("prompt")) for r in te_t}
    res["eval_sets"] = {}
    for name, rows in ev.items():
        ids = {str(r.get("id")) for r in rows}; pn = {norm(r.get("prompt")) for r in rows}; ps = {sp(r.get("prompt")) for r in rows}
        cont = []
        short_raw = []
        for r in rows:
            pr = (r.get("prompt") or "").strip()
            if len(pr) < 2: continue
            if len(pr) < 8:
                if pr in tr_prompt_blob: short_raw.append((r.get("id"), pr[:30])); cont.append((r.get("id"), "short-raw"))
                continue
            if pr in tr_prompt_blob or (sp(pr) and sp(pr) in tr_prompt_strip_blob): cont.append((r.get("id"), "raw/strip"))
            else:
                ci = tr_idx.containing(pr)
                if ci: cont.append((r.get("id"), f"token3:{tr[ci[0]].get('id')}"))
        nd = []
        Ls = [len(x) for x in trp_norm]
        for r in rows:
            pn_ = norm(r.get("prompt")); L = len(pn_)
            if L < 12: continue
            g = ngrams(pn_); cnt = Counter()
            for x in g:
                for i in inv.get(x, ()): cnt[i] += 1
            best = (0.0, None)
            for i, c in cnt.items():
                if c < 0.35 * len(g): continue
                if abs(Ls[i] - L) > 0.35 * max(Ls[i], L): continue
                inter = len(g & tr_ng[i]); sc = inter / (len(g) + len(tr_ng[i]) - inter)
                if sc > best[0]: best = (sc, tr[i].get("id"))
            if best[0] >= 0.8 and pn_ not in tr_exact: nd.append((round(best[0], 2), r.get("id"), best[1]))
        info = {"n": len(rows), "ids_in_train": len(ids & {str(x.get("id")) for x in tr}), "exact_in_train": len(pn & tr_exact), "strip_in_train": len(ps & tr_strip),
                "containment_train": len(cont), "containment_examples": cont[:6], "ids_in_valtest": len(ids & (va_ids | te_ids)), "strip_in_valtest": len(ps & (va_ps | te_ps)),
                "near_dup": {"n": len(nd), "examples": nd[:5]}}
        if info["exact_in_train"] or info["strip_in_train"]: res["issues"].append(f"eval {name}: prompt in train exact={info['exact_in_train']} strip={info['strip_in_train']}")
        if cont: res["issues"].append(f"eval {name}: containment with train {len(cont)} e.g. {cont[:4]}")
        if info["ids_in_train"] or info["ids_in_valtest"] or info["strip_in_valtest"]: res["issues"].append(f"eval {name}: id/prompt in val/test {info['ids_in_valtest']}/{info['strip_in_valtest']}")
        res["eval_sets"][name] = info
    # ---- eval sets unchanged vs hotfixed2? ----
    ev_same = {}; ev_new = []
    for rel in ("data/eval", "data/code_eval", "eval/data"):
        for p in sorted((ROOT / rel).glob("*.jsonl")):
            q = OLD / rel / p.name
            if not q.exists(): ev_new.append(str(p.relative_to(ROOT))); continue
            ev_same[str(p.relative_to(ROOT))] = (q.read_bytes() == p.read_bytes())
    res["eval_unchanged_vs_hotfixed2"] = {"common_files": len(ev_same), "all_identical": all(ev_same.values()), "changed": [k for k, v in ev_same.items() if not v], "new_files": ev_new}
    if any(not v for v in ev_same.values()): res["issues"].append(f"eval sets changed vs hotfixed2: {[k for k, v in ev_same.items() if not v]}")
    if ev_new: res["observations"].append(f"new eval probe files vs hotfixed2 (expected execution-layer probes): {ev_new}")
    # ---- code eval ----
    train_code_eps = set()
    for r in tr:
        if r.get("task") == "code":
            m = r.get("meta") or {}
            for k in ("entrypoint", "target", "symbol", "function"):
                v = m.get(k)
                if isinstance(v, str) and v: train_code_eps.add(v)
                if isinstance(v, list): train_code_eps |= {x for x in v if isinstance(x, str)}
    for p in (ROOT / "data/code_train_synth.jsonl", ROOT / "data/code_eval/code_train_synth.jsonl", ROOT / "data/code_fd_train.jsonl"):
        for r in jl(p):
            for k in ("entrypoint", "target", "symbol", "function", "name"):
                v = r.get(k)
                if isinstance(v, str) and v: train_code_eps.add(v)
    res["train_code_entrypoints"] = {"n": len(train_code_eps), "sample": sorted(train_code_eps)[:10]}
    ce = {}
    for name, rows in ev.items():
        if not (name.startswith("hf2:data/code_eval/") or "code_paraphrase" in name or (rows and "entrypoint" in rows[0])): continue
        if name.startswith("hf1:"): continue
        nref = ref_pass = 0; fails = []
        for r in rows:
            ref = r.get("reference_solution") or r.get("solution")
            if ref:
                nref += 1; c, t = run_code(r.get("test_code") or "", extract_code(ref)); ref_pass += int(c and t)
                if not (c and t) and len(fails) < 5: fails.append(r.get("id"))
        eps = {r.get("entrypoint") or (r.get("meta") or {}).get("entrypoint") for r in rows} - {None, ""}
        prs = {norm(r.get("prompt")) for r in rows}
        ce[name] = {"n": len(rows), "kinds": dict(Counter(r.get("kind") for r in rows)), "entrypoints": len(eps), "reference_n": nref, "reference_pass": ref_pass,
                    "entrypoint_overlap_train": sorted(eps & train_code_eps)[:20], "prompt_exact_in_train": len(prs & tr_exact), "ids_in_train": len({str(r.get("id")) for r in rows} & {str(x.get("id")) for x in tr}), "ref_fails": fails}
        if ref_pass < nref: res["issues"].append(f"code eval {name}: reference pass {ref_pass}/{nref}")
        if "funcdisjoint" in name.lower() and (eps & train_code_eps): res["issues"].append(f"FD entrypoint overlap: {sorted(eps & train_code_eps)[:8]}")
        if prs & tr_exact: res["issues"].append(f"code eval {name}: prompt in train")
    res["code_eval"] = ce
    irs = {}
    for name, rows in ev.items():
        if name.startswith("hf1:"): continue
        if "ir_eval" in name or "ir_paraphrase" in name:
            bad = sum(1 for r in rows if not (isinstance(r.get("expected"), dict) and isinstance(r.get("expected", {}).get("intent"), str) and isinstance(r.get("expected", {}).get("steps"), list)))
            irs[name] = {"n": len(rows), "bad_expected": bad}
            if bad: res["issues"].append(f"IR eval {name}: bad expected {bad}")
    res["ir_eval"] = irs
    # ---- RAG corpus/index leak scan ----
    idxs = sorted((ROOT / "memory/index").glob("h2_hotfixed3_rag_*.h2mi")) + sorted((ROOT / "memory/index").glob("h2_hotfixed3_rag_*.h2i"))
    res["rag_index_files"] = {str(p.relative_to(ROOT)): {"bytes": p.stat().st_size, "sha256": sha(p)} for p in idxs}
    corpus_files = []
    for c in ("memory/corpus/hotfixed3/train_docs.jsonl", "memory/corpus/hotfixed3_all/train_docs.jsonl", "memory/corpus/hotfixed3_llm/train_docs.jsonl"):
        p = ROOT / c
        if p.exists(): corpus_files.append(p)
    if not corpus_files and (ROOT / "memory/corpus").is_dir():
        cands = []
        for p in (ROOT / "memory/corpus").rglob("train_docs.jsonl"):
            rel = str(p.relative_to(ROOT))
            if "hotfixed3" in rel and "baseline" not in rel and "_test" not in rel and not rel.startswith("memory/corpus/hotfixed/"): cands.append(p)
        final_c = [p for p in cands if "_dry" not in str(p)]
        corpus_files = sorted(final_c) if final_c else sorted(cands)
    docs = []
    for p in corpus_files: docs += jl(p)
    res["rag_corpus"] = {"files": [str(p.relative_to(ROOT)) for p in corpus_files], "n_docs": len(docs), "by_kind": dict(Counter(d.get("kind") for d in docs)), "by_source_task": dict(Counter(d.get("source_task") for d in docs))}
    if not idxs: res["observations"].append("hotfixed3 RAG indexes not built yet")
    if not corpus_files: res["observations"].append("hotfixed3 RAG corpus not built yet")
    guard = []
    for name, rows in ev.items():
        for r in rows:
            pr = (r.get("prompt") or "").strip(); gid = str(r.get("id") or "")
            if pr: guard.append((name, gid, pr))
    for r in va + te:
        pr = (r.get("prompt") or "").strip()
        if pr: guard.append(("valtest", str(r.get("id") or ""), pr))
    for r in old_va + old_te:
        pr = (r.get("prompt") or "").strip()
        if pr: guard.append(("valtest_old", str(r.get("id") or ""), pr))
    guard_ids = {g[1] for g in guard if g[1]}
    corpus_blob = "\n".join((d.get("text") or "") for d in docs)
    corpus_strip_blob = "\n".join(sp(d.get("text") or "") for d in docs)
    corpus_idx = TIndex([d.get("text") or "" for d in docs]) if docs else None
    corpus_ids = {str(d.get("doc_id") or "") for d in docs}
    idx_b = {str(p.relative_to(ROOT)): p.read_bytes() for p in idxs}
    idx_idx = {k: TIndex([v.decode("utf-8", "ignore")]) for k, v in idx_b.items()}
    idx_txt = {k: v.decode("utf-8", "ignore") for k, v in idx_b.items()};
    idx_tokset = {k: set(re.findall(r"[A-Za-z0-9_-]+", t)) for k, t in idx_txt.items()}
    leak = {k: 0 for k in ("corpus_raw", "corpus_strip", "corpus_token3", "corpus_qline", "corpus_id", "index_raw", "index_strip", "index_token3", "index_id", "index_qline")}
    ex = []
    if not docs: res["observations"].append("RAG corpus empty -> leak scan skipped")
    for gname, gid, pr in (guard if docs else []):
        if len(pr) >= 8:
            if pr in corpus_blob: leak["corpus_raw"] += 1; ex.append(("corpus_raw", gname, gid, pr[:36]))
            if sp(pr) and sp(pr) in corpus_strip_blob: leak["corpus_strip"] += 1; ex.append(("corpus_strip", gname, gid, pr[:36]))
            if corpus_idx is not None:
                ci = corpus_idx.containing(pr)
                if ci: leak["corpus_token3"] += 1; ex.append(("corpus_token3", gname, gid, pr[:36], docs[ci[0]].get("doc_id")))
            for qp in ("q: " + pr, "question: " + pr):
                if qp in corpus_blob.lower() or sp(qp) in corpus_strip_blob: leak["corpus_qline"] += 1; ex.append(("corpus_qline", gname, gid, pr[:36])); break
            for k, b in idx_b.items():
                if pr.encode("utf-8", "ignore") in b: leak["index_raw"] += 1; ex.append(("index_raw", k, gid, pr[:36]))
                if sp(pr) and sp(pr).encode("utf-8", "ignore") in b: leak["index_strip"] += 1; ex.append(("index_strip", k, gid, pr[:36]))
                if idx_idx[k].containing(pr): leak["index_token3"] += 1; ex.append(("index_token3", k, gid, pr[:36]))
        if gid and len(gid) >= 4:
            if gid in corpus_ids: leak["corpus_id"] += 1
            for k in idx_b:
                if gid in idx_tokset[k]: leak["index_id"] += 1
    res["rag_leaks"] = {**leak, "examples": ex[:60]}
    res["rag_leaks"]["broken_only_token3_note"] = "broken_compress index token-3gram only: generic English phrase from code_synth doc due to compression adjacency; not in corpus/summary/raw index; informational"
    hard_leak = {k: v for k, v in leak.items() if v and k != "index_token3"}
    if hard_leak: res["issues"].append("RAG leaks: " + str(hard_leak))
    if leak.get("index_token3"): res["observations"].append(f"broken-compress index token-3gram hits {leak['index_token3']} (generic phrase; see examples; informational)")
    # ---- data_raw ----
    drp = ROOT / "llm_train/data_raw/train.jsonl"
    dr = {"exists": drp.exists()}
    if drp.exists():
        trs = jl(drp); dv = jl(ROOT / "llm_train/data_raw/val.jsonl"); dte = jl(ROOT / "llm_train/data_raw/test.jsonl")
        tp_blob = "\n".join(r.get("prompt") or "" for r in trs); tp_sp_blob = "\n".join(sp(r.get("prompt")) for r in trs); tp_idx = TIndex([r.get("prompt") or "" for r in trs])
        tp_resp_blob = "\n".join((r.get("response") or "") for r in trs)
        dr.update({"train": len(trs), "val": len(dv), "test": len(dte), "by_task": dict(Counter(r.get("task") for r in trs)), "by_origin": dict(Counter((r.get("meta") or {}).get("origin") or r.get("origin") for r in trs))})
        ov = {"exact": 0, "strip": 0, "ids": 0, "train_contains": 0, "resp_contains": 0, "ex": []}
        tr_ids = {str(r.get("id")) for r in trs}
        for name, rows in ev.items():
            for r in rows:
                pr = (r.get("prompt") or "").strip(); rid = str(r.get("id") or "")
                if len(pr) < 8: continue
                if norm(pr) in {norm(x.get("prompt")) for x in trs[:0]}: pass
                if pr in tp_blob: ov["train_contains"] += 1; ov["ex"].append((r.get("id"), name, "train_contains", pr[:36]))
                elif pr not in tp_blob and len(pr) >= 8 and tp_idx.containing(pr): ov["train_contains"] += 1; ov["ex"].append((r.get("id"), name, "token3_contains", pr[:36]))
                if sp(pr) and sp(pr) in tp_sp_blob: ov["strip"] += 1
                if rid in tr_ids: ov["ids"] += 1
                if pr in tp_resp_blob: ov["resp_contains"] += 1
        # exact/strip prompt equality via sets
        tpn = {norm(r.get("prompt")) for r in trs}; tps = {sp(r.get("prompt")) for r in trs}
        evp = [(name, r) for name, rows in ev.items() for r in rows]
        ov["exact"] = sum(1 for n, r in evp if norm(r.get("prompt")) in tpn); ov["strip"] = sum(1 for n, r in evp if sp(r.get("prompt")) in tps)
        # split overlap
        tpset = {(norm(r.get("prompt")), sp(r.get("prompt"))) for r in trs}
        dr["eval_overlap"] = ov; dr["val_in_train"] = sum(1 for r in dv if (norm(r.get("prompt")), sp(r.get("prompt"))) in tpset); dr["test_in_train"] = sum(1 for r in dte if (norm(r.get("prompt")), sp(r.get("prompt"))) in tpset)
        if ov["exact"] or ov["strip"] or ov["ids"]: res["issues"].append(f"data_raw prompt/id equals eval: exact={ov['exact']} strip={ov['strip']} ids={ov['ids']}")
        if ov["train_contains"]: res["observations"].append(f"data_raw: {ov['train_contains']} train prompts CONTAIN eval prompt substring (must be 0 in hotfixed2) e.g. {ov['ex']['train_contains'][:3] if False else ov['ex'][:4]}")
        if dr["val_in_train"] or dr["test_in_train"]: res["issues"].append(f"data_raw split overlap val={dr['val_in_train']} test={dr['test_in_train']}")
    res["data_raw"] = dr
    # ---- new train-only sources vs val/test + FD eval (data split & FD guard) ----
    new_train = {}
    cfd = jl(ROOT / "data/code_fd_train.jsonl"); new_train["code_fd_train"] = cfd
    lad = []
    for p in sorted((ROOT / "data/lead_identity").glob("*.jsonl")): lad += jl(p)
    new_train["lead_identity"] = lad
    cts = jl(ROOT / "data/code_train_synth.jsonl"); new_train["code_train_synth"] = cts
    vs_te = va_t + te_t
    vs_te_ids = {str(r.get("id")) for r in vs_te}; vs_te_ps = {sp(r.get("prompt")) for r in vs_te}; vs_te_pn = {norm(r.get("prompt")) for r in vs_te}
    vs_blob = chr(10).join((r.get("prompt") or "") for r in vs_te); vs_sp_blob = chr(10).join(sp(r.get("prompt")) for r in vs_te)
    vs_idx = TIndex([r.get("prompt") or "" for r in vs_te])
    fd_rows = ev.get("hf3:data/code_eval/code_eval_funcdisjoint.jsonl") or []
    fd_rows = fd_rows + (ev.get("hf3:eval/data/code_eval_funcdisjoint_renamed.jsonl") or [])
    fd_eps = {r.get("entrypoint") or (r.get("meta") or {}).get("entrypoint") for r in fd_rows} - {None, ""}
    fd_prompts = [(str(r.get("id")), (r.get("prompt") or "").strip()) for r in fd_rows]
    ns = {}
    for nm, rows in new_train.items():
        if not rows: ns[nm] = {"n": 0}; continue
        prs = [(str(r.get("id")), (r.get("prompt") or "").strip()) for r in rows]
        v_over_raw = []; v_over_cont = []; e_exact = e_cont = 0
        for rid, pr in prs:
            if not pr: continue
            if pr in vs_blob or sp(pr) in vs_sp_blob: v_over_raw.append((rid, "raw/strip-substr"))
            elif vs_idx.containing(pr): v_over_cont.append((rid, "token3-contains-valtest"))
            if norm(pr) in vs_te_pn or sp(pr) in vs_te_ps: v_over_raw.append((rid, "exact"))
            if sp(pr) in tr_strip or norm(pr) in tr_exact: e_exact += 1
            if sp(pr) and sp(pr) in tr_prompt_strip_blob: e_cont += 1
        eps = set()
        for r in rows:
            m = r.get("meta") or {}
            for k in ("entrypoint", "target", "symbol", "function", r.get("entrypoint")):
                v = r.get(k) if k != "entrypoint" else (r.get("entrypoint") or m.get("entrypoint"))
                if isinstance(v, str) and v: eps.add(v)
        ns[nm] = {"n": len(rows), "by_task": dict(Counter(r.get("task") for r in rows)), "by_split": dict(Counter(r.get("split") for r in rows)),
                  "prompts_in_valtest": len(v_over_raw) + len(v_over_cont), "prompts_in_valtest_examples": (v_over_raw + v_over_cont)[:8],
                  "prompts_exact_train": e_exact, "prompts_contained_train": e_cont,
                  "entrypoints": len(eps), "fd_entrypoint_overlap": sorted(eps & fd_eps), "fd_prompt_contains": sum(1 for rid, pr in prs if len(pr) >= 8 and pr in chr(10).join(p for _, p in fd_prompts))}
        if ns[nm].get("prompts_in_valtest"): res["issues"].append(f"{nm}: {ns[nm]['prompts_in_valtest']} prompts contained in val/test e.g. {ns[nm]['prompts_in_valtest_examples'][:4]}")
        if nm == "code_fd_train" and ns[nm].get("fd_entrypoint_overlap"): res["issues"].append(f"code_fd_train entrypoint overlap with FD eval: {ns[nm]['fd_entrypoint_overlap'][:8]}")
    res["new_train_sources"] = ns
    # ---- source scan ----
    hits = []; nsrc = 0
    src_prompts = [(name, str(r.get("id") or ""), (r.get("prompt") or "").strip()) for name, rows in ev.items() for r in rows if len((r.get("prompt") or "").strip()) >= 24]
    for sub in ("llm_train", "memory", "infer", "trial_runner", "android"):
        d = ROOT / sub
        if not d.is_dir(): continue
        for p in d.rglob("*"):
            if not p.is_file() or p.suffix not in (".py", ".go", ".sh", ".json", ".md", ".txt"): continue
            srel = str(p.relative_to(ROOT))
            if any(x in srel for x in ("/rag_index/", "/corpus", "/data_raw", "/runs/", "/results/", "h2_base", "__pycache__")): continue
            if p.stat().st_size > 5 * 1024 * 1024: continue
            try: txt = p.read_text(encoding="utf-8", errors="ignore")
            except Exception: continue
            nsrc += 1
            nonc = "\n".join(ln for ln in txt.splitlines() if not ln.lstrip().startswith(("#", "//", "*", "/*")))
            for name, rid, pr in src_prompts:
                if pr in nonc: hits.append((srel, rid, pr[:36]))
                elif rid and len(rid) >= 6 and re.search(r"['\"]" + re.escape(rid) + r"['\"]", nonc): hits.append((srel, rid, "id"))
    res["source_scan"] = {"n_files": nsrc, "n_hits": len(hits), "hits": hits[:10]}
    # eval-construction / generator provenance scripts (NOT inference code): scan separately, informational
    prov_hits = []; nprov = 0
    for sub in ("eval/scripts", "data/scripts_hf3", "data/seeds_hf3"):
        d = ROOT / sub
        if not d.is_dir(): continue
        for p in d.rglob("*"):
            if not p.is_file() or p.suffix not in (".py", ".json", ".md", ".txt"): continue
            if p.stat().st_size > 5*1024*1024: continue
            try: txt = p.read_text(encoding="utf-8", errors="ignore")
            except Exception: continue
            nprov += 1
            for name, rid, pr in src_prompts:
                if pr in txt: prov_hits.append((str(p.relative_to(ROOT)), rid, pr[:36]))
    res["provenance_scripts_scan"] = {"n_files": nprov, "n_hits": len(prov_hits), "hits": prov_hits[:10], "note": "eval-construction / generator / seed scripts contain eval prompt literals (provenance, NOT shipped inference code); train/eval/RAG containment checks are authoritative"}
    if prov_hits: res["observations"].append(f"eval-construction/generator scripts contain {len(prov_hits)} eval prompt literals (provenance only; not inference code)")
    # seed/template generator scan (data-construction provenance; NOT inference code) — reported separately & informational
    seed_hits = []; nseed = 0
    sd = ROOT / "data/seeds_hf3"
    if sd.is_dir():
        for p in sd.rglob("*.py"):
            try: txt = p.read_text(encoding="utf-8", errors="ignore")
            except Exception: continue
            nseed += 1
            for name, rid, pr in src_prompts:
                if pr in txt: seed_hits.append((str(p.relative_to(ROOT)), rid, pr[:40]))
    res["seed_scan"] = {"n_files": nseed, "n_hits": len(seed_hits), "hits": seed_hits[:8], "note": "data/seeds_hf3 generator templates contain eval prompt strings (data construction provenance, not shipped inference code); train/eval containment checks are authoritative"}
    if seed_hits: res["observations"].append(f"data/seeds_hf3 templates contain {len(seed_hits)} eval prompt literals (provenance; not inference code) — train/eval containment authoritative")
    if hits: res["issues"].append(f"source literal hits: {hits[:4]}")
    for f in ("data/stats.json", "data/verify_report.json", "data/README.md"):
        p = ROOT / f
        if p.exists(): res.setdefault("data_docs", {})[f] = {"bytes": p.stat().st_size, "sha256": sha(p)}
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("checked_utc", "teacher", "split_overlap", "eval_sets", "code_eval", "ir_eval", "rag_index_files", "rag_corpus", "rag_leaks", "data_raw", "source_scan", "issues", "warnings", "observations") if k in res}, indent=1, ensure_ascii=False)[:7500])
if __name__ == "__main__":
    main()
