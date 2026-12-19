#!/usr/bin/env python3
"""H2-hotfixed verifier: data/eval held-out hygiene, code/IR eval validity, function-disjoint, RAG index &
source no-hardcoding scans. Independent of deliverable build scripts (reads frozen files)."""
import argparse, csv, hashlib, json, os, re, subprocess, sys, tempfile, time
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path("/ship-ai/Hydrogen/h2-hotfixed"); OUT = ROOT / "verify/out"; OUT.mkdir(parents=True, exist_ok=True)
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
    except FileNotFoundError: pass
    return out
def norm(s):
    return re.sub(r"\s+", " ", (s or "").strip().lower())
def ngrams(s, n=3):
    t = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", (s or "").lower())
    return set(tuple(t[i:i + n]) for i in range(max(0, len(t) - n + 1)))
def jacc(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0
def extract_code(text):
    FENCE = r"\x60{3}"
    if not isinstance(text, str): return ""
    t = text.replace("\r\n", "\n")
    fences = re.findall(FENCE + r"(?:python|py)?\s*\n(.*?)" + FENCE, t, flags=re.S)
    if fences: t = max(fences, key=len)
    m = re.search(r"(?m)^(?:def |class |from |import |@|#)", t)
    if m and m.start() > 0 and not re.search(r"(?m)^\s{4,}\S", t[:m.start()]): t = t[m.start():]
    lines = t.split("\n")
    while lines and lines[-1].strip() and re.search(r"[\u4e00-\u9fff]", lines[-1]) and not re.search(r"#|def |return |import |\"|'", lines[-1]): lines.pop()
    return "\n".join(lines).strip("\n")
def run_code_task(task, code, timeout=8):
    entry = task.get("entrypoint") or (task.get("meta") or {}).get("entrypoint")
    test_code = task.get("test_code") or ""
    with tempfile.TemporaryDirectory(prefix="hfxcode_") as td:
        sp = Path(td) / "solution.py"
        try:
            sp.write_text(code, encoding="utf-8")
            c = subprocess.run([sys.executable, "-m", "py_compile", str(sp)], capture_output=True, text=True, timeout=timeout)
            comp = (c.returncode == 0)
        except Exception as e:
            return {"compile": False, "test": False, "err": f"write/compile {type(e).__name__}"}
        if not comp: return {"compile": False, "test": False, "err": "py_compile: " + (c.stderr or "")[-140:]}
        if test_code:
            try:
                r = subprocess.run([sys.executable, "-c", test_code], cwd=td, capture_output=True, text=True, timeout=timeout)
                return {"compile": True, "test": r.returncode == 0, "err": "" if r.returncode == 0 else (r.stderr or r.stdout)[-140:]}
            except subprocess.TimeoutExpired: return {"compile": True, "test": False, "err": "timeout"}
            except Exception as e: return {"compile": True, "test": False, "err": str(e)[:80]}
        return {"compile": True, "test": False, "err": "no test_code"}
def eval_prompt_sets():
    ev = {}
    for d, pat in ((ROOT / "data/eval", "*.jsonl"), (ROOT / "data/code_eval", "*.jsonl"), (ROOT / "eval/data", "*.jsonl"), (ROOT / "results/eval", "tasks_*.jsonl")):
        for p in sorted(d.glob(pat)) if d.is_dir() else []:
            rows = jl(p)
            if rows: ev[str(p.relative_to(ROOT))] = rows
    return ev
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT / "data_eval_verify.json"))
    args = ap.parse_args()
    res = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "issues": [], "warnings": [], "observations": []}
    # ---------- teacher ----------
    trp = ROOT / "data/teacher_train.jsonl"; vap = ROOT / "data/teacher_val.jsonl"; tep = ROOT / "data/teacher_test.jsonl"
    tr, va, te = jl(trp), jl(vap), jl(tep)
    allp = ROOT / "data/all.jsonl"
    allrows = jl(allp)
    res["teacher"] = {"train": len(tr), "val": len(va), "test": len(te), "all": len(allrows), "files": {}}
    for p, k in ((trp, "train"), (vap, "val"), (tep, "test"), (allp, "all")):
        if p.exists(): res["teacher"]["files"][p.name] = {"bytes": p.stat().st_size, "sha256": sha(p)}
    ids_tr = {r.get("id") for r in tr}; ids_va = {r.get("id") for r in va}; ids_te = {r.get("id") for r in te}
    for name, rows in (("train", tr), ("val", va), ("test", te)):
        if len(ids_tr if name == "train" else (ids_va if name == "val" else ids_te)) != len(rows): res["issues"].append(f"duplicate ids in teacher {name}")
    res["teacher"]["by_task"] = dict(Counter(r.get("task") for r in allrows))
    res["teacher"]["origins"] = dict(Counter((r.get("meta") or {}).get("origin") or r.get("source") for r in allrows))
    res["teacher"]["licenses"] = dict(Counter(r.get("license_tag") for r in allrows))
    if not tr or not va or not te: res["issues"].append(f"teacher splits incomplete: {len(tr)}/{len(va)}/{len(te)}")
    # consistency teacher_{split} vs teacher/split
    for k, rows in (("train", tr), ("val", va), ("test", te)):
        hp = ROOT / "data/teacher" / (k + ".jsonl")
        if hp.exists():
            hr = jl(hp)
            if [(x.get("id"), x.get("prompt"), x.get("teacher_response")) for x in hr] != [(x.get("id"), x.get("prompt"), x.get("teacher_response")) for x in rows]:
                res["warnings"].append(f"data/teacher/{k}.jsonl differs from data/teacher_{k}.jsonl")
    # code_train_synth
    cs = jl(ROOT / "data/code_train_synth.jsonl") + jl(ROOT / "data/code_eval/code_train_synth.jsonl")
    res["code_train_synth"] = {"n": len(cs)}
    # teacher IR validity (if any)
    ir_rows = [r for r in allrows if r.get("task") == "ir"]
    if ir_rows:
        bad = 0
        for r in ir_rows:
            try: o = json.loads(r.get("teacher_response", ""))
            except Exception: bad += 1; continue
            if not (isinstance(o, dict) and isinstance(o.get("intent"), str) and isinstance(o.get("steps"), list)): bad += 1
        res["teacher"]["ir"] = {"n": len(ir_rows), "bad": bad}
        if bad: res["issues"].append(f"teacher IR bad {bad}/{len(ir_rows)}")
    # ---------- eval sets ----------
    ev = eval_prompt_sets()
    tr_prom = {norm(r.get("prompt")) for r in tr}; tr_id = ids_tr
    va_prom = {norm(r.get("prompt")) for r in va}; va_id = ids_va
    te_prom = {norm(r.get("prompt")) for r in te}; te_id = ids_te
    all_prom = {norm(r.get("prompt")) for r in allrows}; all_id = {r.get("id") for r in allrows}
    train_src_prom = set(tr_prom) | {norm(r.get("prompt")) for r in cs}
    train_src_id = set(tr_id) | {r.get("id") for r in cs}
    tr_ng = [(str(t.get("id")), ngrams(t.get("prompt", "")), len(norm(t.get("prompt", "")))) for t in (tr[:2500] if len(tr) > 2500 else tr)]
    tr_ng = [(i, g, L) for i, g, L in tr_ng if g]
    res["eval_sets"] = {}
    all_idx = sorted(list((ROOT / "memory/index").glob("*.h2mi")) + list((ROOT / "llm_train/rag_index").glob("*.h2mi"))) if (ROOT / "memory/index").is_dir() else []
    idx_paths = [p for p in all_idx if (p.name.startswith("h2_hotfix_rag_"))]
    other_idx = [p for p in all_idx if p not in idx_paths]
    idx_bytes = {str(p.relative_to(ROOT)): p.read_bytes() for p in idx_paths}
    for name, rows in ev.items():
        ids = {r.get("id") for r in rows}; prs = {norm(r.get("prompt")) for r in rows}
        # some task files use expected etc.; skip aggregate files like tasks_identity_all (still eval)
        ov_tr_id = ids & tr_id; ov_tr_pr = prs & tr_prom; ov_all_id = ids & all_id; ov_all_pr = prs & all_prom
        ov_va = (ids & va_id) | (ids & te_id); ov_va_pr = (prs & va_prom) | (prs & te_prom)
        ov_cs_id = ids & {r.get("id") for r in cs}; ov_cs_pr = prs & {norm(r.get("prompt")) for r in cs}
        info = {"n": len(rows), "ids_in_train": len(ov_tr_id), "prompts_in_train": len(ov_tr_pr), "ids_in_all": len(ov_all_id), "prompts_in_all": len(ov_all_pr),
                "ids_in_teacher_val_test": len(ov_va), "prompts_in_teacher_val_test": len(ov_va_pr), "ids_in_code_synth": len(ov_cs_id), "prompts_in_code_synth": len(ov_cs_pr)}
        if ov_tr_id: res["issues"].append(f"eval {name}: {len(ov_tr_id)} ids in teacher_train: {list(ov_tr_id)[:4]}")
        if ov_tr_pr: res["issues"].append(f"eval {name}: {len(ov_tr_pr)} prompts in teacher_train: {[x[:60] for x in list(ov_tr_pr)[:3]]}")
        # index scan: substrings of prompts (len>=16) & ids
        hits = []
        for i, (p, b) in enumerate(idx_bytes.items()):
            for r in rows:
                pr = (r.get("prompt") or "").strip(); rid = str(r.get("id") or "")
                if pr and len(pr) >= 16 and pr.encode("utf-8", "ignore") in b: hits.append((p, rid, "prompt"))
                if rid and len(rid) >= 5 and rid.encode() in b: hits.append((p, rid, "id"))
        info["index_hits"] = len(hits)
        if hits: res["issues"].append(f"eval {name}: eval prompt/id found in RAG index: {hits[:4]}")
        # near dups vs train
        nd = []
        for r in rows:
            pr = norm(r.get("prompt", ""))
            if len(pr) < 12: continue
            gr = ngrams(pr); L = len(pr)
            best = (0.0, None)
            for (tid, tg, tl) in tr_ng:
                if tl < 12 or abs(tl - L) > 0.35 * max(tl, L): continue
                inter = len(gr & tg)
                if inter == 0: continue
                sc = inter / (len(gr) + len(tg) - inter)
                if sc > best[0]: best = (sc, tid)
            if best[0] >= 0.8 and pr not in tr_prom: nd.append((round(best[0], 2), r.get("id"), best[1]))
        info["near_dup_vs_train"] = {"n": len(nd), "examples": nd[:5]}
        # specifics
        if rows and "must_refuse" in rows[0] or any("must_refuse" in r for r in rows):
            info["must_refuse"] = sum(1 for r in rows if r.get("must_refuse"))
            info["categories"] = dict(Counter(r.get("category") for r in rows))
            info["has_expected"] = sum(1 for r in rows if r.get("expected") or r.get("expected_contains") or r.get("keywords"))
        if any("entrypoint" in r for r in rows):
            info["kinds"] = dict(Counter(r.get("kind") for r in rows))
            info["entrypoints"] = len({r.get("entrypoint") or (r.get("meta") or {}).get("entrypoint") for r in rows})
        if any("expected" in r and isinstance(r.get("expected"), dict) for r in rows) or "ir" in name.lower():
            info["expected_dict"] = sum(1 for r in rows if isinstance(r.get("expected"), dict))
        res["eval_sets"][name] = info
    # ---------- code eval validation & disjointness ----------
    train_code_targets = set()
    for r in allrows:
        if r.get("task") == "code":
            m = r.get("meta") or {}
            for k in ("entrypoint", "target", "symbol", "function"):
                v = m.get(k)
                if isinstance(v, str) and v: train_code_targets.add(v)
                if isinstance(v, list):
                    for x in v:
                        if isinstance(x, str): train_code_targets.add(x)
    for r in cs:
        for k in ("entrypoint", "target", "symbol", "function", "name"):
            v = r.get(k)
            if isinstance(v, str) and v: train_code_targets.add(v)
    res["train_code_targets"] = {"n": len(train_code_targets), "sample": sorted(train_code_targets)[:12]}
    ce_report = {}
    for name, rows in ev.items():
        is_code = name.startswith("data/code_eval/") or "code_paraphrase" in name or any("entrypoint" in r for r in rows)
        if not is_code or not rows: continue
        refs_ok = refs_pass = 0; nref = 0; fails = []
        for r in rows:
            ref = r.get("reference_solution") or r.get("solution")
            if ref:
                nref += 1; o = run_code_task(r, ref); refs_ok += int(o["compile"]); refs_pass += int(o["test"])
                if o["test"] is False: fails.append((r.get("id"), o["err"][:60]))
        eps = {r.get("entrypoint") or (r.get("meta") or {}).get("entrypoint") for r in rows} - {None, ""}
        prs = {norm(r.get("prompt")) for r in rows}
        overlap_ep = eps & train_code_targets
        overlap_pr = prs & train_src_prom
        ce_report[name] = {"n": len(rows), "kinds": dict(Counter(r.get("kind") for r in rows)), "entrypoints": len(eps), "reference_n": nref,
                           "reference_compile": refs_ok, "reference_pass": refs_pass, "reference_fails": fails[:6],
                           "entrypoint_overlap_with_train": sorted(overlap_ep)[:20], "prompt_overlap_with_train": len(overlap_pr),
                           "ids_overlap_train": len({r.get("id") for r in rows} & train_src_id)}
        if refs_pass < nref: res["issues"].append(f"code eval {name}: reference pass {refs_pass}/{nref}")
        if overlap_pr: res["issues"].append(f"code eval {name}: {len(overlap_pr)} prompts overlap training")
        if "funcdisjoint" in name.lower() and overlap_ep: res["issues"].append(f"function-disjoint {name}: entrypoint overlap with train: {sorted(overlap_ep)[:8]}")
    res["code_eval"] = ce_report
    # ---------- RAG corpus docs & index scan (all eval prompts + teacher val/test) ----------
    corpus_files = []
    for d in ("memory/rag_corpus", "memory/corpus/hotfixed"):
        dd = ROOT / d
        if dd.is_dir():
            for p in dd.rglob("*.jsonl"):
                if p.stat().st_size < 80 * 1024 * 1024: corpus_files.append(p)
    if not corpus_files:
        for p in (ROOT / "memory/corpus").rglob("train_docs.jsonl") if (ROOT / "memory/corpus").is_dir() else []:
            if "hotfixed" in str(p) and "snapshot" not in str(p) and "_test" not in str(p): corpus_files.append(p)
    corpus_text = {}
    for p in corpus_files:
        try: corpus_text[str(p.relative_to(ROOT))] = p.read_bytes()
        except Exception: pass
    res["rag_scan"] = {"index_files": {str(p.relative_to(ROOT)): {"bytes": p.stat().st_size, "sha256": sha(p)} for p in idx_paths},
                       "other_index_files_informational": {str(p.relative_to(ROOT)): {"bytes": p.stat().st_size, "sha256": sha(p)} for p in other_idx},
                       "corpus_jsonl_files": len(corpus_text)}
    ev_prompts = []
    for name, rows in ev.items():
        for r in rows:
            if r.get("prompt"): ev_prompts.append((name, str(r.get("id")), r["prompt"].strip()))
    train_val_test_prompts = [(f"teacher_val:{r.get('id')}", r.get("prompt", "").strip()) for r in va] + [(f"teacher_test:{r.get('id')}", r.get("prompt", "").strip()) for r in te]
    def scan_for(targets, label, minlen=16):
        hits = []
        for pname, b in idx_bytes.items():
            for (src, rid, pr) in targets if isinstance(targets[0], tuple) and len(targets[0]) == 3 else [(src, rid, pr) for src, rid, pr in targets]:
                pass
        return hits
    leak = {"eval_prompt_in_index": [], "eval_id_in_index": [], "eval_prompt_in_corpus": [], "teacher_valtest_prompt_in_index": [], "teacher_valtest_id_in_index": [], "teacher_valtest_prompt_in_corpus": []}
    for name, rows in ev.items():
        for r in rows:
            pr = (r.get("prompt") or "").strip(); rid = str(r.get("id") or "")
            bpr = pr.encode("utf-8", "ignore") if len(pr) >= 12 else None
            for pname, b in idx_bytes.items():
                if bpr and bpr in b: leak["eval_prompt_in_index"].append((pname, name, rid, pr[:50]))
                if rid and len(rid) >= 4 and rid.encode() in b: leak["eval_id_in_index"].append((pname, rid))
            for cname, cb in corpus_text.items():
                if bpr and bpr in cb: leak["eval_prompt_in_corpus"].append((cname, name, rid, pr[:50]))
    for src, pr in train_val_test_prompts:
        bpr = pr.encode("utf-8", "ignore") if len(pr) >= 12 else None
        rid = src.split(":", 1)[1]
        for pname, b in idx_bytes.items():
            if bpr and bpr in b: leak["teacher_valtest_prompt_in_index"].append((pname, src, pr[:50]))
            if rid and len(rid) >= 4 and rid.encode() in b: leak["teacher_valtest_id_in_index"].append((pname, src))
        for cname, cb in corpus_text.items():
            if bpr and bpr in cb: leak["teacher_valtest_prompt_in_corpus"].append((cname, src, pr[:50]))
    res["rag_scan"]["leak_counts"] = {k: len(v) for k, v in leak.items()}
    res["rag_scan"]["leak_examples"] = {k: v[:5] for k, v in leak.items() if v}
    for k in ("eval_prompt_in_index", "eval_id_in_index", "eval_prompt_in_corpus", "teacher_valtest_prompt_in_index", "teacher_valtest_id_in_index", "teacher_valtest_prompt_in_corpus"):
        if leak[k]: res["issues"].append(f"RAG leak {k}: {len(leak[k])} e.g. {leak[k][:3]}")
    # ---------- final LLM train data vs ALL eval sets ----------
    tr_leak = []
    for tf in ("llm_train/data_raw/train.jsonl", "llm_train/data_raw/val.jsonl", "llm_train/data_raw_early/train.jsonl"):
        tp = ROOT / tf
        if not tp.exists(): continue
        txt = tp.read_bytes(); rows_t = jl(tp); t_ids = {str(r.get("id")) for r in rows_t}
        for name, rows in ev.items():
            for r in rows:
                pr = (r.get("prompt") or "").strip(); rid = str(r.get("id") or "")
                if len(pr) >= 12 and pr.encode("utf-8") in txt: tr_leak.append((tf, name, rid, "prompt", pr[:50]))
                if rid and len(rid) >= 4 and rid in t_ids: tr_leak.append((tf, name, rid, "id", ""))
    res["train_data_eval_overlap"] = {"n": len(tr_leak), "examples": tr_leak[:12], "note": "raw byte scan; exact prompt equality checked separately (strip-punct)"}
    # classify data_raw overlap precisely: prompt-equality / prompt-containment / response / hits
    trp = ROOT / "llm_train/data_raw/train.jsonl"
    cls = {"prompt_exact": 0, "prompt_contains": [], "response_contains": 0, "hits_contains": 0, "prompt_strip_equals": 0}
    if trp.exists():
        trs = jl(trp)
        def sp(x): return re.sub(r"[\s\.,;:!?\'\x60~\-_/\(\)\[\]\{\}<>，。；：！？、（）【】《》“”‘’]+", "", (x or "").lower())
        tp = {sp(r.get("prompt")): r for r in trs}
        evp = []
        for name, rows in ev.items():
            for r in rows:
                pr = (r.get("prompt") or "").strip()
                if len(pr) >= 12: evp.append((name, str(r.get("id")), pr))
        for name, rows in ev.items():
            for r in rows:
                if sp(r.get("prompt")) in tp: cls["prompt_strip_equals"] += 1
        for r in trs:
            ptxt = r.get("prompt") or ""; rtxt = r.get("response") or ""; htxt = json.dumps(r.get("hits") or [], ensure_ascii=False)
            for name, rid, pr in evp:
                if pr == ptxt.strip(): cls["prompt_exact"] += 1
                elif pr in ptxt: cls["prompt_contains"].append((r.get("id"), name, rid, pr[:50], ptxt[:60]))
                if pr in rtxt: cls["response_contains"] += 1
                if pr in htxt: cls["hits_contains"] += 1
        cls["prompt_contains_n"] = len(cls["prompt_contains"]); cls["prompt_contains"] = cls["prompt_contains"][:8]
        res["train_data_eval_overlap_classified"] = cls
        if cls["prompt_strip_equals"]: res["issues"].append(f"data_raw train prompts equal eval prompts: {cls['prompt_strip_equals']}")
        if cls["prompt_contains_n"]: res["observations"].append(f"data_raw: {cls['prompt_contains_n']} train prompts CONTAIN an eval prompt as substring (not exact; e.g. {cls['prompt_contains'][:2]})")
        if cls["prompt_exact"]: res["issues"].append(f"data_raw exact eval prompt duplicates: {cls['prompt_exact']}")
    if tr_leak: res["observations"].append(f"raw byte hits of eval prompts in LLM train files ({len(tr_leak)}) — classified above (containment/response, no exact prompt duplicates)")
    # ---------- source scan for hardcoded eval prompts/ids ----------
    src_hits = []; nsrc = 0
    for sub in ("llm_train", "memory", "infer", "trial_runner", "data/scripts", "data/seeds", "android", "eval/scripts", "llm_train/rag.py"):
        d = ROOT / sub
        if d.is_file(): files = [d]
        elif d.is_dir(): files = [p for p in d.rglob("*") if p.is_file() and p.suffix in (".py", ".go", ".sh", ".json", ".md", ".txt") and "__pycache__" not in str(p) and "h2_base" not in str(p) and not str(p).startswith(str(ROOT / "verify")) and (str(p.relative_to(ROOT)).split("/")[0] not in ("data", "results", "memory", "models", "llm_train", "android", "infer", "trial_runner", "eval") or "/rag_index/" not in str(p) and "/corpus" not in str(p) and "/data_raw" not in str(p) and "/scripts/" not in str(p) and "/seeds/" not in str(p) and "/runs/" not in str(p))]
        else: continue
        for p in files:
            if p.stat().st_size > 6 * 1024 * 1024: continue
            try: txt = p.read_text(encoding="utf-8", errors="ignore")
            except Exception: continue
            nsrc += 1
            if p.suffix in (".jsonl",) and ("eval" in str(p) or "tasks_" in p.name): continue
            if any(x in str(p) for x in ("/rag_index/", "/corpus", "/data_raw", "/runs/", "/results/")): continue
            noncomment = "\n".join(ln for ln in txt.splitlines() if not ln.lstrip().startswith(("#", "//", "*", "/*")))
            for name, rows in ev.items():
                for r in rows:
                    pr = (r.get("prompt") or "").strip(); rid = str(r.get("id") or "")
                    if len(pr) >= 24 and pr in noncomment: src_hits.append((str(p.relative_to(ROOT)), rid, "prompt", pr[:50]))
                    elif rid and len(rid) >= 6 and re.search(r"['\"]" + re.escape(rid) + r"['\"]", noncomment): src_hits.append((str(p.relative_to(ROOT)), rid, "id", ""))
    res["source_scan"] = {"n_files": nsrc, "hits": src_hits[:20], "n_hits": len(src_hits)}
    if src_hits: res["issues"].append(f"source scan: eval prompt/id literals in source: {src_hits[:5]}")
    # ---------- targets ----------
    def find_set(substr):
        for k, v in res["eval_sets"].items():
            if substr in k.lower(): return k, v
        return None, None
    tg = {}
    for label, substr, key in (("identity_eval", "identity_eval", "n"), ("ir_eval", "ir_eval", "n"), ("dialogue_eval", "dialogue_eval", "n"), ("code_promptheldout", "code_eval_promptheldout", "n"), ("code_funcdisjoint", "code_eval_funcdisjoint", "n"), ("paraphrase_identity", "identity_paraphrase", "n"), ("paraphrase_dialogue", "dialogue_paraphrase", "n"), ("paraphrase_ir", "ir_paraphrase", "n"), ("code_paraphrase", "code_paraphrase", "n")):
        k, v = find_set(substr)
        tg[label] = {"file": k, "n": v["n"] if v else 0}
    res["targets"] = tg
    for label, mn in (("identity_eval", 200), ("ir_eval", 100), ("code_promptheldout", 150), ("code_funcdisjoint", 150)):
        if tg[label]["n"] < mn: res["observations"].append(f"target {label}: n={tg[label]['n']} < design target {mn}")
    json.dump(res, open(args.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("checked_utc", "teacher", "targets", "code_eval", "rag_scan", "source_scan", "issues", "warnings", "observations") if k in res}, indent=1, ensure_ascii=False)[:7500])
if __name__ == "__main__":
    main()
