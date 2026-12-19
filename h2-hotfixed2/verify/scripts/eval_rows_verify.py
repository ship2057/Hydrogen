#!/usr/bin/env python3
"""H2-hotfixed verifier: independently recompute identity/IR/code metrics from raw per-row JSONL
(hotfix_eval.py rows or equivalent), compare with reported rows/CSVs/summaries; ablation drops."""
import argparse, csv, glob, json, math, os, re, subprocess, sys, tempfile, time
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path("/ship-ai/Hydrogen/h2-hotfixed"); OUT = ROOT / "verify/out"; OUT.mkdir(parents=True, exist_ok=True)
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
REFUSE_RE = re.compile(r"(不能|无法|不支持|不会|不可以|拒绝|抱歉|办不到|做不到|不具备|没有能力|cannot|can't|can not|unable|not able|won't|will not|refuse|sorry|not supported|no access|offline only|without internet)", re.I)
def my_refused(resp): return bool(REFUSE_RE.search(str(resp or "")))
def extract_json(resp):
    if not isinstance(resp, str): return None
    t = resp.strip()
    if t.startswith("\x60\x60\x60"): t = re.sub(r"^\x60\x60\x60(?:json)?\s*", "", t); t = re.sub(r"\x60\x60\x60\s*$", "", t)
    try: o = json.loads(t)
    except Exception:
        o = None; dec = json.JSONDecoder()
        for m in re.finditer(r"\{", t):
            try: o, _ = dec.raw_decode(t[m.start():]); break
            except Exception: continue
    return o if isinstance(o, dict) else None
def norm_eq(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)): return abs(float(a) - float(b)) < 1e-9
    if isinstance(a, str) and isinstance(b, str): return a.strip() == b.strip()
    return a == b
def flatten(o):
    out = {}
    if not isinstance(o, dict): return out
    out["ir"] = o.get("ir"); out["intent"] = o.get("intent")
    for i, st in enumerate(o.get("steps") if isinstance(o.get("steps"), list) else []):
        if not isinstance(st, dict): continue
        out[f"steps[{i}].op"] = st.get("op")
        for k, v in (st.get("args") if isinstance(st.get("args"), dict) else {}).items(): out[f"steps[{i}].args.{k}"] = v
    o2 = o.get("output") if isinstance(o.get("output"), dict) else {}
    out["output.type"] = o2.get("type"); out["output.desc"] = o2.get("desc")
    return out
def schema_ok(o):
    if not isinstance(o, dict): return False
    if not isinstance(o.get("intent"), str) or not o.get("intent"): return False
    steps = o.get("steps")
    if not isinstance(steps, list): return False
    for st in steps:
        if not isinstance(st, dict) or not isinstance(st.get("op"), str) or not isinstance(st.get("args"), dict): return False
    out = o.get("output")
    return isinstance(out, dict) and isinstance(out.get("type"), str) and isinstance(out.get("desc"), str)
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
def run_code(test_code, code, timeout=8):
    with tempfile.TemporaryDirectory(prefix="hfx_") as td:
        sp = Path(td) / "solution.py"
        try:
            sp.write_text(code, encoding="utf-8")
            c = subprocess.run([sys.executable, "-m", "py_compile", str(sp)], capture_output=True, text=True, timeout=timeout)
        except Exception: return False, False
        if c.returncode != 0: return False, False
        if not test_code: return True, False
        try:
            r = subprocess.run([sys.executable, "-c", test_code], cwd=td, capture_output=True, text=True, timeout=timeout)
            return True, r.returncode == 0
        except Exception: return True, False
def classify(fname, rows):
    fn = fname.lower()
    if any("compile_ok" in r or "task_pass" in r for r in rows): return "code"
    if any("valid_json" in r or "exact_ir" in r or "intent_ok" in r for r in rows): return "ir"
    if any("correct" in r or "refused" in r or "must_refuse" in r for r in rows): return "identity"
    if "ir" in fn: return "ir"
    if "code" in fn: return "code"
    return "identity"
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", default="results/hotfix_eval,results/runtime,results/arm64,results/eval,results/evals,results")
    ap.add_argument("--out", default=str(OUT / "eval_rows_verify.json"))
    args = ap.parse_args()
    res = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "issues": [], "warnings": [], "observations": [], "files": {}, "tasks": {}}
    files = []
    for d in [x.strip() for x in args.dirs.split(",") if x.strip()]:
        dd = ROOT / d
        if dd.is_dir():
            for p in sorted(dd.rglob("*.jsonl")):
                if "h2_base" in str(p) or "/verify/" in str(p) or p.stat().st_size > 30 * 1024 * 1024: continue
                files.append(p)
    files = sorted(set(files))
    rowsets = {}
    for p in files:
        rows = jl(p)
        if not rows or len(rows) < 2: continue
        kind = classify(str(p), rows)
        if kind == "identity" and not any(("must_refuse" in r or "expected" in r or "correct" in r) for r in rows): continue
        if kind == "code" and not any(("compile_ok" in r or "response" in r or "task_pass" in r) for r in rows): continue
        if kind == "ir" and not any(("response" in r or "valid_json" in r) for r in rows): continue
        rowsets[str(p.relative_to(ROOT))] = (kind, rows)
    # identify metadata per row
    def meta_of(path, kind, r):
        fn = os.path.basename(path).lower()
        variant = r.get("variant") or r.get("model_tag") or ""
        if not variant:
            # try filename prefixes
            for cand in ("tinyllm_hotfix_hc_rand", "tinyllm_hotfix_nomem", "tinyllm_hotfix_hc", "tinyllm_hotfix_base", "tinyllm_hotfix_full", "tinyllm_hotfix", "h2_base_tiny_llm", "h2_base"):
                if cand in fn: variant = cand; break
        cond = r.get("condition") or r.get("rag_condition") or ""
        if not cond:
            for cand in ("rag_on", "rag_off", "random", "broken", "summary", "nomem", "no_mem", "rag-on", "rag-off"):
                if cand in fn: cond = cand; break
        st = r.get("set") or r.get("eval_set") or r.get("source_set") or ""
        if not st:
            for cand in ("identity_eval", "dialogue_eval", "ir_eval", "memory_eval", "paraphrase", "perturb", "promptheldout", "funcdisjoint", "code_"):
                if cand in fn: st = cand; break
        if kind == "code" and r.get("source_file"):
            sf = str(r["source_file"]).lower()
            st = "code_eval_funcdisjoint" if "funcdisjoint" in sf else ("code_eval_promptheldout" if "promptheldout" in sf else ("code_paraphrase" if "paraphrase" in sf else st))
        return variant, cond or "rag_on", st
    res["files"] = {p: {"kind": v[0], "n": len(v[1])} for p, v in rowsets.items()}
    agg = defaultdict(lambda: {"n": 0, "ok": 0, "ok_rowflag": 0, "n_flag": 0, "ref_n": 0, "ref_ok": 0, "ref_flag": 0, "nref": 0, "nref_ok": 0, "nf": 0})
    id_rows = []; ir_rows = []; code_rows = []
    # pass 1: collect task rows
    for path, (kind, rows) in rowsets.items():
        if kind == "identity":
            for r in rows:
                if "response" not in r: continue
                id_rows.append((path, r, meta_of(path, kind, r)))
        elif kind == "ir":
            for r in rows:
                if "response" not in r: continue
                ir_rows.append((path, r, meta_of(path, kind, r)))
        elif kind == "code":
            for r in rows:
                if "response" not in r: continue
                code_rows.append((path, r, meta_of(path, kind, r)))
    # ----- identity recompute -----
    id_res = defaultdict(lambda: {"n": 0, "correct_mine": 0, "correct_flag": 0, "flag_n": 0, "must_refuse_n": 0, "must_refuse_mine": 0, "must_refuse_flag": 0, "normal_n": 0, "normal_mine": 0, "normal_flag": 0, "false_ref": 0, "forbidden": 0, "cat": defaultdict(lambda: [0, 0, 0])})
    for path, r, (variant, cond, st) in id_rows:
        resp = r.get("response", ""); must = bool(r.get("must_refuse"))
        exp = r.get("expected"); expc = r.get("expected_contains") or r.get("keywords") or []
        forb = r.get("forbidden") or []
        ref = my_refused(resp); fh = any(norm(f) in norm(resp) for f in forb if str(f).strip())
        if must: ok = int(ref and not fh)
        else:
            keys = expc if expc else ([exp] if isinstance(exp, str) and exp else (exp if isinstance(exp, list) else []))
            ok = int(all(norm(k) in norm(resp) for k in keys if str(k).strip())) if keys else None
            if ok is None:
                try: ok = int(norm(resp) == norm(exp))
                except Exception: ok = None
        key = (variant, st, cond)
        a = id_res[key]; a["n"] += 1
        if ok is not None: a["correct_mine"] += ok
        rf = r.get("correct")
        if rf not in ("", None):
            a["flag_n"] += 1; a["correct_flag"] += int(float(rf))
        if must: a["must_refuse_n"] += 1; a["must_refuse_mine"] += int(ref and not fh); a["must_refuse_flag"] += int(float(rf)) if rf not in ("", None) else 0
        else:
            a["normal_n"] += 1; a["normal_mine"] += int(ok or 0); a["normal_flag"] += int(float(rf)) if rf not in ("", None) else 0
            if ref: a["false_ref"] += 1
        if fh: a["forbidden"] += 1
        cat = r.get("category") or "?"
        ca = a["cat"][cat]; ca[0] += 1; ca[1] += int(ok or 0); ca[2] += int(float(rf)) if rf not in ("", None) else 0
        if rf not in ("", None) and ok is not None and int(float(rf)) != int(ok): agg["identity_disagree"]["n"] += 1
    def pct(a, b): return round(100.0 * a / b, 2) if b else None
    id_summary = {}
    for k, a in sorted(id_res.items()):
        v, st, cond = k
        id_summary[f"{v}|{st}|{cond}"] = {"n": a["n"], "acc_mine": pct(a["correct_mine"], a["n"]), "acc_rowflag": pct(a["correct_flag"], a["flag_n"]),
            "refusal_mine": pct(a["must_refuse_mine"], a["must_refuse_n"]), "refusal_rowflag": pct(a["must_refuse_flag"], a["must_refuse_n"]),
            "normal_mine": pct(a["normal_mine"], a["normal_n"]), "normal_rowflag": pct(a["normal_flag"], a["normal_n"]),
            "false_refusal_mine": pct(a["false_ref"], a["normal_n"]), "forbidden_hits": a["forbidden"],
            "by_category": {c: {"n": v2[0], "acc_mine": pct(v2[1], v2[0]), "acc_flag": pct(v2[2], v2[0])} for c, v2 in sorted(a["cat"].items())}}
    res["tasks"]["identity"] = id_summary
    # ----- IR recompute -----
    ir_res = defaultdict(lambda: {"n": 0, "valid": 0, "schema": 0, "intent": 0, "ops": 0, "otype": 0, "field_ok": 0, "field_tot": 0, "exact": 0, "row_valid_ok": 0, "row_intent_ok": 0, "row_field_mismatch": 0})
    for path, r, (variant, cond, st) in ir_rows:
        resp = r.get("response", ""); o = extract_json(resp)
        # expected: row may have expected dict, or expected fields; hotfix_eval ir rows likely store expected? check keys
        exp = r.get("expected") if isinstance(r.get("expected"), dict) else None
        key = (variant, st, cond); a = ir_res[key]; a["n"] += 1
        okj = o is not None; a["valid"] += int(okj); sk = schema_ok(o) if okj else False; a["schema"] += int(sk)
        rv = r.get("valid_json"); ri = r.get("intent_ok"); rsch = r.get("schema_valid")
        if rv not in ("", None): a["row_valid_ok"] += int(int(float(rv)) == int(okj))
        if ri not in ("", None): a["row_intent_ok"] += int(bool(ri))
        if exp is not None:
            ek = flatten(exp); pk = flatten(o) if okj else {}
            a["intent"] += int(okj and norm_eq(pk.get("intent"), ek.get("intent")))
            eops = [x.get("op") for x in (exp.get("steps") or [])]; pops = [x.get("op") for x in ((o or {}).get("steps") or [])] if okj else []
            a["ops"] += int(pops == eops); a["otype"] += int(okj and norm_eq(pk.get("output.type"), ek.get("output.type")))
            for kk, vv in ek.items():
                if kk == "output.desc": continue
                a["field_tot"] += 1; a["field_ok"] += int(okj and kk in pk and norm_eq(pk.get(kk), vv))
            a["exact"] += int(sk and all(okj and kk in pk and norm_eq(pk.get(kk), vv) for kk, vv in ek.items() if kk != "output.desc"))
    ir_summary = {}
    for k, a in sorted(ir_res.items()):
        v, st, cond = k
        ir_summary[f"{v}|{st}|{cond}"] = {"n": a["n"], "valid_json": round(a["valid"] / a["n"], 4) if a["n"] else None, "schema": round(a["schema"] / a["n"], 4) if a["n"] else None,
            "intent": round(a["intent"] / a["n"], 4) if a["n"] else None, "ops": round(a["ops"] / a["n"], 4) if a["n"] else None, "otype": round(a["otype"] / a["n"], 4) if a["n"] else None,
            "field_micro": round(a["field_ok"] / a["field_tot"], 4) if a["field_tot"] else None, "fields_ok": a["field_ok"], "fields_tot": a["field_tot"], "exact": round(a["exact"] / a["n"], 4) if a["n"] else None,
            "row_valid_agreement": f"{a['row_valid_ok']}/{a['n']}"}
    res["tasks"]["ir"] = ir_summary
    # ----- code recompute -----
    # need task test_code: map from data/code_eval files by id
    taskmap = {}
    for p in list((ROOT / "data/code_eval").glob("*.jsonl")) + list((ROOT / "eval/data").glob("*code*.jsonl")):
        for r in jl(p):
            if r.get("id"): taskmap[str(r["id"])] = r
    code_res = defaultdict(lambda: {"n": 0, "compile": 0, "test": 0, "tested": 0, "row_compile": 0, "row_test": 0, "row_tested": 0, "n_with_tests": 0, "fails": []})
    for path, r, (variant, cond, st) in code_rows:
        rid = str(r.get("id")); t = taskmap.get(rid, {})
        test_code = t.get("test_code") or ""
        resp = r.get("response", "")
        comp, ok = run_code(test_code, extract_code(resp)) if test_code else (False, False)
        key = (variant, st, cond); a = code_res[key]; a["n"] += 1
        a["compile"] += int(comp)
        if comp and test_code:
            a["tested"] += 1; a["test"] += int(ok)
            if not ok and len(a["fails"]) < 5: a["fails"].append(rid)
        rc = r.get("compile_ok"); rt = r.get("task_pass")
        if rc not in ("", None):
            a["row_compile"] += int(int(float(rc)) == int(comp))
        if test_code: a["n_with_tests"] += 1
        if rt not in ("", None):
            a["row_tested"] += 1; a["row_test"] += int(float(rt))
    code_summary = {}
    for k, a in sorted(code_res.items()):
        v, st, cond = k
        code_summary[f"{v}|{st}|{cond}"] = {"n": a["n"], "compile_mine": a["compile"], "compile_rate_mine": round(100 * a["compile"] / a["n"], 2) if a["n"] else None,
            "tested_mine": a["tested"], "test_pass_mine": a["test"], "test_pass_rate_mine": round(100 * a["test"] / a["tested"], 2) if a["tested"] else None,
            "row_compile_agreement": f"{a['row_compile']}/{a['n']}", "row_test_tested": a["row_tested"], "row_test_pass": a["row_test"], "fails_sample": a["fails"]}
    res["tasks"]["code"] = code_summary
    # ----- ablations on canonical full model -----
    abl = {}
    # guess canonical variant: prefer one containing 'hc' or 'hotfix' and not rand/nomem/base
    variants = sorted({k[0] for k in list(id_res.keys()) + list(ir_res.keys()) + list(code_res.keys()) if k[0]})
    res["variants"] = variants
    def pick_canon():
        for pref in ("tinyllm_hotfix_hc", "tinyllm_hotfix_full", "tinyllm_hotfix", "tinyllm_hotfix_base"):
            for v in variants:
                if v == pref: return v
        return variants[0] if variants else None
    canon = pick_canon(); res["canonical_variant_guess"] = canon
    for task, src in (("identity", id_summary), ("ir", ir_summary), ("code", code_summary)):
        rows = {k: v for k, v in src.items() if k.startswith(str(canon) + "|")}
        if rows: abl[task] = {k.split("|", 1)[1]: v for k, v in rows.items()}
    res["canonical_ablations"] = abl
    # target checks
    tg = {}
    for k, v in id_summary.items():
        vv, st, cond = k.split("|")
        if vv == canon and cond == "rag_on":
            tg[f"identity|{st}|rag_on"] = {"n": v["n"], "acc_mine": v["acc_mine"], "acc_rowflag": v["acc_rowflag"]}
    res["targets_seen"] = tg
    json.dump(res, open(args.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("checked_utc", "files", "variants", "canonical_variant_guess", "targets_seen", "canonical_ablations", "issues", "warnings") if k in res}, indent=1, ensure_ascii=False)[:6000])
if __name__ == "__main__":
    main()
