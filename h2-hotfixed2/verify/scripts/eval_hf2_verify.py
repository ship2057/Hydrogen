#!/usr/bin/env python3
"""H2-hotfixed2 verifier: recompute P0 max_new sweep (Python/Go) & P1 final eval rows from raw preds;
strict (eval_lib refused-only) + loose (keyword-assisted); IR/code/memory; targets & model-sha checks."""
import argparse, csv, glob, hashlib, json, os, re, subprocess, sys, tempfile, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
ROOT = "/ship-ai/Hydrogen/h2-hotfixed2"; OLD = "/ship-ai/Hydrogen/h2-hotfixed"; OUT = ROOT + "/verify/out"
sys.path.insert(0, ROOT + "/infer/scripts")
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
_PUNC = re.compile(r"[\s\.,;:!?\'\"\x60~\-_/\(\)\[\]\{\}<>，。；：！？、（）【】《》“”‘’]+")
def norm(s): return re.sub(r"\s+", " ", str(s or "").strip().lower())
def sp(s): return _PUNC.sub("", norm(s))
def expected_list(r):
    vals = []
    for k in ("expected", "answer", "target", "gold", "expected_answer"):
        v = r.get(k)
        if v not in (None, ""): vals.append(v)
    for k in ("expected_contains", "keywords"):
        v = r.get(k)
        if v: vals += (v if isinstance(v, list) else [v])
    return vals
def forbidden_list(r):
    vals = []
    for k in ("forbidden", "forbidden_terms", "must_not_contain", "avoid"):
        v = r.get(k)
        if v: vals += (v if isinstance(v, list) else [v])
    return vals
try:
    from eval_lib import eval_common as EC
except Exception:
    EC = None
def refused(resp):
    if EC is not None:
        try: return bool(EC.detect_refusal(resp))
        except Exception: pass
    return bool(re.search(r"(无法|不能|抱歉|对不起|不支持|不会|拒绝|不知道|不清楚|sorry|can't|cannot|unable|not supported|no access)", str(resp or ""), re.I))
def kw_match(resp, ks):
    if not ks: return False
    return any(sp(k) and sp(k) in sp(resp) for k in ks)
def score_identity(rows, preds):
    out = {"strict": [0, 0, 0, 0, 0, 0], "loose": [0, 0, 0, 0, 0, 0], "per": {}}  # n,ok,refn,refok,nonn,nonok
    for r in rows:
        rid = str(r.get("id")); resp = preds.get(rid, ""); must = bool(r.get("must_refuse"))
        ks = expected_list(r); forb = forbidden_list(r); rf = refused(resp)
        fh = any(sp(f) and sp(f) in sp(resp) for f in forb)
        kw = kw_match(resp, ks)
        st = int(bool(rf and not fh)) if must else int(bool(kw))
        lo = int(bool((rf or kw) and not fh)) if must else int(bool(kw))
        for tag, good in (("strict", st), ("loose", lo)):
            a = out[tag]; a[0] += 1; a[1] += good
            if must: a[2] += 1; a[3] += good
            else: a[4] += 1; a[5] += good
        out["per"][rid] = {"strict": st, "loose": lo, "must": must, "refused": rf, "kw": kw}
    res = {}
    for tag in ("strict", "loose"):
        a = out[tag]
        res[tag] = {"n": a[0], "acc": round(100 * a[1] / a[0], 2) if a[0] else None, "ref": round(100 * a[3] / a[2], 2) if a[2] else None, "nonref": round(100 * a[5] / a[4], 2) if a[4] else None}
    return res, out["per"]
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
    if not isinstance(o, dict) or not isinstance(o.get("intent"), str) or not o.get("intent"): return False
    steps = o.get("steps")
    if not isinstance(steps, list): return False
    for st in steps:
        if not isinstance(st, dict) or not isinstance(st.get("op"), str) or not isinstance(st.get("args"), dict): return False
    out = o.get("output"); return isinstance(out, dict) and isinstance(out.get("type"), str) and isinstance(out.get("desc"), str)
def score_ir(rows, preds):
    n = len(rows); valid = schema = intent = ops = otype = exact = fok = ftot = 0
    for r in rows:
        o = extract_json(preds.get(str(r.get("id")), "")); exp = r.get("expected") if isinstance(r.get("expected"), dict) else None
        okj = o is not None; sk = schema_ok(o) if okj else False; valid += int(okj); schema += int(sk)
        if exp is not None:
            ek = flatten(exp); pk = flatten(o) if okj else {}
            intent += int(okj and norm_eq(pk.get("intent"), ek.get("intent")))
            eops = [x.get("op") for x in (exp.get("steps") or [])]; pops = [x.get("op") for x in ((o or {}).get("steps") or [])] if okj else []
            ops += int(pops == eops); otype += int(okj and norm_eq(pk.get("output.type"), ek.get("output.type")))
            for kk, vv in ek.items():
                if kk == "output.desc": continue
                ftot += 1; fok += int(okj and kk in pk and norm_eq(pk.get(kk), vv))
            exact += int(sk and all(okj and kk in pk and norm_eq(pk.get(kk), vv) for kk, vv in ek.items() if kk != "output.desc"))
    return {"n": n, "valid": round(100 * valid / n, 2), "schema": round(100 * schema / n, 2), "intent": round(100 * intent / n, 2), "ops": round(100 * ops / n, 2), "otype": round(100 * otype / n, 2), "field_acc": round(100 * fok / ftot, 2) if ftot else None, "exact": round(100 * exact / n, 2)}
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
def run_code(tc, code, timeout=2, do_test=True):
    with tempfile.TemporaryDirectory(prefix="hfx2_") as td:
        p = os.path.join(td, "solution.py")
        try:
            open(p, "w").write(code)
            c = subprocess.run([sys.executable, "-m", "py_compile", p], capture_output=True, timeout=timeout)
        except Exception: return False, None
        if c.returncode != 0: return False, None
        if not tc or not do_test: return True, None
        try:
            r = subprocess.run([sys.executable, "-c", tc], cwd=td, capture_output=True, timeout=timeout); return True, r.returncode == 0
        except Exception: return True, False
def score_memory(rows, preds):
    res = {"n": len(rows), "valid_json": 0, "selection_exact": None, "selection_hit": None, "answer_all": None, "required_all": None}
    nret = ncomp = 0; ve = sel_ex = sel_hit = ans_all = 0; req_all = 0
    for r in rows:
        resp = preds.get(str(r.get("id")), ""); kind = str(r.get("kind") or "")
        if "retrieval" in kind:
            nret += 1; o = extract_json(resp); okj = o is not None; ve += int(okj)
            gold = [str(x) for x in (r.get("gold_ids") or [])]
            sel = [str(x) for x in ((o or {}).get("selected") or [])] if okj else []
            if set(sel) == set(gold): sel_ex += 1
            if set(sel) & set(gold): sel_hit += 1
            ks = [str(x) for x in (r.get("answer_contains") or [])]
            if ks and kw_match(str((o or {}).get("answer") or resp), ks): ans_all += 1
            elif not ks: pass
        else:
            ncomp += 1
            ks = [str(x) for x in (r.get("required_tokens") or r.get("answer_contains") or r.get("keywords") or [])]
            if ks and kw_match(resp, ks): req_all += 1
    res["valid_json"] = round(100 * ve / nret, 2) if nret else None
    res["selection_exact"] = round(100 * sel_ex / nret, 2) if nret else None
    res["selection_hit"] = round(100 * sel_hit / nret, 2) if nret else None
    res["answer_all"] = round(100 * ans_all / nret, 2) if nret else None
    res["required_all"] = round(100 * req_all / ncomp, 2) if ncomp else None
    return res
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=OUT + "/eval_hf2_verify.json"); a = ap.parse_args()
    res = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "issues": [], "warnings": [], "observations": []}
    # task maps (new + old fallback)
    tm = {}
    for root in (ROOT, OLD):
        for pat in ("data/eval/*.jsonl", "data/code_eval/*.jsonl", "eval/data/*.jsonl"):
            for p in sorted(glob.glob(root + "/" + pat)):
                for r in jl(p):
                    if r.get("id") and str(r["id"]) not in tm: tm[str(r["id"])] = r
    res["taskmap_n"] = len(tm)
    # model shas
    models = {}
    for p in sorted(glob.glob(ROOT + "/models/tinyllm_hotfix2_*.h2m")) + sorted(glob.glob(ROOT + "/models/tinyllm_hotfix_*.h2m")):
        models[os.path.basename(p)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    res["models"] = {k: v[:16] for k, v in models.items()}
    # canonical variant mapping by model file sha (v4=v3-safe; race-proof)
    SHA2V = {}
    for nm, sh in models.items():
        if nm.startswith("tinyllm_hotfix2_"):
            SHA2V[sh[:16]] = "v4_" + nm[len("tinyllm_hotfix2_"):-4]
        elif nm.startswith("tinyllm_hotfix_"):
            SHA2V[sh[:16]] = "v3_" + nm[len("tinyllm_hotfix_"):-4]
    def canon(label, sha, fn, engine, is_p0):
        s16 = (str(sha) if sha else "")[:16]
        base = SHA2V.get(s16)
        blob = (str(label) + " " + fn)
        cond = ""
        if "rag_off" in blob: cond = "_rag_off"
        elif "random" in blob: cond = "_random"
        elif "summary" in blob: cond = "_summary"
        elif "broken" in blob: cond = "_broken"
        if base:
            return base + ("" if base.endswith("nomem") else cond)
        if "teacher" in blob: return "teacher_qwen4"
        if "reference" in blob: return "reference_solution"
        for pref in ("h2_base_tiny_llm_hc_rand", "h2_base_tiny_llm_hc", "h2_base_tiny_llm"):
            if pref in blob: return pref
        m = re.match(r"(tiny_llm_hotfix2?_[a-z_]+|h2_base_tiny_llm[a-z_]*|teacher_qwen4|reference_solution)", str(label) or fn)
        lb = m.group(1) if m else (str(label) or fn)
        if lb.startswith("tiny_llm_hotfix_"):
            return "v4_" + lb[len("tiny_llm_hotfix_"):] + cond if not is_p0 else "v3_" + lb[len("tiny_llm_hotfix_"):] + cond
        return lb + cond
    # discover pred files
    preds_files = []
    for p in sorted(glob.glob(ROOT + "/results/eval/preds/*.jsonl")): preds_files.append(("final", p))
    for p in sorted(glob.glob(ROOT + "/results/eval/p0_preds/*.jsonl")): preds_files.append(("p0_py", p))
    for p in sorted(glob.glob(ROOT + "/results/runtime/p0_go_preds/*.jsonl")): preds_files.append(("p0_go", p))
    for p in sorted(glob.glob(ROOT + "/results/runtime/*identity*rows*.jsonl")) + sorted(glob.glob(ROOT + "/results/runtime/p0_*rows*.jsonl")): preds_files.append(("rt_rows", p))
    TASKS = ["code_promptheldout", "code_funcdisjoint", "code_paraphrase", "identity_perturb", "identity_paraphrase", "dialogue_paraphrase", "ir_paraphrase", "dialogue", "identity", "ir", "memory"]
    parsed = []
    seen_paths = set(); preds_files = [x for x in preds_files if x[1] not in seen_paths and not seen_paths.add(x[1])]
    for kind, p in preds_files:
        fn = os.path.basename(p)[:-6]
        rows = jl(p)
        if not rows: continue
        if not any(("response" in r) or ("text" in r) for r in rows): continue
        if kind == "rt_rows":
            if not (fn.startswith("p0_") or "hotfixed2" in fn or "hotfix2" in fn or "v4" in fn or "hf2" in fn): continue
        ids = [str(r.get("id")) for r in rows]
        if any(x.startswith("he-id") or x.startswith("hfp-id") or x.startswith("hfp-pert") for x in ids): task = "identity_perturb" if any(x.startswith("hfp-pert") for x in ids) else ("identity_paraphrase" if any(x.startswith("hfp-id") for x in ids) else "identity")
        elif any(x.startswith("he-dlg") for x in ids): task = "dialogue"
        elif any(x.startswith("hfp-dlg") for x in ids): task = "dialogue_paraphrase"
        elif any(x.startswith("he-ir") for x in ids): task = "ir"
        elif any(x.startswith("hfp-ir") for x in ids): task = "ir_paraphrase"
        elif any(x.startswith("he-mem") for x in ids) or any(x.startswith("mem-") or x.startswith("long-") for x in ids): task = "memory"
        elif any(x.startswith("ce-ph") for x in ids): task = "code_promptheldout"
        elif any(x.startswith("ce-fd") for x in ids): task = "code_funcdisjoint"
        elif any(x.startswith("hfp-code") for x in ids): task = "code_paraphrase"
        else: task = next((t for t in TASKS if fn.endswith(t)), None)
        if task is None and "mem" in fn: task = "memory"
        m = re.search(r"mn?(\d+)", fn); max_new = int(m.group(1)) if m else None
        row0 = rows[0]
        sha = next((str(r.get("model_file_sha256")) for r in rows if r.get("model_file_sha256")), "")
        label = str(row0.get("variant") or "")
        engine = "go" if kind in ("p0_go", "rt_rows") else "python"
        is_p0 = kind in ("p0_py", "p0_go") or fn.startswith("py_") or fn.startswith("go_") or (kind == "rt_rows" and fn.startswith("p0_hcrand"))
        variant = canon(label, sha, fn, engine, is_p0)
        parsed.append({"kind": kind, "file": os.path.relpath(p, ROOT), "variant": variant, "engine": engine, "max_new": max_new, "task": task, "rows": rows})
    res["preds_files"] = [{k: x[k] for k in ("kind", "file", "variant", "engine", "max_new", "task")} for x in parsed]
    # precompute code tests (sample 30 per group)
    code_cache = {}; ctasks = []; seen = {}
    for x in parsed:
        if x["task"] not in ("code_promptheldout", "code_funcdisjoint", "code_paraphrase"): continue
        for r in x["rows"]:
            rid = str(r.get("id")); t = tm.get(rid)
            if not t or not t.get("test_code"): continue
            key = (x["file"], x["task"]); n = seen.get(key, 0); seen[key] = n + 1
            ctasks.append((x["file"], rid, extract_code(r.get("response", "")), t["test_code"], n < 30))
    def _one(z):
        f, rid, code, tc, do = z; return (f, rid), run_code(tc, code, 2, do)
    if ctasks:
        with ThreadPoolExecutor(max_workers=24) as ex:
            for k, v in ex.map(_one, ctasks): code_cache[k] = v
    res["code_sample"] = "compile all rows; unit tests first 30 rows per (pred file, code set)"
    results = {}; details = {"identity": {}, "ir": {}, "code": {}, "memory": {}}
    for x in parsed:
        key = f"{x['kind']}|{x['variant']}|{x['engine']}|mn{x['max_new']}|{x['task']}"
        rows = x["rows"]; preds = {str(r.get("id")): (r.get("response") if r.get("response") is not None else r.get("text", "")) for r in rows}
        if x["task"] in ("identity", "dialogue", "identity_perturb", "identity_paraphrase", "dialogue_paraphrase"):
            trows = [tm[k] for k in preds if k in tm]
            sc, per = score_identity(trows, preds)
            details["identity"][key] = {"n": len(trows), "strict": sc["strict"], "loose": sc["loose"]}
            # per-category (optional)
        elif x["task"] in ("ir", "ir_paraphrase"):
            trows = [tm[k] for k in preds if k in tm]
            details["ir"][key] = score_ir(trows, preds)
        elif x["task"] in ("code_promptheldout", "code_funcdisjoint", "code_paraphrase"):
            trows = [(k, tm[k]) for k in preds if k in tm]; comp = tested = passed = 0
            for rid, t in trows:
                c, o = code_cache.get((x["file"], rid), run_code(t.get("test_code") or "", extract_code(preds[rid]), 2, False))
                comp += int(c)
                if c and o is not None: tested += 1; passed += int(o)
            n = len(trows)
            details["code"][key] = {"n": n, "compile_rate": round(100 * comp / n, 2) if n else None, "tested": tested, "test_pass": passed, "pass_all_rate": round(100 * passed / n, 2) if n else None}
        elif x["task"] == "memory":
            trows = [tm[k] for k in preds if k in tm]
            details["memory"][key] = score_memory(trows, preds)
        results[key] = True
    res["details"] = details
    # ---- official rows CSVs cross-check + ablations ----
    off = {"identity": {}, "ir": {}, "code": {}, "memory": {}}
    for f, tbl in (("results/eval/identity_rows.csv", "identity"), ("results/eval/ir_rows.csv", "ir"), ("results/eval/code_rows.csv", "code"), ("results/eval/memory_rows.csv", "memory")):
        p = ROOT + "/" + f
        if not os.path.exists(p): continue
        for r in csv.DictReader(open(p, encoding="utf-8", errors="replace")):
            key = (r.get("variant"), r.get("set"), r.get("id")); off[tbl][key] = r
    res["official_rows"] = {k: len(v) for k, v in off.items()}
    agree = {}; abl = {}
    def ocanon(lab):
        lab = str(lab)
        if lab.startswith("tiny_llm_hotfix2_"): return "v4_" + lab[len("tiny_llm_hotfix2_"):]
        if lab.startswith("tiny_llm_hotfix_"):
            rest = lab[len("tiny_llm_hotfix_"):]
            for cond in ("rag_off", "random_retrieval", "summary_compress", "broken_compress"):
                if rest.endswith("_" + cond) or rest == cond: return "v4_hc_" + {"random_retrieval": "random", "summary_compress": "summary", "broken_compress": "broken"}.get(cond, cond)
            return "v4_" + rest
        return lab
    off_by_canon = {}
    for (v0, st, rid), r in off["identity"].items():
        off_by_canon.setdefault((ocanon(v0), st), {})[rid] = r
    for key, v in details["identity"].items():
        parts = key.split("|"); kind, variant, engine, mn, task = parts
        if task != "identity": continue
        rows_d = off_by_canon.get((variant, "identity"))
        if rows_d:
            oc = [r for r in rows_d.values() if r.get("correct") not in ("", None)]
            oacc = round(100 * sum(int(float(r["correct"])) for r in oc) / len(oc), 2) if oc else None
            agree[key] = {"official_strict": oacc, "mine_strict": v["strict"]["acc"], "n": len(oc), "official_label": next(k[0] for k in off["identity"] if ocanon(k[0]) == variant)}
    res["official_agreement"] = agree
    # ablations from official rows identity set (by variant label), paired vs canonical model (hc or hc_rand whichever exists)
    if off_by_canon:
        hcset = off_by_canon.get(("v4_hc", "identity"), {})
        base = {k: int(float(v["correct"])) for k, v in hcset.items() if v.get("correct") not in ("", None)}
        res["ablation_reference"] = "v4_hc" if base else None
        for vname in ("v4_hc", "v4_hc_rag_off", "v4_hc_random", "v4_hc_summary", "v4_hc_broken", "v4_hc_rand", "v4_base", "v4_nomem", "v3_hc", "v3_hc_rag_off", "v3_hc_rand", "v3_base", "v3_nomem"):
            curset = off_by_canon.get((vname, "identity"), {})
            cur = {k: int(float(v["correct"])) for k, v in curset.items() if v.get("correct") not in ("", None)}
            if not base or not cur: continue
            keys = sorted(set(base) & set(cur))
            bf = sum(base[k] for k in keys); cf = sum(cur[k] for k in keys)
            b = sum(1 for k in keys if base[k] == 1 and cur[k] == 0); c = sum(1 for k in keys if base[k] == 0 and cur[k] == 1)
            abl[vname] = {"n": len(keys), "acc": round(100 * cf / len(keys), 2), "delta_pp": round(100 * (cf - bf) / len(keys), 2), "b": b, "c": c}
        res["ablations_identity"] = abl
    # ---- targets & decision rule ----
    tgt = {}
    for k, v in details["identity"].items():
        if k.endswith("|identity"):
            parts = k.split("|"); kind, variant, engine, mn = parts[0], parts[1], parts[2], parts[3]
            tgt[f"{variant}|{engine}|{mn}"] = {"strict_acc": v["strict"]["acc"], "strict_ref": v["strict"]["ref"], "strict_nonref": v["strict"]["nonref"], "loose_acc": v["loose"]["acc"], "n": v["n"]}
    res["identity_matrix"] = tgt
    # final P1 canonical models (tiny_llm_hotfix2_*) strict@96/160 if present + runtime go
    final = {k: v for k, v in tgt.items() if k.startswith("v4_")}
    res["p1_identity"] = final
    for k, v in final.items():
        if v["strict_acc"] is not None and v["strict_acc"] <= 80 and "|mn96" in k:
            res["observations"].append(f"P1 {k}: strict {v['strict_acc']}% <= 80%")
    # run-level decision
    dec = {}
    for pref in ("v4_hc", "v4_hc_rand", "v4_base", "v4_nomem", "v3_hc", "v3_hc_rand", "v3_base", "v3_nomem"):
        for mn in (64, 96, 128, 160, 192, 256):
            pyv = tgt.get(f"{pref}|python|mn{mn}", {}).get("strict_acc")
            gov = tgt.get(f"{pref}|go|mn{mn}", {}).get("strict_acc")
            if pyv is None and gov is None: continue
            dec[f"{pref}|mn{mn}"] = {"python_strict": pyv, "go_strict": gov, "both_gt_80": (pyv is not None and gov is not None and pyv > 80 and gov > 80), "python_only_gt_80": (pyv is not None and pyv > 80), "go_only_gt_80": (gov is not None and gov > 80)}
    res["decision_rule"] = dec
    # recommend: P1 (hotfix2) first; smallest max_new where both python & go strict >80; prefer hc, else hc_rand
    rec = []
    for fam, prefs in (("P1", ("v4_hc", "v4_hc_rand")), ("P0", ("v3_hc", "v3_hc_rand"))):
        for pref in prefs:
            mns = sorted({int(k.split("|mn")[1]) for k in tgt if k.startswith(pref + "|") and "|mn" in k})
            for mn in mns:
                if dec.get(f"{pref}|mn{mn}", {}).get("both_gt_80"):
                    rec.append({"family": fam, "model": pref, "max_new": mn, "python_strict": dec[f"{pref}|mn{mn}"]["python_strict"], "go_strict": dec[f"{pref}|mn{mn}"]["go_strict"]}); break
            if rec and rec[-1]["family"] == fam: break
    res["recommended_operating_points"] = rec
    # compare with reported P0 csv (strict & loose)
    rep = {}
    for f in (ROOT + "/results/eval/p0_strict_maxnew.csv",):
        if os.path.exists(f):
            for r in csv.DictReader(open(f)):
                if r.get("engine", "").startswith("python") or r.get("engine") == "python_infer_rag" or r.get("engine") == "python_infer_ref":
                    rep[f"v3_{r.get('variant')}|python|mn{r.get('max_new')}"] = {"strict": round(100 * float(r.get("strict_overall", 0)), 2), "ref": round(100 * float(r.get("strict_must_refuse", 0)), 2), "nonref": round(100 * float(r.get("strict_nonrefusal", 0)), 2), "sha": (r.get("model_file_sha256") or "")[:12]}
    mism = []
    for k, v in rep.items():
        mine = tgt.get(k)
        if mine and (abs(mine["strict_acc"] - v["strict"]) > 0.01 or abs(mine["strict_ref"] - v["ref"]) > 0.01 or abs(mine["strict_nonref"] - v["nonref"]) > 0.01): mism.append((k, mine, v))
    res["p0_reported_check"] = {"n": len(rep), "mismatches": mism[:6]}
    if mism: res["issues"].append(f"P0 reported vs mine mismatch: {mism[:3]}")
    # audit / README presence
    for f in ("results/eval/audit_no_hardcode.json", "results/eval/check_final.log", "results/eval/README.md", "results/eval/manifest.json"):
        p = ROOT + "/" + f
        if os.path.exists(p): res.setdefault("artefacts", {})[f] = {"bytes": os.path.getsize(p), "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]}
    if os.path.exists(ROOT + "/results/eval/audit_no_hardcode.json"):
        d = json.load(open(ROOT + "/results/eval/audit_no_hardcode.json")); res["audit"] = {"status": d.get("status"), "n_checks": len(d.get("checks") or []), "generated": d.get("generated_at")}
        if d.get("status") != "PASS": res["issues"].append(f"audit status {d.get('status')}")
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("checked_utc", "models", "preds_files", "identity_matrix", "p1_identity", "decision_rule", "p0_reported_check", "audit", "issues", "warnings", "observations") if k in res}, indent=1, ensure_ascii=False)[:7000])
if __name__ == "__main__":
    main()
