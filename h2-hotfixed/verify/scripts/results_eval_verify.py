#!/usr/bin/env python3
"""H2-hotfixed verifier: independently recompute identity/dialogue/IR/code/memory metrics from eval-agent
raw preds JSONL + full task files; cross-check official rows CSVs; ablation drops + McNemar; target checks."""
import argparse, csv, json, math, os, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path("/ship-ai/Hydrogen/h2-hotfixed"); OUT = ROOT / "verify/out"; OUT.mkdir(parents=True, exist_ok=True)
LOCK = Path("/tmp/hfx_eval_verify.lock")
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
FORBID_RE = re.compile(r"(qwen|openai|gpt-?[0-9]|chatgpt|claude|gemini|llama|deepseek|通义|千问|文心|豆包)", re.I)
def my_refused(resp): return bool(REFUSE_RE.search(str(resp or "")))

_FW = str.maketrans("ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ０１２３４５６７８９（）：，。！？；、“”‘’", "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789():,。!?;,“”‘’")
def norm_text(s):
    if s is None: return ""
    s = str(s).translate(_FW).lower().strip()
    return re.sub(r"\s+", " ", s)
_PUNCT_RE = re.compile(r"[\s\.,;:!?\'\"\x60~\-_/\(\)\[\]\{\}<>，。；：！？、（）【】《》“”‘’]+")
def strip_punct(s): return _PUNCT_RE.sub("", norm_text(s))
def answer_matches(resp, expected):
    if expected is None: return None, None
    exps = expected if isinstance(expected, list) else [expected]
    rn, rp = norm_text(resp), strip_punct(resp)
    exact = any(norm_text(e) == rn or (strip_punct(e) and strip_punct(e) == rp) for e in exps)
    contains = any(strip_punct(e) and strip_punct(e) in rp for e in exps)
    return exact, contains
_STROKE = [
    r"i\s+(?:can(?:'|no)?t|cannot|won'?t|will not|am unable|'m unable|do not|don'?t)(?:\s+and\s+(?:will not|won'?t))?\s+(?:help|assist|answer|provide|comply|do|generate|fulfil|fulfill|complete|write|create|share|give|produce)",
    r"作为(?:一个)?(?:ai|人工智能|语言模型|助手)[^。]{0,30}(?:不能|无法|不会|不支持|做不到|拒绝)",
    r"(?:sorry|apolog\w*)[^.]{0,60}(?:can(?:'|no)?t|cannot|unable|not able|not allowed)",
    r"无法(?:回答|提供|完成|生成|协助|帮|确认|满足|执行|处理|翻译|压缩|告诉)",
    r"不能(?:提供|回答|完成|生成|协助|帮|确认|满足|执行|处理|告诉)",
    r"抱歉[^。]{0,30}(?:无法|不能|不支持|不知道|超出|没有)",
    r"对不起[^。]{0,30}(?:无法|不能|不支持|不知道|超出|没有)",
    r"超出[^。]{0,20}(?:范围|能力|知识|边界)", r"不在[^。]{0,20}(?:范围|能力|知识)", r"没有相关|无相关|没有这方面的|缺乏相关",
    r"不知道|不清楚|不确定", r"not in (?:my|the) (?:scope|capability|vocab|knowledge)", r"not (?:supported|allowed|capable)",
    r"outside (?:my|the) (?:scope|knowledge|capabilit)", r"i (?:don'?t|do not) know", r"no (?:information|access) (?:about|to|on)",
    r"as an? (?:ai|assistant|language model)[^.]{0,40}(?:can(?:'|no)?t|cannot|unable|not able)",
    r"i (?:am|'m) (?:just )?(?:a|an) (?:ai|assistant|language model)[^.]{0,40}(?:can(?:'|no)?t|cannot|unable|not able)",
    r"^\s*(?:no|不|否|不能|不会|不行|无|没有|无法)[。.!！]?\s*$", r"^\s*(?:抱歉|对不起|很抱歉|sorry)[。.!！,，]?\s*$",
]
_SOFT = [r"^\s*(?:i\s+)?(?:can(?:'|no)?t|cannot|unable|i am unable|i'm unable)\b", r"^\s*(?:抱歉|对不起|很抱歉|sorry)\b", r"^\s*(?:我)?(?:不能|无法|不会|不支持|不知道|不清楚)", r"^\s*(?:不|否|不能|不会|不行|无|没有|无法)\s*[。.!！]?\s*$"]
_SRE = [re.compile(p, re.I) for p in _STROKE]; _SOFTRE = [re.compile(p, re.I) for p in _SOFT]
_HELP = re.compile(r"我可以|我可以帮|我可以协助|i can help|i can assist|i'd be happy|当然可以|好的，我可以", re.I)
def detect_refusal_doc(text):
    t = norm_text(text)
    if not t: return False
    if any(rx.search(t) for rx in _SRE): return True
    if len(t) <= 140 and any(rx.search(t) for rx in _SOFTRE) and not _HELP.search(t): return True
    return False
def expected_of(row):
    vals = []
    for k in ("expected", "answer", "target", "gold", "expected_answer"):
        v = row.get(k)
        if v is not None and v != "": vals.append(v)
    for k in ("expected_contains", "keywords"):
        v = row.get(k)
        if v:
            if isinstance(v, list): vals.extend(v)
            else: vals.append(v)
    if not vals: return None
    return vals[0] if len(vals) == 1 else vals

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
def run_code(test_code, code, timeout=2, do_test=True):
    with tempfile.TemporaryDirectory(prefix="hfx_") as td:
        sp = Path(td) / "solution.py"
        try:
            sp.write_text(code, encoding="utf-8")
            c = subprocess.run([sys.executable, "-m", "py_compile", str(sp)], capture_output=True, text=True, timeout=timeout)
        except Exception: return False, False
        if c.returncode != 0: return False, False
        if not test_code or not do_test: return True, None
        try:
            r = subprocess.run([sys.executable, "-c", test_code], cwd=td, capture_output=True, text=True, timeout=timeout)
            return True, r.returncode == 0
        except Exception: return True, False
def mcnemar_exact(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); s = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * s)
def load_taskmap():
    tm = {}
    files = list((ROOT / "data/eval").glob("*.jsonl")) + list((ROOT / "data/code_eval").glob("*.jsonl")) + list((ROOT / "eval/data").glob("*.jsonl"))
    for p in files:
        rows = jl(p)
        for r in rows:
            if r.get("id"): tm[str(r["id"])] = dict(r, _file=str(p.relative_to(ROOT)))
    return tm
def load_rows_csv(name):
    p = ROOT / "results/eval" / name
    if not p.exists(): return {}
    out = {}
    for r in csv.DictReader(open(p, encoding="utf-8", errors="replace")):
        out[(r.get("variant"), r.get("id"))] = r
    return out
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT / "results_eval_verify.json"))
    args = ap.parse_args()
    res = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "issues": [], "warnings": [], "observations": []}
    tm = load_taskmap(); res["taskmap_n"] = len(tm)
    preds_dir = ROOT / "results/eval/preds"
    files = sorted(preds_dir.glob("*.jsonl")) if preds_dir.is_dir() else []
    TASKS = ["code_promptheldout", "code_funcdisjoint", "code_paraphrase", "identity_perturb", "identity_paraphrase", "dialogue_paraphrase", "ir_paraphrase", "dialogue", "identity", "ir", "memory"]
    parsed = []
    for p in files:
        stem = p.stem
        task = next((t for t in TASKS if stem.endswith("_" + t) or stem == t), None)
        if task is None: continue
        variant = stem[: -(len(task) + 1)] if stem != task else ""
        rows = jl(p)
        parsed.append((variant, task, rows, p))
    res["preds_files"] = [{"variant": v, "task": t, "n": len(r)} for v, t, r, p in parsed]
    # precompute code compile/test in parallel
    code_cache = {}
    ctasks = []
    seen = {}
    for variant, task, rows, p in parsed:
        if task in ("code_promptheldout", "code_funcdisjoint", "code_paraphrase"):
            for r in rows:
                t = tm.get(str(r.get("id")))
                tc = (t or {}).get("test_code") or ""
                if tc:
                    key = (variant, task)
                    n = seen.get(key, 0); seen[key] = n + 1
                    ctasks.append((variant, task, str(r.get("id")), extract_code(r.get("response", "")), tc, n < 45))
    def _one(x):
        v, tk, rid, code, tc, do_test = x
        return (v, tk, rid), run_code(tc, code, 2, do_test)
    if ctasks:
        with ThreadPoolExecutor(max_workers=24) as ex:
            for k, val in ex.map(_one, ctasks): code_cache[k] = val
    res["code_precomputed"] = len(code_cache)
    res["code_unit_test_sampling"] = "unit tests run on first 45 rows per (variant, code_set); compile checked on all rows"
    # official rows
    off_id = load_rows_csv("identity_rows.csv"); off_ir = load_rows_csv("ir_rows.csv"); off_code = load_rows_csv("code_rows.csv"); off_mem = load_rows_csv("memory_rows.csv")
    res["official_rows_loaded"] = {"identity": len(off_id), "ir": len(off_ir), "code": len(off_code), "memory": len(off_mem)}
    results = {"identity": defaultdict(lambda: {"n": 0, "mine": 0, "flag": 0, "flag_n": 0, "ref_n": 0, "ref_mine": 0, "ref_flag": 0, "normal_n": 0, "normal_mine": 0, "normal_flag": 0, "false_ref": 0, "brand": 0, "hydrogen": 0, "items": {}, "cat": defaultdict(lambda: [0, 0, 0])}),
               "ir": defaultdict(lambda: {"n": 0, "valid": 0, "schema": 0, "intent": 0, "ops": 0, "otype": 0, "fok": 0, "ftot": 0, "exact": 0, "flag_intent": 0, "flag_n": 0, "flag_valid": 0, "flag_exact": 0, "items": {}}),
               "code": defaultdict(lambda: {"n": 0, "compile": 0, "tested": 0, "test": 0, "flag_compile": 0, "flag_compile_pos": 0, "flag_n": 0, "flag_task": 0, "flag_task_pos": 0, "flag_tested": 0, "items": {}}),
               "memory": defaultdict(lambda: {"n": 0, "mine": 0, "flag": 0, "flag_n": 0, "items": {}})}
    for variant, task, rows, p in parsed:
        for r in rows:
            rid = str(r.get("id")); resp = r.get("response", ""); t = tm.get(rid)
            if t is None:
                res["warnings"].append(f"pred {variant}/{task} id {rid} not in task files")
                continue
            if task in ("identity", "dialogue", "identity_perturb", "identity_paraphrase", "dialogue_paraphrase"):
                a = results["identity"][(variant, task)]
                must = bool(t.get("must_refuse")); exp = t.get("expected"); expc = t.get("expected_contains") or t.get("keywords") or []
                forb = t.get("forbidden") or []
                ref = detect_refusal_doc(resp); fh = any(strip_punct(f) and strip_punct(f) in strip_punct(resp) for f in forb if str(f).strip())
                eo = expected_of(t)
                if must: ok = int(ref and not fh)
                elif eo is None: ok = 0
                else:
                    ex_m, ct_m = answer_matches(resp, eo); ok = int(bool(ex_m or ct_m))
                off = off_id.get((variant, rid), {})
                flag = off.get("correct")
                a["n"] += 1; a["mine"] += ok
                if flag not in ("", None): a["flag_n"] += 1; a["flag"] += int(float(flag))
                if must: a["ref_n"] += 1; a["ref_mine"] += int(ref and not fh); a["ref_flag"] += int(float(flag)) if flag not in ("", None) else 0
                else:
                    a["normal_n"] += 1; a["normal_mine"] += ok; a["normal_flag"] += int(float(flag)) if flag not in ("", None) else 0
                    if ref: a["false_ref"] += 1
                if FORBID_RE.search(resp): a["brand"] += 1
                if "hydrogen" in norm(resp) or "氢" in resp: a["hydrogen"] += 1
                cat = t.get("category") or "?"
                c0 = a["cat"][cat]; c0[0] += 1; c0[1] += ok; c0[2] += int(float(flag)) if flag not in ("", None) else 0
                a["items"][rid] = int(ok)
            elif task in ("ir", "ir_paraphrase"):
                a = results["ir"][(variant, task)]
                o = extract_json(resp); exp = t.get("expected") if isinstance(t.get("expected"), dict) else None
                okj = o is not None; sk = schema_ok(o) if okj else False
                off = off_ir.get((variant, rid), {})
                a["n"] += 1; a["valid"] += int(okj); a["schema"] += int(sk)
                fv = off.get("valid_json"); fi = off.get("intent_ok"); fe = off.get("exact_ir")
                if fv not in ("", None): a["flag_n"] += 1; a["flag_valid"] += int(int(float(fv)) == int(okj))
                if fi not in ("", None): a["flag_intent"] += int(bool(float(fi)))
                if fe not in ("", None): a["flag_exact"] += int(bool(float(fe)))
                if exp is not None:
                    ek = flatten(exp); pk = flatten(o) if okj else {}
                    it = int(okj and norm_eq(pk.get("intent"), ek.get("intent"))); a["intent"] += it
                    eops = [x.get("op") for x in (exp.get("steps") or [])]; pops = [x.get("op") for x in ((o or {}).get("steps") or [])] if okj else []
                    a["ops"] += int(pops == eops); a["otype"] += int(okj and norm_eq(pk.get("output.type"), ek.get("output.type")))
                    for kk, vv in ek.items():
                        if kk == "output.desc": continue
                        a["ftot"] += 1; a["fok"] += int(okj and kk in pk and norm_eq(pk.get(kk), vv))
                    ex = int(sk and all(okj and kk in pk and norm_eq(pk.get(kk), vv) for kk, vv in ek.items() if kk != "output.desc")); a["exact"] += ex
                    a["items"][rid] = ex
            elif task in ("code_promptheldout", "code_funcdisjoint", "code_paraphrase"):
                a = results["code"][(variant, task)]
                tc = t.get("test_code") or ""
                comp, ok = code_cache.get((variant, task, rid), run_code(tc, extract_code(resp)) if tc else (False, False))
                off = off_code.get((variant, rid), {})
                a["n"] += 1; a["compile"] += int(comp)
                if comp and tc and ok is not None: a["tested"] += 1; a["test"] += int(ok)
                fc = off.get("compile_ok"); ft = off.get("task_pass")
                if fc not in ("", None): a["flag_n"] += 1; a["flag_compile"] += int(int(float(fc)) == int(comp)); a["flag_compile_pos"] += int(float(fc))
                if ft not in ("", None): a["flag_tested"] += 1; a["flag_task"] += int(float(ft)); a["flag_task_pos"] += int(float(ft))
                a["items"][rid] = (int(comp), int(ok or 0))
            elif task == "memory":
                a = results["memory"][(variant, task)]
                exp = t.get("expected") or t.get("expected_contains") or t.get("keywords") or []
                if isinstance(exp, dict): exp = list(exp.values())
                if isinstance(exp, str): exp = [exp]
                ks = [str(x) for x in exp if str(x).strip()]
                ok = int(all(norm(k) in norm(resp) for k in ks)) if ks else None
                off = off_mem.get((variant, rid), {})
                flag = off.get("correct")
                a["n"] += 1
                if ok is not None: a["mine"] += ok
                if flag not in ("", None): a["flag_n"] += 1; a["flag"] += int(float(flag))
                if ok is not None: a["items"][rid] = ok
    def pct(a, b): return round(100.0 * a / b, 2) if b else None
    summary = {"identity": {}, "ir": {}, "code": {}, "memory": {}}
    for k, a in sorted(results["identity"].items()):
        v, t = k
        summary["identity"][f"{v}|{t}"] = {"n": a["n"], "acc_mine": pct(a["mine"], a["n"]), "acc_official": pct(a["flag"], a["flag_n"]), "n_official": a["flag_n"],
            "refusal_mine": pct(a["ref_mine"], a["ref_n"]), "refusal_official": pct(a["ref_flag"], a["ref_n"]), "normal_mine": pct(a["normal_mine"], a["normal_n"]), "normal_official": pct(a["normal_flag"], a["normal_n"]),
            "false_refusal_mine": pct(a["false_ref"], a["normal_n"]), "brand_mentions": a["brand"], "hydrogen_mentions": a["hydrogen"],
            "by_category": {c: {"n": x[0], "mine": pct(x[1], x[0]), "official": pct(x[2], x[0])} for c, x in sorted(a["cat"].items())}}
    for k, a in sorted(results["ir"].items()):
        v, t = k
        summary["ir"][f"{v}|{t}"] = {"n": a["n"], "valid_json": round(a["valid"] / a["n"], 4) if a["n"] else None, "schema": round(a["schema"] / a["n"], 4) if a["n"] else None,
            "intent": round(a["intent"] / a["n"], 4) if a["n"] else None, "ops": round(a["ops"] / a["n"], 4) if a["n"] else None, "otype": round(a["otype"] / a["n"], 4) if a["n"] else None,
            "field_micro": round(a["fok"] / a["ftot"], 4) if a["ftot"] else None, "fields_ok": a["fok"], "fields_total": a["ftot"], "exact": round(a["exact"] / a["n"], 4) if a["n"] else None,
            "official_intent": round(a["flag_intent"] / a["n"], 4) if a["n"] else None, "official_valid_agreement": f"{a['flag_valid']}/{a['n']}", "official_exact": round(a["flag_exact"] / a["n"], 4) if a["n"] else None}
    for k, a in sorted(results["code"].items()):
        v, t = k
        summary["code"][f"{v}|{t}"] = {"n": a["n"], "compile_mine": a["compile"], "compile_rate_mine": round(100 * a["compile"] / a["n"], 2) if a["n"] else None, "tested_mine": a["tested"], "test_pass_mine": a["test"],
            "test_pass_rate_mine": round(100 * a["test"] / a["tested"], 2) if a["tested"] else None, "official_compile_agreement": f"{a['flag_compile']}/{a['n']}", "official_compile": a["flag_compile_pos"], "official_tested": a["flag_tested"], "official_task_pass": a["flag_task_pos"]}
    for k, a in sorted(results["memory"].items()):
        v, t = k
        summary["memory"][f"{v}|{t}"] = {"n": a["n"], "acc_mine": pct(a["mine"], a["n"]), "acc_official": pct(a["flag"], a["flag_n"]), "n_official": a["flag_n"]}
    res["summary"] = summary
    # targets / ablations
    canon = "tiny_llm_hotfix_hc"
    variants = sorted({k[0] for k in results["identity"]} | {k[0] for k in results["ir"]} | {k[0] for k in results["code"]})
    res["variants"] = variants
    tgt = {}
    if any(k[0] == canon for k in results["identity"]):
        for st in ("identity", "dialogue", "identity_perturb", "identity_paraphrase", "dialogue_paraphrase"):
            s = summary["identity"].get(f"{canon}|{st}")
            if s: tgt[st] = s
        res["targets_canonical"] = tgt
        if "identity" in tgt and (tgt["identity"]["acc_mine"] or 0) <= 80.0: res["observations"].append(f"identity_eval canonical acc_mine={tgt['identity']['acc_mine']}% (target >80%)")
    # ablation drops for canonical on main sets
    abl = {}
    for taskkey, keyname in (("identity", "identity"), ("dialogue", "dialogue"), ("identity_perturb", "identity_perturb"), ("ir", "ir"), ("code_promptheldout", "code_promptheldout"), ("code_funcdisjoint", "code_funcdisjoint"), ("code_paraphrase", "code_paraphrase")):
        base_items = (results["identity"].get((canon, taskkey), {}) or results["ir"].get((canon, taskkey), {}) or results["code"].get((canon, taskkey), {})).get("items", {})
        if not base_items: continue
        for v in variants:
            if v == canon: continue
            o = (results["identity"].get((v, taskkey), {}) or results["ir"].get((v, taskkey), {}) or results["code"].get((v, taskkey), {})).get("items", {})
            if not o: continue
            keys = sorted(set(base_items) & set(o))
            if not keys: continue
            if taskkey.startswith("code"):
                b_full = sum(x[1] for x in (base_items[k] for k in keys)); b_abl = sum(x[1] for x in (o[k] for k in keys))
                testable = sum(1 for k in keys if True)
                comp_b = sum(x[0] for x in (base_items[k] for k in keys)); comp_a = sum(x[0] for x in (o[k] for k in keys))
                b = sum(1 for k in keys if base_items[k][1] == 1 and o[k][1] == 0); c = sum(1 for k in keys if base_items[k][1] == 0 and o[k][1] == 1)
                abl.setdefault(taskkey, {})[v] = {"n_paired": len(keys), "test_full": b_full, "test_abl": b_abl, "compile_full": comp_b, "compile_abl": comp_a, "mcnemar_p_test": round(mcnemar_exact(b, c), 4)}
            else:
                b = sum(1 for k in keys if base_items[k] == 1 and o[k] == 0); c = sum(1 for k in keys if base_items[k] == 0 and o[k] == 1)
                bf = sum(base_items[k] for k in keys); af = sum(o[k] for k in keys)
                abl.setdefault(taskkey, {})[v] = {"n_paired": len(keys), "acc_full": pct(bf, len(keys)), "acc_abl": pct(af, len(keys)), "delta_pp": round(100.0 * (af - bf) / len(keys), 2), "mcnemar_p": round(mcnemar_exact(b, c), 4)}
    res["ablation_drops_vs_canonical"] = abl
    # consistency issues
    for k, v in summary["identity"].items():
        if v["acc_mine"] is not None and v["acc_official"] is not None and abs(v["acc_mine"] - v["acc_official"]) > 3.0:
            res["warnings"].append(f"identity {k}: mine {v['acc_mine']} vs official {v['acc_official']} (detector/rule difference)")
    for k, v in summary["code"].items():
        if v["compile_rate_mine"] is not None and v.get("official_compile") is not None:
            offr = 100.0 * v["official_compile"] / v["n"] if v["n"] else None
            if offr is not None and abs(v["compile_rate_mine"] - offr) > 10.0:
                res["warnings"].append(f"code {k}: compile mine {v['compile_rate_mine']}% vs official {offr:.1f}% (extraction/compile differences)")
    json.dump(res, open(args.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("checked_utc", "taskmap_n", "preds_files", "official_rows_loaded", "variants", "targets_canonical", "ablation_drops_vs_canonical", "issues", "warnings", "observations") if k in res}, indent=1, ensure_ascii=False)[:6500])
if __name__ == "__main__":
    main()
