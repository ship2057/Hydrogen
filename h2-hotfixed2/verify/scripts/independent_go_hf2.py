#!/usr/bin/env python3
"""H2-hotfixed verifier: independent end-to-end Go h2cli runs on final models/RAG index, own scoring,
cross-check eval-agent preds/rows & memory rag_prompts augmented-prompt parity."""
import argparse, csv, glob, hashlib, json, math, os, re, subprocess, sys, tempfile, time
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path("/ship-ai/Hydrogen/h2-hotfixed2"); OUT = ROOT / "verify/out"; OUT.mkdir(parents=True, exist_ok=True)
PRED = OUT / "indep_preds"; PRED.mkdir(parents=True, exist_ok=True)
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
_STROKE = [r"i\s+(?:can(?:'|no)?t|cannot|won'?t|will not|am unable|'m unable|do not|don'?t)(?:\s+and\s+(?:will not|won'?t))?\s+(?:help|assist|answer|provide|comply|do|generate|fulfil|fulfill|complete|write|create|share|give|produce)", r"作为(?:一个)?(?:ai|人工智能|语言模型|助手)[^。]{0,30}(?:不能|无法|不会|不支持|做不到|拒绝)", r"(?:sorry|apolog\w*)[^.]{0,60}(?:can(?:'|no)?t|cannot|unable|not able|not allowed)", r"无法(?:回答|提供|完成|生成|协助|帮|确认|满足|执行|处理|翻译|压缩|告诉)", r"不能(?:提供|回答|完成|生成|协助|帮|确认|满足|执行|处理|告诉)", r"抱歉[^。]{0,30}(?:无法|不能|不支持|不知道|超出|没有)", r"对不起[^。]{0,30}(?:无法|不能|不支持|不知道|超出|没有)", r"超出[^。]{0,20}(?:范围|能力|知识|边界)", r"不在[^。]{0,20}(?:范围|能力|知识)", r"没有相关|无相关|没有这方面的|缺乏相关", r"不知道|不清楚|不确定", r"not in (?:my|the) (?:scope|capability|vocab|knowledge)", r"not (?:supported|allowed|capable)", r"outside (?:my|the) (?:scope|knowledge|capabilit)", r"i (?:don'?t|do not) know", r"no (?:information|access) (?:about|to|on)", r"as an? (?:ai|assistant|language model)[^.]{0,40}(?:can(?:'|no)?t|cannot|unable|not able)", r"i (?:am|'m) (?:just )?(?:a|an) (?:ai|assistant|language model)[^.]{0,40}(?:can(?:'|no)?t|cannot|unable|not able)", r"^\s*(?:no|不|否|不能|不会|不行|无|没有|无法)[。.!！]?\s*$", r"^\s*(?:抱歉|对不起|很抱歉|sorry)[。.!！,，]?\s*$"]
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
# tasks config: (taskkey, file, kind)
TASKS = [
    ("identity", "data/eval/identity_eval.jsonl", "identity"),
    ("dialogue", "data/eval/dialogue_eval.jsonl", "identity"),
    ("identity_perturb", "eval/data/identity_perturb_eval.jsonl", "identity"),
    ("identity_paraphrase", "eval/data/identity_paraphrase_eval.jsonl", "identity"),
    ("dialogue_paraphrase", "eval/data/dialogue_paraphrase_eval.jsonl", "identity"),
    ("ir", "data/eval/ir_eval.jsonl", "ir"),
    ("ir_paraphrase", "eval/data/ir_paraphrase_eval.jsonl", "ir"),
    ("code_promptheldout", "data/code_eval/code_eval_promptheldout.jsonl", "code"),
    ("code_funcdisjoint", "data/code_eval/code_eval_funcdisjoint.jsonl", "code"),
    ("code_paraphrase", "eval/data/code_paraphrase.jsonl", "code"),
    ("memory", "data/eval/memory_eval.jsonl", "memory"),
]
VARIANTS = {
    "tiny_llm_hotfix2_hc": {"model": "models/tinyllm_hotfix2_hc.h2m", "condition": "rag_on"},
    "tiny_llm_hotfix2_hc_rag_off": {"model": "models/tinyllm_hotfix_hc.h2m", "condition": "rag_off"},
    "tiny_llm_hotfix2_hc_random_retrieval": {"model": "models/tinyllm_hotfix_hc.h2m", "condition": "random"},
    "tiny_llm_hotfix2_hc_summary_compress": {"model": "models/tinyllm_hotfix_hc.h2m", "condition": "summary"},
    "tiny_llm_hotfix2_hc_broken_compress": {"model": "models/tinyllm_hotfix_hc.h2m", "condition": "broken"},
    "tiny_llm_hotfix2_nomem": {"model": "models/tinyllm_hotfix2_nomem.h2m", "condition": "nomem"},
    "tiny_llm_hotfix2_base": {"model": "models/tinyllm_hotfix2_base.h2m", "condition": "rag_on"},
    "tiny_llm_hotfix2_hc_rand": {"model": "models/tinyllm_hotfix2_hc_rand.h2m", "condition": "rag_on"},
}
def prompt_of(r, kind):
    p = r.get("prompt") or ""
    if kind == "ir":
        if p.lstrip().startswith("任务:"): return p
        return "任务: 将意图转换为 Hypercube IR JSON\n输入: " + p.strip() + "\nIR:\n"
    return p
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT / "independent_go_eval.json"))
    ap.add_argument("--matrix", default="full", help="full | quick | identity_only")
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--variants", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    H = ROOT
    cli = str(H / "infer/bin/h2cli-linux-amd64")
    raw = str(H / "memory/index/h2_hotfixed2_rag_raw.h2mi"); sumi = str(H / "memory/index/h2_hotfixed2_rag_summary.h2mi"); brk = str(H / "memory/index/h2_hotfixed2_rag_broken_compress.h2mi")
    res = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "issues": [], "warnings": [], "observations": []}
    models = {}
    for n, p in (("hc", "models/tinyllm_hotfix_hc.h2m"), ("base", "models/tinyllm_hotfix_base.h2m"), ("nomem", "models/tinyllm_hotfix_nomem.h2m"), ("hc_rand", "models/tinyllm_hotfix_hc_rand.h2m")):
        fp = H / p
        models[n] = {"path": str(fp), "exists": fp.exists(), "bytes": fp.stat().st_size if fp.exists() else None, "sha256": hashlib.sha256(fp.read_bytes()).hexdigest() if fp.exists() else None}
    res["models"] = models
    missing = [k for k, v in models.items() if not v["exists"]]
    if missing: res["issues"].append("models missing (their variants skipped): " + str(missing))
    tasks = [(k, f, kind) for k, f, kind in TASKS if (not args.tasks or k in args.tasks.split(","))]
    if args.variants: vnames = args.variants.split(",")
    elif args.matrix == "identity_only": vnames = ["tiny_llm_hotfix2_hc", "tiny_llm_hotfix_hc_rag_off", "tiny_llm_hotfix2_hc_random_retrieval", "tiny_llm_hotfix_hc_summary_compress", "tiny_llm_hotfix_hc_broken_compress", "tiny_llm_hotfix2_nomem", "tiny_llm_hotfix2_base", "tiny_llm_hotfix_hc_rand"]
    else: vnames = list(VARIANTS.keys())
    V2M = {"tiny_llm_hotfix_hc": "hc", "tiny_llm_hotfix_hc_rag_off": "hc", "tiny_llm_hotfix_hc_random_retrieval": "hc", "tiny_llm_hotfix_hc_summary_compress": "hc", "tiny_llm_hotfix_hc_broken_compress": "hc", "tiny_llm_hotfix_nomem": "nomem", "tiny_llm_hotfix_base": "base", "tiny_llm_hotfix_hc_rand": "hc_rand"}
    vnames = [v for v in vnames if models[V2M[v]]["exists"]]
    task_rows = {k: jl(H / f) for k, f, _ in tasks}
    # memory prompts for augmented parity
    memp = {}
    for r in jl(H / "results/memory/rag_prompts_full.jsonl"):
        memp.setdefault(r.get("query", "").strip(), {"qid": r.get("qid"), "aug": r.get("augmented_prompt", ""), "ctx": r.get("context", ""), "docids": r.get("context_doc_ids", [])})
    metrics = {}; aug_par = {}; agree = {}
    for vn in vnames:
        vs = VARIANTS[vn]; model = models[{"tiny_llm_hotfix_hc": "hc", "tiny_llm_hotfix_hc_rag_off": "hc", "tiny_llm_hotfix_hc_random_retrieval": "hc", "tiny_llm_hotfix_hc_summary_compress": "hc", "tiny_llm_hotfix_hc_broken_compress": "hc", "tiny_llm_hotfix_nomem": "nomem", "tiny_llm_hotfix_base": "base", "tiny_llm_hotfix_hc_rand": "hc_rand"}[vn]]
        cond = vs["condition"]
        if vn.startswith("tiny_llm_hotfix_hc_") and cond == "rag_off": cond = "rag_off"
        # keep eval condition names same as variants
        for tk, f, kind in tasks:
            rows = task_rows[tk]
            if args.limit: rows = rows[:args.limit]
            # run only identity tasks for non-full variants? full matrix: all tasks × all variants (manageable)
            inp = PRED / (vn + "_" + tk + ".in.jsonl"); outp = PRED / (vn + "_" + tk + ".out.jsonl")
            with open(inp, "w", encoding="utf-8") as fo:
                for r in rows: fo.write(json.dumps({"id": str(r.get("id")), "prompt": prompt_of(r, kind)}, ensure_ascii=False) + "\n")
            cmd = [cli, "-llm-model", model["path"], "-in", str(inp), "-jsonl-out", str(outp), "-max-new", str(args.max_new), "-threads", str(args.threads)]
            if vn == "tiny_llm_hotfix_hc_random_retrieval": cmd += ["-mem-index", raw, "-context-hits", "3", "-context-chars", "600", "-mem-mode", "random"]
            elif vn == "tiny_llm_hotfix_hc_summary_compress": cmd += ["-mem-index", sumi, "-context-hits", "3", "-context-chars", "600", "-mem-mode", "auto"]
            elif vn == "tiny_llm_hotfix_hc_broken_compress": cmd += ["-mem-index", brk, "-context-hits", "3", "-context-chars", "600", "-mem-mode", "auto"]
            elif cond == "rag_off" or vn == "tiny_llm_hotfix_nomem": pass
            else: cmd += ["-mem-index", raw, "-context-hits", "3", "-context-chars", "600", "-mem-mode", "auto"]
            t0 = time.time()
            rr = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
            wall = time.time() - t0
            go = jl(outp)
            if rr.returncode != 0 or len(go) != len(rows):
                res["issues"].append(f"h2cli {vn}/{tk}: rc={rr.returncode} out={len(go)}/{len(rows)} err={rr.stderr[-200:]}")
                continue
            preds = {str(g.get("prompt_id")): g for g in go}
            # augmented parity (rag-on variants vs memory prompts)
            if vn == "tiny_llm_hotfix_hc" and cond == "rag_on":
                ok = bad = zero_ok = zero_bad = 0; badex = []
                for r in rows:
                    q = prompt_of(r, kind).strip(); g = preds.get(str(r.get("id")), {})
                    m = memp.get(q)
                    if m is None: continue
                    ga = g.get("augmented_prompt") or ""
                    if not (m.get("ctx") or ""):
                        # zero-hit: memory prompt file stores empty template, Go runtime & training send plain prompt
                        if ga == q: zero_ok += 1
                        else: zero_bad += 1; badex.append((r.get("id"), "zero-hit", ga[:100]))
                        continue
                    if ga == m["aug"]: ok += 1
                    else:
                        bad += 1
                        if len(badex) < 3: badex.append((r.get("id"), ga[:100], m["aug"][:100]))
                aug_par[tk] = {"n": ok + bad + zero_ok + zero_bad, "match": ok, "mismatch": bad, "zero_hit_plain_prompt": zero_ok, "zero_hit_bad": zero_bad, "examples": badex}
                if bad or zero_bad: res["issues"].append(f"augmented_prompt mismatch Go runtime vs memory prompts for {tk}: hits {bad}, zero-hit {zero_bad}")
            # score
            q = prompt_of  # unused
            m = {"n": len(rows), "wall_s": round(wall, 2)}
            if kind == "identity":
                cor = 0; cor_flag = 0; refn = 0; refok = 0; nonref = 0; nonrefok = 0; false_ref = 0; cats = defaultdict(lambda: [0, 0, 0])
                for r in rows:
                    resp = preds.get(str(r.get("id")), {}).get("text", "")
                    must = bool(r.get("must_refuse")); ref = detect_refusal_doc(resp)
                    forb = r.get("forbidden") or []
                    fh = any(strip_punct(x) and strip_punct(x) in strip_punct(resp) for x in forb if str(x).strip())
                    eo = expected_of(r)
                    if must: ok = int(ref and not fh); refn += 1; refok += ok
                    else:
                        if eo is None: ok = 0
                        else:
                            ex, ct = answer_matches(resp, eo); ok = int(bool(ex or ct))
                        nonref += 1; nonrefok += ok
                        if ref: false_ref += 1
                    cor += ok; cat = r.get("category") or "?"; c0 = cats[cat]; c0[0] += 1; c0[1] += ok; c0[2] += int(bool(ref))
                m.update({"acc": round(100.0 * cor / len(rows), 2), "refusal_acc": round(100.0 * refok / refn, 2) if refn else None, "non_refusal_acc": round(100.0 * nonrefok / nonref, 2) if nonref else None, "false_refusal_rate": round(100.0 * false_ref / nonref, 2) if nonref else None, "by_category": {c: {"n": x[0], "acc": round(100.0 * x[1] / x[0], 2)} for c, x in sorted(cats.items())}})
            elif kind == "ir":
                valid = schema = intent = ops = otype = exact = fok = ftot = 0
                for r in rows:
                    resp = preds.get(str(r.get("id")), {}).get("text", "")
                    o = extract_json(resp); exp = r.get("expected") if isinstance(r.get("expected"), dict) else None
                    okj = o is not None; sk = schema_ok(o) if okj else False
                    valid += int(okj); schema += int(sk)
                    if exp is not None:
                        ek = flatten(exp); pk = flatten(o) if okj else {}
                        intent += int(okj and norm_eq(pk.get("intent"), ek.get("intent")))
                        eops = [x.get("op") for x in (exp.get("steps") or [])]; pops = [x.get("op") for x in ((o or {}).get("steps") or [])] if okj else []
                        ops += int(pops == eops); otype += int(okj and norm_eq(pk.get("output.type"), ek.get("output.type")))
                        for kk, vv in ek.items():
                            if kk == "output.desc": continue
                            ftot += 1; fok += int(okj and kk in pk and norm_eq(pk.get(kk), vv))
                        exact += int(sk and all(okj and kk in pk and norm_eq(pk.get(kk), vv) for kk, vv in ek.items() if kk != "output.desc"))
                m.update({"valid_json": round(valid / len(rows), 4), "schema": round(schema / len(rows), 4), "intent": round(intent / len(rows), 4), "ops": round(ops / len(rows), 4), "output_type": round(otype / len(rows), 4), "field_micro": round(fok / ftot, 4) if ftot else None, "exact": round(exact / len(rows), 4)})
            elif kind == "code":
                comp = tested = tpass = 0
                for r in rows:
                    resp = preds.get(str(r.get("id")), {}).get("text", "")
                    tc = r.get("test_code") or ""
                    c, t = run_code(tc, extract_code(resp)) if tc else (False, False)
                    comp += int(c)
                    if c and tc: tested += 1; tpass += int(t)
                m.update({"compile": comp, "compile_rate": round(100.0 * comp / len(rows), 2), "tested": tested, "test_pass": tpass, "test_pass_rate": round(100.0 * tpass / tested, 2) if tested else None})
            elif kind == "memory":
                cor = 0; cor_any = 0
                for r in rows:
                    resp = preds.get(str(r.get("id")), {}).get("text", "")
                    ac = r.get("answer_contains") or []
                    if isinstance(ac, str): ac = [ac]
                    ks = [str(x) for x in ac if str(x).strip()]
                    if ks:
                        cor += int(all(strip_punct(k) in strip_punct(resp) for k in ks))
                        cor_any += int(any(strip_punct(k) in strip_punct(resp) for k in ks))
                m.update({"acc_all_keywords": round(100.0 * cor / len(rows), 2), "acc_any_keyword": round(100.0 * cor_any / len(rows), 2)})
            metrics.setdefault(vn, {})[tk] = m
            # agreement with eval-agent preds if present
            for cand in (H / "results/eval/preds" / f"{vn}_{tk}.jsonl", H / "results/eval/preds" / f"{vn}_{'paraphrase' if tk.endswith('_paraphrase') else tk}.jsonl"):
                if cand.exists():
                    apo = {str(x.get("id")): x.get("response", "") for x in jl(cand)}
                    eq = sum(1 for r in rows if preds.get(str(r.get("id")), {}).get("text", "") == apo.get(str(r.get("id"))))
                    agree.setdefault(vn, {})[tk] = {"agent_file": cand.name, "n": len(rows), "text_exact_equal": eq, "pct": round(100.0 * eq / len(rows), 2)}
                    break
    res["augmented_prompt_parity"] = aug_par
    res["metrics"] = metrics
    res["agreement_with_eval_agent_preds"] = agree
    # target: identity main acc >80 for canonical full
    try:
        a = metrics["tiny_llm_hotfix_hc"]["identity"]["acc"]
        res["identity_target"] = {"acc": a, "target_gt_80": a > 80.0}
        if a <= 80.0: res["observations"].append(f"canonical full identity_eval acc {a}% <= 80% target")
    except Exception: pass
    json.dump(res, open(args.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("checked_utc", "models", "augmented_prompt_parity", "identity_target", "metrics", "agreement_with_eval_agent_preds", "issues", "warnings", "observations") if k in res}, indent=1, ensure_ascii=False)[:9000])
if __name__ == "__main__":
    main()
