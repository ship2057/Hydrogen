#!/usr/bin/env python3
"""Independent H2 code-eval verifier: validate held-out code tasks + reference solutions; evaluate predicted
responses with a documented extraction rule; py_compile + unit-test rates. Remote, stdlib only."""
import argparse, json, os, re, subprocess, sys, tempfile, time
from pathlib import Path
H2 = Path("/ship-ai/Hydrogen/h2"); OUT = H2 / "verify/out"; OUT.mkdir(parents=True, exist_ok=True)
FENCE = r"\x60{3}"
def extract_code(text):
    """Documented extraction: prefer longest fenced code block (python/py); else cut leading prose before first
    top-level def/class/import/from/@/#; trim trailing CJK prose lines without code tokens."""
    if not isinstance(text, str): return ""
    t = text.replace("\r\n", "\n")
    fences = re.findall(FENCE + r"(?:python|py)?\s*\n(.*?)" + FENCE, t, flags=re.S)
    if fences: t = max(fences, key=len)
    m = re.search(r"(?m)^(?:def |class |from |import |@|#)", t)
    if m and m.start() > 0:
        head = t[:m.start()]
        if not re.search(r"(?m)^\s{4,}\S", head):
            t = t[m.start():]
    lines = t.split("\n")
    while lines and lines[-1].strip() and re.search(r"[\u4e00-\u9fff]", lines[-1]) and not re.search(r"#|def |return |import |\"|'", lines[-1]):
        lines.pop()
    return "\n".join(lines).strip("\n")
def run_case(task, code, timeout=8):
    test_code = task.get("test_code") or ""
    with tempfile.TemporaryDirectory(prefix="h2code_") as td:
        sp = Path(td) / "solution.py"
        try:
            sp.write_text(code, encoding="utf-8")
            c = subprocess.run([sys.executable, "-m", "py_compile", str(sp)], capture_output=True, text=True, timeout=timeout)
            comp = (c.returncode == 0)
        except Exception as e:
            return {"compile": False, "test": False, "err": f"write/compile: {type(e).__name__}: {e}"}
        if not comp: return {"compile": False, "test": False, "err": "py_compile: " + (c.stderr or "")[-160:]}
        try:
            r = subprocess.run([sys.executable, "-c", test_code], cwd=td, capture_output=True, text=True, timeout=timeout)
            ok = (r.returncode == 0)
            return {"compile": True, "test": ok, "err": ("" if ok else (r.stderr or r.stdout)[-160:])}
        except subprocess.TimeoutExpired: return {"compile": True, "test": False, "err": "test timeout"}
        except Exception as e: return {"compile": True, "test": False, "err": f"test run: {type(e).__name__}: {e}"}
def load_jsonl(p):
    rows = []
    for l in open(p, encoding="utf-8", errors="replace"):
        l = l.strip()
        if not l: continue
        try: rows.append(json.loads(l))
        except Exception: pass
    return rows
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=str(H2 / "data/code_eval_tasks.jsonl"))
    ap.add_argument("--preds-dir", default=str(H2 / "results/llm/preds"))
    ap.add_argument("--out", default=str(OUT / "code_eval_verify.json"))
    ap.add_argument("--skip-reference", action="store_true")
    args = ap.parse_args()
    res = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "issues": [], "observations": []}
    tasks = load_jsonl(args.tasks)
    res["tasks"] = {"n": len(tasks), "kinds": {k: sum(1 for r in tasks if r.get("kind") == k) for k in sorted(set(r.get("kind") for r in tasks))},
                    "splits": {k: sum(1 for r in tasks if r.get("split") == k) for k in sorted(set(r.get("split") for r in tasks))},
                    "fields": sorted(tasks[0].keys()) if tasks else [], "ref_verified_flag": sum(1 for r in tasks if r.get("reference_verified")),
                    "unique_ids": len(set(r["id"] for r in tasks)) == len(tasks), "test_code_present": sum(1 for r in tasks if r.get("test_code")),
                    "tests_list_len_total": sum(len(r.get("tests") or []) for r in tasks)}
    if not tasks: res["issues"].append("no code_eval_tasks.jsonl")
    if len(tasks) < 100: res["issues"].append(f"code_eval tasks {len(tasks)} < 100")
    if any(r.get("split") != "test" for r in tasks): res["issues"].append("some code_eval tasks not split=test")
    tr_prompts = set(); tr_ids = set()
    for p in (H2 / "data/teacher_train.jsonl", H2 / "data/all.jsonl", H2 / "llm_from_scratch/data_llm/train.jsonl"):
        if Path(p).exists():
            for r in load_jsonl(p):
                tr_prompts.add((r.get("prompt") or "").strip()); tr_ids.add(r.get("id"))
    ov = [r["id"] for r in tasks if r["id"] in tr_ids or (r.get("prompt") or "").strip() in tr_prompts]
    res["tasks"]["overlap_with_training_ids_or_prompts"] = ov[:10]; res["tasks"]["n_overlap"] = len(ov)
    if ov: res["issues"].append(f"code_eval tasks overlap training data: {ov[:5]}")
    if not args.skip_reference:
        refs = []
        for r in tasks:
            o = run_case(r, r.get("reference_solution", "")); refs.append({"id": r["id"], "kind": r.get("kind"), **o})
        comp = sum(1 for x in refs if x["compile"]); pas = sum(1 for x in refs if x["test"])
        res["reference"] = {"n": len(refs), "compile": comp, "pass": pas, "compile_rate": round(100 * comp / len(refs), 2), "pass_rate": round(100 * pas / len(refs), 2), "failures": [x for x in refs if not x["test"]][:8]}
        if pas < len(refs): res["issues"].append(f"reference solutions pass {pas}/{len(refs)}")
    preds = {}; pd = Path(args.preds_dir)
    if pd.is_dir():
        for f in sorted(pd.glob("*.jsonl")):
            rows = load_jsonl(f); byid = {}
            for r in rows:
                rid = r.get("id") or r.get("task_id") or r.get("qid")
                text = r.get("response") if "response" in r else (r.get("prediction") if "prediction" in r else r.get("text", ""))
                if rid is not None: byid[rid] = text
            preds[f.stem] = byid
    else: res["observations"].append(f"preds dir missing: {pd}")
    res["preds"] = {}
    for name, byid in preds.items():
        rs = []
        for r in tasks:
            if r["id"] not in byid: continue
            code = extract_code(byid[r["id"]]); o = run_case(r, code)
            rs.append({"id": r["id"], "kind": r.get("kind"), "extracted_chars": len(code), **o})
        if not rs: res["preds"][name] = {"n": 0, "note": "no matching task ids"}; continue
        comp = sum(1 for x in rs if x["compile"]); pas = sum(1 for x in rs if x["test"])
        out = {"n": len(rs), "compile": comp, "pass": pas, "compile_rate": round(100 * comp / len(rs), 2), "pass_rate": round(100 * pas / len(rs), 2)}
        for k in ("function", "patch"):
            sub = [x for x in rs if x["kind"] == k]
            if sub: out[k] = {"n": len(sub), "compile_rate": round(100 * sum(1 for x in sub if x["compile"]) / len(sub), 2), "pass_rate": round(100 * sum(1 for x in sub if x["test"]) / len(sub), 2)}
        res["preds"][name] = out
    json.dump(res, open(args.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False)[:6500])
if __name__ == "__main__":
    main()
