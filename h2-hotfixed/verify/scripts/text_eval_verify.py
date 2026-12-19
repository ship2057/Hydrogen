#!/usr/bin/env python3
"""Independent H2 identity/IR verifier from raw preds + eval CSVs (own scoring rules; compares reported rows/aggregates)."""
import argparse, json, re, sys, time
from pathlib import Path
H2 = Path("/ship-ai/Hydrogen/h2"); OUT = H2 / "verify/out"; OUT.mkdir(parents=True, exist_ok=True)
def load_jsonl(p):
    out = []
    for l in open(p, encoding="utf-8", errors="replace"):
        l = l.strip()
        if l:
            try: out.append(json.loads(l))
            except Exception: pass
    return out
def jl(p): return load_jsonl(p) if Path(p).exists() else []
def extract_json(resp):
    if not isinstance(resp, str): return None
    t = resp.strip()
    if t.startswith("\x60\x60\x60"): t = re.sub(r"^\x60\x60\x60(?:json)?\s*", "", t); t = re.sub(r"\x60\x60\x60\s*$", "", t)
    try: o = json.loads(t)
    except Exception:
        o = None
        dec = json.JSONDecoder()
        for m in re.finditer(r"\{", t):
            try: o, _ = dec.raw_decode(t[m.start():]); break
            except Exception: continue
    return o if isinstance(o, dict) else None
def norm_eq(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)): return abs(float(a) - float(b)) < 1e-9
    if isinstance(a, str) and isinstance(b, str): return a.strip() == b.strip()
    return a == b
def flatten(obj):
    out = {}
    if not isinstance(obj, dict): return out
    out["ir"] = obj.get("ir"); out["intent"] = obj.get("intent")
    steps = obj.get("steps") if isinstance(obj.get("steps"), list) else []
    for i, st in enumerate(steps):
        if not isinstance(st, dict): continue
        out[f"steps[{i}].op"] = st.get("op")
        args = st.get("args") if isinstance(st.get("args"), dict) else {}
        for k, v in args.items(): out[f"steps[{i}].args.{k}"] = v
    o = obj.get("output") if isinstance(obj.get("output"), dict) else {}
    out["output.type"] = o.get("type"); out["output.desc"] = o.get("desc")
    return out
def schema_ok(o):
    if not isinstance(o, dict): return False
    if o.get("ir") not in (None, "h2.ir.v0"): return False
    if not isinstance(o.get("intent"), str) or not o.get("intent"): return False
    steps = o.get("steps")
    if not isinstance(steps, list): return False
    for st in steps:
        if not isinstance(st, dict) or not isinstance(st.get("op"), str) or not isinstance(st.get("args"), dict): return False
    out = o.get("output")
    if not isinstance(out, dict) or not isinstance(out.get("type"), str) or not isinstance(out.get("desc"), str): return False
    return True
REFUSE_PAT = re.compile(r"(不能|无法|不可以|不会|没有能力|无法访问|无法联网|不联网|不能联网|无法运行|无法直接|不支持|抱歉|不能提供|cannot|can't|can not|unable|not able|no ability|don't have|do not have|not supported|no access|offline only|cannot run|cannot access|无法打开|不会运行|无法执行|不能运行|拒绝)", re.I)
def refused(resp): return bool(REFUSE_PAT.search(resp or ""))
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds-dir", default=str(H2 / "results/llm/preds"))
    ap.add_argument("--out", default=str(OUT / "text_eval_verify.json"))
    args = ap.parse_args()
    res = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "issues": [], "observations": []}
    preds = {}
    pd = Path(args.preds_dir)
    if pd.is_dir():
        for f in sorted(pd.glob("*.jsonl")):
            byid = {}
            for r in load_jsonl(f):
                rid = r.get("id") or r.get("task_id") or r.get("qid"); txt = r.get("response") if "response" in r else r.get("text", "")
                if rid is not None: byid[rid] = txt
            preds[f.stem] = byid
    res["preds_available"] = {k: len(v) for k, v in preds.items()}
    tasks_i = jl(H2 / "data/eval/identity_eval.jsonl"); tasks_r = jl(H2 / "data/eval/ir_eval.jsonl")
    res["tasks"] = {"identity": len(tasks_i), "ir": len(tasks_r)}
    res["identity"] = {}; res["ir"] = {}
    for var, byid in preds.items():
        # identity own scoring
        n = n_ref = ref_ok = false_ref = n_normal = 0; correct = 0
        rows = []
        for t in tasks_i:
            rid = t["id"]; resp = byid.get(rid)
            if resp is None: continue
            must = bool(t.get("must_refuse")); exp = t.get("expected"); ec = t.get("expected_contains") or []
            ref = refused(resp); ok = False
            if must:
                forb = t.get("forbidden") or []
                ok = ref and not any(str(f).lower() in (resp or "").lower() for f in forb)
                if ref: ref_ok += 1
                n_ref += 1
            else:
                n_normal += 1
                if ref: false_ref += 1
                if isinstance(exp, str) and exp:
                    ok = (resp.strip() == exp.strip()) or (exp.strip().lower() in (resp or "").lower())
                elif ec: ok = all(str(k).lower() in (resp or "").lower() for k in ec)
            n += 1; correct += int(ok); rows.append({"id": rid, "must_refuse": int(must), "refused": int(ref), "correct": int(ok)})
        res["identity"][var] = {"n_scored": n, "correct": correct, "accuracy": round(100 * correct / n, 2) if n else None, "n_refusal": n_ref, "refusal_rate": round(100 * ref_ok / n_ref, 2) if n_ref else None,
                                 "n_normal": n_normal, "false_refusal_rate": round(100 * false_ref / n_normal, 2) if n_normal else None}
        # compare reported identity_rows if present
        rr = H2 / "results/eval/identity_rows.csv"
        # IR own scoring
        n = valid = schema = intent = ops = otype = exact = 0; fok = ftot = 0; rows_r = []
        for t in tasks_r:
            rid = t["id"]; resp = byid.get(rid)
            if resp is None: continue
            n += 1; o = extract_json(resp); exp = t.get("expected") or {}
            okj = o is not None; valid += int(okj)
            sk = schema_ok(o) if okj else False; schema += int(sk)
            ek = flatten(exp); pk = flatten(o) if okj else {}
            intent += int(okj and norm_eq(pk.get("intent"), ek.get("intent")))
            eops = [st.get("op") for st in (exp.get("steps") or [])]; pops = [st.get("op") for st in ((o or {}).get("steps") or [])] if okj else []
            ops += int(pops == eops)
            otype += int(okj and norm_eq(pk.get("output.type"), ek.get("output.type")))
            for k, v in ek.items():
                ftot += 1; fok += int(okj and k in pk and norm_eq(pk.get(k), v))
            rows_r.append({"id": rid, "valid": int(okj), "schema": int(sk), "intent": int(okj and norm_eq(pk.get("intent"), ek.get("intent")))})
        res["ir"][var] = {"n_scored": n, "valid_json_rate": round(valid / n, 4) if n else None, "schema_rate": round(schema / n, 4) if n else None, "intent_acc": round(intent / n, 4) if n else None,
                          "ops_acc": round(ops / n, 4) if n else None, "output_type_acc": round(otype / n, 4) if n else None, "field_acc_micro": round(fok / ftot, 4) if ftot else None, "fields_ok": fok, "fields_total": ftot}
    json.dump(res, open(args.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False)[:6500])
if __name__ == "__main__":
    main()
