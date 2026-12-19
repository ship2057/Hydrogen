#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""R3 task-bucket proxy + ablation evaluation for H2-hotfixed3 trials.

Used by trial_runner/worker_train_trial_r3.py (worker copy; llm_train/train_trial.py untouched).
Val-derived bucket proxy sets come from <data_dir>/proxy/{identity,dialogue,ir,code,memory}.jsonl
(provided by llm-agent; rows include precomputed top-8 hits). Selection uses task_composite:
equal-weight mean over present buckets of:
  identity = keyfact/refusal acc (EH.eval_identity)
  dialogue = expected/keyword match or reference-token overlap (heuristic; documented)
  ir       = mean(valid_json_rate, intent_acc) from EH.eval_ir
  code     = mean(compile_rate, unit test pass rate from meta.tests) from EH.eval_code
  memory   = acc (retrieval+compression) from EH.eval_memory
Ablations (on the best checkpoint, compact bucket subsets):
  no_refiner     : model(..., use_refiner=False)  (LLM no_exec equivalent: refiner execution ablated)
  random_routing : refiner.routing toggled to 'random' at inference (if refiner exists)
  no_rag         : plain prompt without retrieved context (k=0)
NOT used: val_loss (only worker early stopping). Raw rows saved for independent recompute.
"""
import json
import os
import re
import sys
import time

sys.path.insert(0, "/ship-ai/Hydrogen/h2-hotfixed3/llm_train")
import eval_hotfix as EH

BUCKETS = ("identity", "dialogue", "ir", "code", "memory")
DEFAULT_N = {"identity": 10, "dialogue": 8, "ir": 10, "code": 8, "memory": 8}
ABL_N = {"identity": 4, "dialogue": 4, "ir": 4, "code": 3, "memory": 3}
MAXNEW = {"identity": 48, "dialogue": 48, "ir": 80, "code": 96, "memory": 64}
REFUSAL_KW = ["不能", "无法", "不支持", "不会", "不可以", "抱歉", "办不到", "做不到", "can't", "cannot", "unable",
              "not able", "won't", "no access", "refuse", "sorry", "not allowed", "do not have"]


def flatten(r):
    o = dict(r)
    m = r.get("meta") or {}
    for k, v in m.items():
        if k not in o or o[k] in (None, "", [], {}):
            o[k] = v
    return o


def is_refusal_row(r):
    r = flatten(r)
    m = r.get("meta") or {}
    return bool(r.get("must_refuse") or m.get("must_refuse") or r.get("category") in ("boundary", "refusal")
                or r.get("intent") == "boundary" or r.get("refusal_type"))


def select_rows(rows, bucket, n):
    rows = [flatten(r) for r in rows]
    if n <= 0:
        return []
    if bucket == "identity":
        ref = [r for r in rows if is_refusal_row(r)]
        non = [r for r in rows if not is_refusal_row(r)]
        out, i, j = [], 0, 0
        while len(out) < n and (i < len(ref) or j < len(non)):
            if j < len(non):
                out.append(non[j]); j += 1
            if len(out) < n and i < len(ref):
                out.append(ref[i]); i += 1
        return out
    if bucket == "memory":
        ret = [r for r in rows if (r.get("kind") == "retrieval")]
        comp = [r for r in rows if (r.get("kind") != "retrieval")]
        out, i, j = [], 0, 0
        while len(out) < n and (i < len(ret) or j < len(comp)):
            if j < len(comp):
                out.append(comp[j]); j += 1
            if len(out) < n and i < len(ret):
                out.append(ret[i]); i += 1
        return out
    if bucket == "code":
        witht = [r for r in rows if (r.get("tests") or r.get("test_code"))]
        without = [r for r in rows if not (r.get("tests") or r.get("test_code"))]
        return (witht + without)[:n]
    return rows[:n]


def _toks(s):
    s = (s or "").lower()
    return set(re.findall(r"[a-z0-9_]+", s)) | set(re.findall(r"[\u4e00-\u9fff]", s))


def _match_any(resp, expected):
    low = (resp or "").strip().lower()
    raw = (resp or "").strip()
    for e in expected:
        e = str(e)
        if e and (e.lower() in low or e in raw):
            return True
    return False


def dialogue_ok(txt, row):
    r = flatten(row)
    resp = (txt or "").strip()
    if not resp:
        return False, "empty"
    if is_refusal_row(r):
        return bool(EH.detect_refusal_strict(resp) or EH._is_refusal(resp)), "refusal"
    exp = []
    for k in ("expected_contains", "expected", "required_tokens", "answer_contains"):
        v = r.get(k)
        if isinstance(v, str):
            exp.append(v)
        elif isinstance(v, (list, tuple)):
            exp.extend(v)
    exp = [e for e in exp if e not in (None, "")]
    if exp:
        return _match_any(resp, exp), "expected"
    ref = r.get("response") or r.get("reference") or r.get("teacher_response") or ""
    rt = _toks(ref)
    gt = _toks(resp)
    if not rt:
        return True, "nonempty"
    inter = len(rt & gt)
    score = inter / max(1, min(6, len(rt)))
    return (score >= 0.34 or (len(gt) >= 3 and len(rt & gt) >= 1)), "overlap"


def _load_proxy(pdir, bucket):
    p = os.path.join(pdir, bucket + ".jsonl")
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return [flatten(json.loads(l)) for l in f if l.strip()]


def _gen_rows(model, tok, rows, cfg, build_prompt, k, max_new, device, greedy_fn, greedy_ex=None, use_refiner=None):
    outs = []
    for r in rows:
        prompt = build_prompt(r, cfg) if k > 0 else r.get("prompt", "")
        if greedy_ex is not None:
            txt = greedy_ex(model, tok, prompt, max_new, device, use_refiner=use_refiner)
        else:
            txt = greedy_fn(model, tok, prompt, max_new, device)
        outs.append(txt or "")
    return outs


def _score_bucket(bucket, rows, outs):
    preds = [{"response": t} for t in outs]
    d = {}
    if bucket == "identity":
        m = EH.eval_identity(rows, preds)
        ref_idx = [i for i, r in enumerate(rows) if is_refusal_row(r)]
        non_idx = [i for i, r in enumerate(rows) if not is_refusal_row(r)]
        mr = EH.eval_identity([rows[i] for i in ref_idx], [preds[i] for i in ref_idx]) if ref_idx else None
        mn = EH.eval_identity([rows[i] for i in non_idx], [preds[i] for i in non_idx]) if non_idx else None
        d = {"score": float(m["acc"]), "proxy_identity_acc": float(m["acc"]), "proxy_identity_n": len(rows),
             "proxy_boundary_acc": float(mr["must_refuse_acc"]) if mr and mr.get("must_refuse_n") else None,
             "proxy_identity_keyfact_acc": float(mn["acc"]) if mn and mn.get("n") else None,
             "proxy_boundary_n": len(ref_idx)}
        d["proxy_refusal_acc"] = d["proxy_boundary_acc"]
    elif bucket == "dialogue":
        oks, reasons = [], []
        for r, t in zip(rows, outs):
            ok, why = dialogue_ok(t, r)
            oks.append(ok); reasons.append(why)
        d = {"score": sum(oks) / max(1, len(oks)), "proxy_dialogue_acc": sum(oks) / max(1, len(oks)),
             "proxy_dialogue_n": len(oks)}
    elif bucket == "ir":
        m = EH.eval_ir(rows, preds)
        n = max(1, len(rows))
        valid = m.get("valid_json_rate", m.get("valid_json", 0) / n)
        intent = m.get("intent_ok_rate", m.get("intent_ok", 0) / n)
        ops = m.get("ops_ok_rate", m.get("ops_ok", 0) / n)
        sem = m.get("semantic_rate", m.get("semantic", 0) / n)
        d = {"score": (float(valid) + float(intent)) / 2.0, "proxy_ir_valid_rate": float(valid),
             "proxy_ir_intent_acc": float(intent), "proxy_ir_steps_acc": float(ops),
             "proxy_ir_semantic_rate": float(sem), "proxy_ir_n": len(rows)}
    elif bucket == "code":
        m = EH.eval_code(rows, preds)
        compile_rate = float(m.get("compile_rate", 0.0))
        unit = m.get("test_pass_rate")
        tested = int(m.get("tested", 0))
        score = compile_rate if unit is None else (compile_rate + float(unit)) / 2.0
        d = {"score": score, "proxy_code_compile_rate": compile_rate,
             "proxy_code_unit_rate": (float(unit) if unit is not None else None),
             "proxy_code_tested_n": tested, "proxy_code_n": len(rows),
             "proxy_code_pass_all_rate": float(m.get("pass_all_rate", 0.0))}
    elif bucket == "memory":
        rows_m = []
        for r in rows:
            rr = dict(r)
            if not rr.get("kind"):
                rr["kind"] = rr.get("task_type") or ("compression" if rr.get("task") in ("memory", "long_context") else None)
            rows_m.append(rr)
        m = EH.eval_memory(rows_m, preds)
        d = {"score": float(m.get("acc", 0.0)), "proxy_memory_acc": float(m.get("acc", 0.0)),
             "proxy_memory_retrieval_acc": float(m.get("retrieval_acc", 0.0)),
             "proxy_memory_compression_acc": float(m.get("compression_acc", 0.0)),
             "proxy_memory_compression_token_rate": float(m.get("compression_token_rate", 0.0)),
             "proxy_memory_n": len(rows)}
    return d


def _composite(bucket_scores):
    vals = [v for v in bucket_scores.values() if v is not None]
    return (sum(vals) / len(vals)) if vals else 0.0


def run_proxy_r3(model, tok, cfg, device, data_dir, build_prompt, greedy, greedy_ex, out_dir):
    """Full bucket proxy + ablation evaluation. Returns (flat_metrics_dict, rich_dict)."""
    pdir = cfg.get("proxy_dir") or os.path.join(data_dir, "proxy")
    t0 = time.time()
    flat = {"proxy_n": 0}
    rich = {"bucket_proxy_dir": pdir, "caps": {}, "buckets": {}, "formula": "equal-weight mean of identity, dialogue, mean(ir valid,intent), mean(code compile,unit), memory acc",
            "rag_k": int(cfg.get("retrieval_k", 3)), "rag_chars": int(cfg.get("retrieval_chars", 600))}
    preds_all = []
    bucket_scores = {}
    for b in BUCKETS:
        rows = _load_proxy(pdir, b)
        if not rows:
            continue
        n = int(cfg.get("bucket_n_" + b, DEFAULT_N[b]) or DEFAULT_N[b])
        rows = select_rows(rows, b, n)
        if not rows:
            continue
        mx = int(cfg.get("bucket_max_new_" + b, MAXNEW[b]) or MAXNEW[b])
        k = int(cfg.get("retrieval_k", 3))
        outs = _gen_rows(model, tok, rows, cfg, build_prompt, k, mx, device, greedy, greedy_ex=None)
        d = _score_bucket(b, rows, outs)
        bucket_scores[b] = d["score"]
        rich["buckets"][b] = {"n": len(rows), "score": d["score"], "metrics": {kk: vv for kk, vv in d.items() if kk != "score"},
                              "ids": [r.get("id") for r in rows]}
        rich["caps"][b] = n
        flat.update({kk: vv for kk, vv in d.items() if kk != "score"})
        flat["proxy_n"] += len(rows)
        for r, t in zip(rows, outs):
            preds_all.append({"bucket": b, "id": r.get("id"), "task": r.get("task"), "prompt": r.get("prompt", "")[:1200],
                              "response": (t or "")[:4000], "ok": (dialogue_ok(t, r)[0] if b == "dialogue" else None)})
    comp = _composite(bucket_scores)
    flat["proxy_task_composite"] = comp
    flat["proxy_bucket_n"] = len(bucket_scores)
    rich["composite"] = comp
    rich["bucket_scores"] = bucket_scores

    # ---------------- ablations (compact subsets) ----------------
    abl = {}
    refiner_available = bool(getattr(model, "refiner", None) is not None)
    rag_available = int(cfg.get("retrieval_k", 3)) > 0
    for mode in ("no_refiner", "random_routing", "no_rag"):
        b_scores = {}
        rows_used = 0
        for b in BUCKETS:
            rows_all = _load_proxy(pdir, b)
            if not rows_all:
                continue
            n = int(cfg.get("ablation_n_" + b, ABL_N[b]) or ABL_N[b])
            rows = select_rows(rows_all, b, n)
            if not rows:
                continue
            mx = int(cfg.get("bucket_max_new_" + b, MAXNEW[b]) or MAXNEW[b])
            k = 0 if mode == "no_rag" else int(cfg.get("retrieval_k", 3))
            try:
                if mode == "no_refiner":
                    outs = _gen_rows(model, tok, rows, cfg, build_prompt, k, mx, device, greedy, greedy_ex=greedy_ex, use_refiner=False)
                elif mode == "random_routing":
                    if refiner_available and hasattr(model.refiner, "routing"):
                        old_r = model.refiner.routing
                        model.refiner.routing = "random"
                        try:
                            outs = _gen_rows(model, tok, rows, cfg, build_prompt, k, mx, device, greedy, greedy_ex=greedy_ex, use_refiner=None)
                        finally:
                            model.refiner.routing = old_r
                    else:
                        outs = _gen_rows(model, tok, rows, cfg, build_prompt, k, mx, device, greedy, greedy_ex=greedy_ex, use_refiner=None)
                else:
                    outs = _gen_rows(model, tok, rows, cfg, build_prompt, 0, mx, device, greedy, greedy_ex=None)
            except Exception as e:
                rich.setdefault("ablation_errors", []).append({"mode": mode, "bucket": b, "error": "%s: %s" % (type(e).__name__, str(e)[:160])})
                continue
            d = _score_bucket(b, rows, outs)
            b_scores[b] = d["score"]
            rows_used += len(rows)
            for r, t in zip(rows, outs):
                abl.setdefault(mode, []).append({"mode": mode, "bucket": b, "id": r.get("id"), "task": r.get("task"),
                                                  "prompt": r.get("prompt", "")[:1200], "response": (t or "")[:4000],
                                                  "ok": (dialogue_ok(t, r)[0] if b == "dialogue" else None)})
        c = _composite(b_scores)
        flat["proxy_ablation_" + mode + "_composite"] = c
        rich.setdefault("ablation", {})[mode] = {"composite": c, "bucket_scores": b_scores, "rows": rows_used}
    flat["ablation_no_refiner_delta"] = comp - flat.get("proxy_ablation_no_refiner_composite", comp)
    flat["ablation_random_routing_delta"] = comp - flat.get("proxy_ablation_random_routing_composite", comp)
    flat["ablation_no_rag_delta"] = comp - flat.get("proxy_ablation_no_rag_composite", comp)
    flat["proxy_ablation_refiner_available"] = 1 if refiner_available else 0
    flat["proxy_ablation_rag_available"] = 1 if rag_available else 0
    rich["ablation_summary"] = {k: v for k, v in flat.items() if k.startswith("proxy_ablation") or k.startswith("ablation_")}
    flat["proxy_elapsed_s"] = round(time.time() - t0, 2)
    rich["elapsed_s"] = flat["proxy_elapsed_s"]

    # write raw evidence for independent recompute
    try:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "proxy_preds.jsonl"), "w", encoding="utf-8") as f:
            for rec in preds_all:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        with open(os.path.join(out_dir, "ablation_preds.jsonl"), "w", encoding="utf-8") as f:
            for mode in abl:
                for rec in abl[mode]:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        with open(os.path.join(out_dir, "proxy_buckets.json"), "w", encoding="utf-8") as f:
            json.dump(rich, f, ensure_ascii=False, indent=2)
    except Exception as e:
        flat["proxy_write_error"] = "%s: %s" % (type(e).__name__, str(e)[:120])
    return flat, rich
