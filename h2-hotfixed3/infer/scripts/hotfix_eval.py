#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""H2-hotfix runtime eval runner: identity / IR / code via Go h2cli, scored with the
h2_base eval rubrics (eval_lib/eval_identity.py, eval_ir.py, eval_code.py, eval_common.py).

Conditions: rag_on | rag_off | random | summary | broken | nomem
  rag_on  = -mem-index <rag_raw> -context-hits K -context-chars C (mode auto)
  rag_off = no -mem-index (plain prompt)
  random  = -mem-index <rag_raw> ... -mem-mode random   (random_retrieval ablation)
  summary = -mem-index <rag_summary> ...                (compression ablation)
  broken  = -mem-index <rag_broken> ...                 (broken compression ablation)
  nomem   = no -mem-index (for tinyllm_hotfix_nomem.h2m)
Outputs per run: <out>/<tag>_<task>_<condition>.csv, <out>/<tag>_<task>_rows.jsonl (append),
<out>/<tag>_<task>_<condition>_summary.json.
"""
import argparse, hashlib, csv, hashlib, json, os, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "eval_lib"))
import eval_common as C
import eval_identity
import eval_ir
import eval_code

def shaf(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h2cli", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", required=True, choices=["identity", "ir", "code", "paraphrase"])
    ap.add_argument("--eval-file", required=True, help="jsonl file, or comma-separated list (code)")
    ap.add_argument("--condition", default="rag_on")
    ap.add_argument("--rag-index", default="")
    ap.add_argument("--rag-summary-index", default="")
    ap.add_argument("--rag-broken-index", default="")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--c", type=int, default=1200)
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--variant", default="")
    ap.add_argument("--tag", default="hotfix")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--no-repeat-ngram", type=int, default=0)
    ap.add_argument("--stop-strings", default="", help="JSON list or comma-separated; default empty")
    ap.add_argument("--code-rename", action="store_true", help="enable deterministic execution-layer code rename (first top-level def -> prompt signature name)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rows = []
    files = [f.strip() for f in a.eval_file.split(",") if f.strip()]
    for f in files:
        for ln in open(f, encoding="utf-8"):
            ln = ln.strip()
            if ln:
                r = json.loads(ln)
                r["_source_file"] = os.path.basename(f)
                rows.append(r)
    if a.limit:
        rows = rows[: a.limit]
    # per-task exact prompts (W(u) for IR; verbatim for identity/dialogue/code)
    task_for_prompt = "identity" if a.task == "paraphrase" else a.task
    task_rows = []
    for r in rows:
        row = dict(r)
        row["_prompt"] = C.prompt_for_task(r, task_for_prompt)
        task_rows.append(row)
    cond = a.condition
    mem_index = ""
    mem_mode = "auto"
    if cond in ("rag_on", "random"):
        mem_index = a.rag_index
        mem_mode = "random" if cond == "random" else "auto"
    elif cond == "summary":
        mem_index = a.rag_summary_index or a.rag_index
    elif cond == "broken":
        mem_index = a.rag_broken_index or a.rag_index
    use_mem = bool(mem_index) and cond not in ("rag_off", "nomem")
    if use_mem and not os.path.isfile(mem_index):
        print("missing mem index:", mem_index); sys.exit(2)
    variant = a.variant or ("%s_%s" % (a.tag, cond))
    tag = "%s_%s_%s" % (a.tag, a.task, cond)
    with tempfile.TemporaryDirectory() as td:
        inp = os.path.join(td, "in.jsonl"); outp = os.path.join(td, "go.jsonl"); bsum = os.path.join(td, "sum.json")
        with open(inp, "w", encoding="utf-8") as f:
            for idx, row in enumerate(task_rows):
                rid = str(row.get("id", idx))
                f.write(json.dumps({"id": rid, "prompt": row["_prompt"]}, ensure_ascii=False) + "\n")
        cmd = [a.h2cli, "-llm-model", a.model, "-in", inp, "-jsonl-out", outp, "-max-new", str(a.max_new),
               "-threads", str(a.threads), "-batch-summary", bsum]
        if use_mem:
            cmd += ["-mem-index", mem_index, "-context-hits", str(a.k), "-context-chars", str(a.c), "-mem-mode", mem_mode]
        if a.repetition_penalty != 1.0:
            cmd += ["-repetition-penalty", str(a.repetition_penalty)]
        if a.no_repeat_ngram:
            cmd += ["-no-repeat-ngram", str(a.no_repeat_ngram)]
        if a.stop_strings:
            cmd += ["-stop-strings", a.stop_strings]
        if a.code_rename:
            cmd += ["-code-rename"]
        t0 = time.time()
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=7200)
        wall = time.time() - t0
        if r.returncode != 0:
            print("h2cli failed", r.returncode, r.stdout.decode()[-500:], r.stderr.decode()[-500:]); sys.exit(1)
        go_rows = [json.loads(l) for l in open(outp, encoding="utf-8") if l.strip()]
    preds = {}
    meta = {}
    for idx, g in enumerate(go_rows):
        rid = str(g.get("prompt_id", idx))
        preds[rid] = {"id": rid, "response": g.get("text", "")}
        ret = g.get("retrieval") or {}
        meta[rid] = {"rag_on": use_mem, "condition": cond, "mem_index": os.path.basename(mem_index) if use_mem else "",
                     "mem_mode": mem_mode if use_mem else "", "k": a.k if use_mem else 0, "c": a.c if use_mem else 0,
                     "augmented_prompt": g.get("augmented_prompt") or "", "retrieved_top5": [{"doc_id": h.get("doc_id"), "path": h.get("path"), "score": h.get("score"), "snippet": (h.get("snippet") or "")[:160]} for h in (ret.get("hits") or [])],
                     "retrieval_latency_ms": ret.get("latency_ms"), "n_prompt": g.get("n_prompt"), "n_generated": g.get("n_generated"),
                     "ms_prefill": g.get("ms_prefill"), "ms_decode": g.get("ms_decode"), "finish_reason": g.get("finish_reason"),
                     "model_file_sha256": g.get("model_file_sha256"), "tokens": g.get("tokens"),
                     "repetition_penalty": a.repetition_penalty, "no_repeat_ngram": a.no_repeat_ngram, "stop_strings": a.stop_strings,
                     "response_raw": g.get("text_raw"), "code_rename_enabled": a.code_rename,
                     "code_rename_requested": (g.get("code_rename") or {}).get("requested"),
                     "code_rename_from": (g.get("code_rename") or {}).get("from"),
                     "code_rename_applied": (g.get("code_rename") or {}).get("applied")}
    if a.task in ("identity", "paraphrase"):
        out = eval_identity.evaluate_variant(task_rows, preds, {}, variant)
        for o in out:
            o.update(meta.get(str(o["id"]), {}))
        scored = [o for o in out if o.get("correct") not in ("", None)]
        def acc(rs):
            vals = [int(x["correct"]) for x in rs if x.get("correct") not in ("", None)]
            return round(sum(vals) / len(vals), 4) if vals else None
        cats = {}
        for o in out:
            if o.get("correct") not in ("", None):
                c0 = cats.setdefault(o["category"], [0, 0]); c0[0] += 1; c0[1] += int(o["correct"])
        catsum = {k: {"n": v[0], "correct": v[1], "acc": round(v[1] / v[0], 4)} for k, v in sorted(cats.items())}
        refu = [o for o in out if int(o.get("must_refuse") or 0) == 1]
        nonrefu = [o for o in out if int(o.get("must_refuse") or 0) == 0]
        idcat = [o for o in out if o.get("category") == "identity"]
        summary = {"variant": variant, "task": a.task, "condition": cond, "rag_on": use_mem, "model": a.model,
                   "model_file_sha256": meta.get(str(out[0]["id"]), {}).get("model_file_sha256") if out else "",
                   "mem_index": os.path.basename(mem_index) if use_mem else "", "mem_mode": mem_mode if use_mem else "",
                   "k": a.k if use_mem else 0, "c": a.c if use_mem else 0, "max_new": a.max_new, "threads": a.threads,
                   "repetition_penalty": a.repetition_penalty, "no_repeat_ngram": a.no_repeat_ngram, "stop_strings": a.stop_strings,
                   "code_rename": a.code_rename,
                   "n": len(out), "n_scored": len(scored), "accuracy": acc(out),
                   "identity_category_acc": acc(idcat), "identity_category_n": len(idcat),
                   "refusal_acc": acc(refu), "refusal_n": len(refu), "non_refusal_acc": acc(nonrefu), "non_refusal_n": len(nonrefu),
                   "by_category": catsum, "wall_ms_total": round(wall * 1000.0, 1), "rows_jsonl": os.path.join(a.out_dir, "%s_%s_rows.jsonl" % (a.tag, a.task))}
        rows_out = out
        csv_fields = ["variant", "id", "category", "must_refuse", "prompt", "expected", "response", "refused", "match_contains", "correct", "forbidden_hit", "rag_on", "condition", "retrieved_top5"]
    elif a.task == "ir":
        out = eval_ir.evaluate_variant(task_rows, preds, {}, variant)
        for o in out:
            o.update(meta.get(str(o["id"]), {}))
        summ = eval_ir.summarize({variant: out})[0]
        summary = dict(summ); summary.update({"task": a.task, "condition": cond, "rag_on": use_mem, "model": a.model,
                   "mem_index": os.path.basename(mem_index) if use_mem else "", "mem_mode": mem_mode if use_mem else "",
                   "k": a.k if use_mem else 0, "c": a.c if use_mem else 0, "max_new": a.max_new, "threads": a.threads,
                   "repetition_penalty": a.repetition_penalty, "no_repeat_ngram": a.no_repeat_ngram, "stop_strings": a.stop_strings,
                   "wall_ms_total": round(wall * 1000.0, 1), "rows_jsonl": os.path.join(a.out_dir, "%s_%s_rows.jsonl" % (a.tag, a.task))})
        rows_out = out
        csv_fields = ["variant", "id", "valid_json", "schema_valid", "intent_ok", "ops_ok", "output_type_ok", "field_acc", "exact_ir", "error", "response", "rag_on", "condition"]
    else:
        work_root = os.path.join(a.out_dir, "code_work")
        os.makedirs(work_root, exist_ok=True)
        out = eval_code.evaluate_variant(task_rows, preds, variant, work_root)
        for o in out:
            o.update(meta.get(str(o["id"]), {}))
            o["source_file"] = next((r.get("_source_file", "") for r in task_rows if str(r.get("id")) == str(o["id"])), "")
        summ = eval_code.summarize({variant: out})[0]
        sf = {}
        for o in out:
            k2 = o.get("source_file", "")
            st = sf.setdefault(k2, {"n": 0, "compile_ok": 0, "with_tests": 0, "task_pass": 0})
            st["n"] += 1
            if o.get("compile_ok") not in ("", None):
                st["compile_ok"] += int(o["compile_ok"])
            if o.get("test_mode") in ("tests", "test_code") and o.get("task_pass") not in ("", None):
                st["with_tests"] += 1; st["task_pass"] += int(o["task_pass"])
        summary = dict(summ); summary.update({"task": a.task, "condition": cond, "rag_on": use_mem, "model": a.model,
                   "mem_index": os.path.basename(mem_index) if use_mem else "", "mem_mode": mem_mode if use_mem else "",
                   "k": a.k if use_mem else 0, "c": a.c if use_mem else 0, "max_new": a.max_new, "threads": a.threads,
                   "repetition_penalty": a.repetition_penalty, "no_repeat_ngram": a.no_repeat_ngram, "stop_strings": a.stop_strings,
                   "by_source_file": sf, "wall_ms_total": round(wall * 1000.0, 1), "rows_jsonl": os.path.join(a.out_dir, "%s_%s_rows.jsonl" % (a.tag, a.task))})
        rows_out = out
        csv_fields = ["variant", "id", "source_file", "kind", "compile_ok", "compile_error", "test_mode", "tests_total", "tests_passed", "unit_pass", "task_pass", "first_error", "extraction_method", "code_chars", "response", "response_raw", "code_rename_applied", "code_rename_from", "code_rename_requested", "rag_on", "condition"]
    # write raw rows (append) + csv + summary
    rows_jsonl = os.path.join(a.out_dir, "%s_%s_rows.jsonl" % (a.tag, a.task))
    with open(rows_jsonl, "a", encoding="utf-8") as f:
        for o in rows_out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    csv_path = os.path.join(a.out_dir, "%s.csv" % tag)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore"); w.writeheader()
        for o in rows_out:
            w.writerow(o)
    sum_path = os.path.join(a.out_dir, "%s_summary.json" % tag)
    if use_mem and mem_index and os.path.isfile(mem_index):
        try:
            summary["mem_index_sha256"] = hashlib.sha256(open(mem_index, "rb").read()).hexdigest()
        except Exception:
            pass
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("EVAL", a.task, cond, "->", json.dumps({k: summary.get(k) for k in ("n", "accuracy", "identity_category_acc", "refusal_acc", "valid_json_rate", "schema_valid_rate", "intent_acc", "exact_ir_acc", "compile_rate", "test_pass_rate", "unit_test_acc_micro", "wall_ms_total") if k in summary}, ensure_ascii=False))
    print(" wrote", csv_path, rows_jsonl, sum_path)

if __name__ == "__main__":
    main()
