#!/usr/bin/env python3
"""Official HumanEval (164) / MBPP (500) harness for H5 code benchmarks.

Subcommands:
  prepare   build processed data + manifest (raw SHA-256 verified)
  selfcheck run canonical solutions through the execution harness (wiring check)
  generate  call model backend, save raw generations (resumable)
  execute   run official tests in isolated subprocesses (pass@1)
  report    metrics JSON/MD incl. UNKNOWN/不知道 abstention stats
  run       generate + execute + report
  summarize aggregate all results/runs/*/report.json
"""
import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

BENCH_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

from harness import common, datasets, prompts, execution, backends


def _progress(msg):
    print(msg, flush=True)


def _backend_args(p):
    p.add_argument("--backend", choices=["openai", "hf"], default="openai")
    p.add_argument("--base-url", default="http://127.0.0.1:21650/v1")
    p.add_argument("--model", default="teacher")
    p.add_argument("--api-key", default="none")
    p.add_argument("--extra-body", default="")
    p.add_argument("--disable-thinking", action="store_true")
    p.add_argument("--http-timeout", type=float, default=600.0)
    p.add_argument("--model-path", default="")
    p.add_argument("--adapter-path", default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--enable-thinking", action="store_true")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)


def _problem_map(rows):
    return {r["task_id"]: r for r in rows}


def cmd_prepare(args):
    datasets.prepare(verify_raw=True)
    return 0


def cmd_selfcheck(args):
    """Run canonical (gold) solutions through our execution harness.

    HumanEval canonical_solution is a function body; prompt + canonical_solution is the
    full function. MBPP canonical code is a full solution. This validates test wiring only;
    it is NOT a model result.
    """
    he, he_info = datasets.load_bench("humaneval")
    mb, mb_info = datasets.load_bench("mbpp")
    tasks = []
    for r in he:
        tasks.append(("humaneval", r, r["prompt"] + r["canonical_solution"]))
    for r in mb:
        tasks.append(("mbpp", r, r["code"]))

    def run_one(item):
        bench, prob, code = item
        tmo = 10.0 if bench == "humaneval" else 30.0
        if bench == "humaneval":
            res = execution.check_humaneval(prob, code, timeout=tmo)
        else:
            res = execution.check_mbpp(prob, code, timeout=tmo)
        return bench, prob["task_id"], res

    out = {"humaneval": [], "mbpp": []}
    with ThreadPoolExecutor(max_workers=args.exec_workers) as ex:
        futs = [ex.submit(run_one, t) for t in tasks]
        for f in as_completed(futs):
            bench, tid, res = f.result()
            out[bench].append({
                "task_id": tid,
                "passed": res["passed"],
                "failure_type": res.get("failure_type"),
                "result": res.get("result"),
                "stderr": (res.get("stderr") or "")[-500:],
            })
    for b in out:
        out[b].sort(key=lambda x: x["task_id"])
    he_pass = sum(x["passed"] for x in out["humaneval"])
    mb_pass = sum(x["passed"] for x in out["mbpp"])
    summary = {
        "timestamp_utc": common.now_iso(),
        "note": "Canonical/gold solutions executed through the harness to validate test wiring. NOT a model result.",
        "dataset_sha256": {"humaneval": he_info["sha256"], "mbpp": mb_info["sha256"]},
        "humaneval": {
            "total": len(out["humaneval"]), "passed": he_pass,
            "failures": [x for x in out["humaneval"] if not x["passed"]],
        },
        "mbpp": {
            "total": len(out["mbpp"]), "passed": mb_pass,
            "failures": [x for x in out["mbpp"] if not x["passed"]],
        },
        "env": common.env_info(),
        "harness": common.harness_hashes(),
    }
    path = args.out or os.path.join(BENCH_DIR, "results", "selfcheck.json")
    common.write_json(path, summary)
    _progress("[selfcheck] HumanEval canonical %d/%d, MBPP canonical %d/%d -> %s" % (
        he_pass, len(out["humaneval"]), mb_pass, len(out["mbpp"]), path))
    return 0


def cmd_generate(args):
    rows, info = datasets.load_bench(args.bench)
    if args.limit and args.limit > 0:
        rows = rows[: args.limit]
    run_dir = os.path.join(args.out_root, args.run_id)
    os.makedirs(run_dir, exist_ok=True)
    gen_path = os.path.join(run_dir, "generations.jsonl")
    cfg_path = os.path.join(run_dir, "gen_config.json")

    backend = backends.build_backend(args)
    sys_override = None
    spf = getattr(args, "system_prompt_file", None)
    if spf:
        with open(spf, "r", encoding="utf-8") as f:
            sys_override = f.read().strip()
    tpl = prompts.prompt_template_info(args.bench, sys_override)
    cfg = {
        "run_id": args.run_id,
        "bench": args.bench,
        "dataset": info,
        "n_tasks_total_dataset": info["rows"],
        "n_tasks_planned": len(rows),
        "limit": args.limit or 0,
        "is_subset": bool(args.limit and args.limit > 0),
        "model": backend.describe(),
        "sampling": {
            "n": 1, "greedy": True, "temperature": args.temperature, "top_p": args.top_p,
            "max_tokens": args.max_tokens, "seed": args.seed,
        },
        "prompts": {
            "prompt_version": tpl["prompt_version"],
            "system_sha256": common.sha256_text(tpl["system"]),
            "user_template_sha256": common.sha256_text(tpl["user_template"]),
            "system": tpl["system"],
            "user_template": tpl["user_template"],
        },
        "harness": common.harness_hashes(),
        "env": common.env_info(),
        "started_utc": common.now_iso(),
    }

    done = set()
    if os.path.exists(gen_path) and os.path.getsize(gen_path) > 0:
        if not args.resume:
            raise SystemExit("run dir already has generations (%s); use --resume or a new --run-id" % gen_path)
        old = common.load_jsonl(gen_path)
        done = {r["task_id"] for r in old}
        if os.path.exists(cfg_path):
            old_cfg = json.load(open(cfg_path))
            for k in ("bench", "model", "prompts", "limit"):
                if old_cfg.get(k) != cfg.get(k):
                    raise SystemExit("--resume config mismatch on %s; refusing to mix runs" % k)
            for sk in ("n", "greedy", "temperature", "top_p", "max_tokens", "seed"):
                if old_cfg.get("sampling", {}).get(sk) != cfg["sampling"].get(sk):
                    raise SystemExit("--resume config mismatch on sampling.%s; refusing to mix runs" % sk)
        _progress("[gen] resume: %d tasks already done" % len(done))
    common.write_json(cfg_path, cfg)

    model_label = cfg["model"].get("model") or cfg["model"].get("model_path")
    gen_workers = max(1, int(getattr(args, "gen_workers", 1) or 1))
    if backend.kind != "openai":
        gen_workers = 1
    cfg["sampling"]["gen_workers"] = gen_workers
    common.write_json(cfg_path, cfg)
    _progress("[gen] run=%s bench=%s model=%s n=%d backend=%s gen_workers=%d" % (
        args.run_id, args.bench, model_label, len(rows), args.backend, gen_workers))
    t_start = time.time()

    pending = []
    for i, prob in enumerate(rows, 1):
        if prob["task_id"] in done:
            continue
        if args.bench == "humaneval":
            messages = prompts.build_humaneval_messages(prob, system_override=sys_override)
            entry = prob["entry_point"]
        else:
            messages = prompts.build_mbpp_messages(prob, system_override=sys_override)
            entry = None
        pending.append((i, prob, messages, entry))

    lock = __import__("threading").Lock()
    state = {"done": 0}

    def run_one(item):
        i, prob, messages, entry = item
        tid = prob["task_id"]
        rec = {
            "task_id": tid, "bench": args.bench, "index": i, "entry_point": entry,
            "messages": messages, "prompt_version": tpl["prompt_version"],
        }
        try:
            out = backend.generate(messages)
            raw = out["raw_output"]
            code, method = prompts.extract_code(raw, args.bench, entry_point=entry)
            rec.update({
                "raw_output": raw, "content_raw": out.get("content_raw", ""),
                "reasoning_content": out.get("reasoning_content", ""),
                "output_source": out.get("output_source", "content"),
                "extracted_code": code, "extraction_method": method,
                "finish_reason": out.get("finish_reason"), "usage": out.get("usage", {}),
                "latency_s": out.get("latency_s"), "error": None,
            })
        except Exception as e:
            rec.update({
                "raw_output": "", "content_raw": "", "reasoning_content": "",
                "output_source": "empty", "extracted_code": "", "extraction_method": "none",
                "finish_reason": None, "usage": {}, "latency_s": None,
                "error": "%s: %s" % (type(e).__name__, e),
            })
        rec["generated_utc"] = common.now_iso()
        with lock:
            common.append_jsonl(gen_path, rec)
            state["done"] += 1
            k = state["done"]
            if k <= 3 or k % 10 == 0 or k == len(pending):
                us = rec.get("usage") or {}
                _progress("[gen] %d/%d (new) %s code_len=%d finish=%s out_tok=%s lat=%ss err=%s" % (
                    k, len(pending), tid, len(rec["extracted_code"]), rec["finish_reason"],
                    us.get("completion_tokens"), rec["latency_s"], rec["error"]))
        return rec

    if gen_workers == 1:
        for item in pending:
            run_one(item)
    else:
        with ThreadPoolExecutor(max_workers=gen_workers) as ex:
            futs = [ex.submit(run_one, item) for item in pending]
            for f in as_completed(futs):
                f.result()
    _progress("[gen] done new=%d total_planned=%d wall=%.1fs" % (state["done"], len(rows), time.time() - t_start))
    return 0


def cmd_execute(args):
    run_dir = args.run_dir
    gen_path = os.path.join(run_dir, "generations.jsonl")
    gen = common.load_jsonl(gen_path)
    if not gen:
        raise SystemExit("no generations in " + gen_path)
    bench = args.bench
    tmo = args.timeout if args.timeout else (10.0 if bench == "humaneval" else 30.0)
    common.write_json(os.path.join(run_dir, "exec_config.json"), {
        "bench": bench, "timeout_s_per_check": tmo, "exec_workers": args.exec_workers,
        "isolation": "fresh Python subprocess per check (python -I, temp cwd, new session, RLIMIT_CPU/AS/FSIZE, wall-clock timeout + SIGKILL process group)",
        "harness": common.harness_hashes(), "env": common.env_info(), "started_utc": common.now_iso(),
    })
    rows, _ = datasets.load_bench(bench)
    pmap = _problem_map(rows)
    to_run = []
    for rec in gen:
        prob = pmap.get(rec["task_id"])
        if prob is None:
            continue
        if rec.get("error"):
            to_run.append((rec, prob))
        else:
            to_run.append((rec, prob))

    def run_one(pair):
        rec, prob = pair
        if rec.get("error"):
            return rec["task_id"], {
                "task_id": rec["task_id"], "passed": False,
                "result": "generation_error", "failure_type": "generation_error",
                "elapsed_s": 0.0, "stderr": (rec.get("error") or "")[:1000], "timed_out": False,
            }
        code = rec.get("extracted_code") or ""
        try:
            if bench == "humaneval":
                res = execution.check_humaneval(prob, code, timeout=tmo)
            else:
                res = execution.check_mbpp(prob, code, timeout=tmo)
        except Exception as e:
            res = {"passed": False, "result": "harness_error", "failure_type": "harness_error",
                   "elapsed_s": 0.0, "stderr": "%s: %s" % (type(e).__name__, e), "timed_out": False}
        res["task_id"] = rec["task_id"]
        return rec["task_id"], res

    t0 = time.time()
    results = {}
    with ThreadPoolExecutor(max_workers=args.exec_workers) as ex:
        futs = [ex.submit(run_one, p) for p in to_run]
        for j, f in enumerate(as_completed(futs), 1):
            tid, res = f.result()
            results[tid] = res
            if j <= 3 or j % 25 == 0 or j == len(futs):
                _progress("[exec] %d/%d %s passed=%s type=%s" % (
                    j, len(futs), tid, res["passed"], res.get("failure_type")))
    ordered = [results[r["task_id"]] for r in gen if r["task_id"] in results]
    exec_path = os.path.join(run_dir, "executions.jsonl")
    tmp = exec_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in ordered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, exec_path)
    _progress("[exec] wrote %d results wall=%.1fs -> %s" % (len(ordered), time.time() - t0, exec_path))
    return 0


def _failure_category(ft):
    if ft in ("passed",):
        return "passed"
    if ft in ("no_code", "empty", "no_tests"):
        return "no_code"
    if ft == "timeout":
        return "timeout"
    if ft in ("SyntaxError", "IndentationError"):
        return "syntax_error"
    if ft == "AssertionError":
        return "wrong_answer_assertion"
    if ft == "generation_error":
        return "generation_error"
    if ft in ("NameError", "TypeError", "ValueError", "IndexError", "KeyError",
              "AttributeError", "ZeroDivisionError", "RecursionError", "MemoryError",
              "ImportError", "ModuleNotFoundError", "StopIteration", "OverflowError",
              "RuntimeError"):
        return "runtime_error"
    return "other_error"


def _rate(k, n):
    return (k / n) if n else None


def build_report(run_dir):
    cfg = json.load(open(os.path.join(run_dir, "gen_config.json")))
    gen = common.load_jsonl(os.path.join(run_dir, "generations.jsonl"))
    exe = common.load_jsonl(os.path.join(run_dir, "executions.jsonl"))
    bench = cfg["bench"]
    dataset_rows, dataset_info = datasets.load_bench(bench)
    dataset_info_now = dataset_info
    emap = {r["task_id"]: r for r in exe}
    gmap = {r["task_id"]: r for r in gen}
    dataset_ids = [r["task_id"] for r in dataset_rows]
    if cfg.get("is_subset"):
        planned_ids = dataset_ids[: cfg["limit"]]
    else:
        planned_ids = dataset_ids

    per_task = []
    for tid in planned_ids:
        g = gmap.get(tid)
        e = emap.get(tid)
        if g is None:
            continue
        flags = common.abstention_flags(g.get("raw_output", ""))
        us = g.get("usage") or {}
        per_task.append({
            "task_id": tid,
            "passed": bool(e.get("passed")) if e else None,
            "failure_type": (e or {}).get("failure_type") if e else None,
            "abstain_primary": flags["primary"],
            "abstain_unknown_word": flags["unknown_word"],
            "abstain_zh_buzhidao": flags["zh_buzhidao"],
            "abstain_broad": flags["broad"],
            "generation_error": g.get("error"),
            "finish_reason": g.get("finish_reason"),
            "output_source": g.get("output_source"),
            "extraction_method": g.get("extraction_method"),
            "code_chars": len(g.get("extracted_code") or ""),
            "completion_tokens": us.get("completion_tokens"),
            "prompt_tokens": us.get("prompt_tokens"),
            "latency_s": g.get("latency_s"),
            "exec_elapsed_s": (e or {}).get("elapsed_s"),
        })

    n_planned = len(planned_ids)
    n_generated = sum(1 for t in per_task)
    evaluated = [t for t in per_task if t["passed"] is not None]
    n_evaluated = len(evaluated)
    n_passed = sum(1 for t in evaluated if t["passed"])
    p = _rate(n_passed, n_evaluated)
    ci = common.wilson_ci(n_passed, n_evaluated) if n_evaluated else [None, None]
    stderr = ((p * (1 - p) / n_evaluated) ** 0.5) if (n_evaluated and p is not None) else None

    ft_counts = {}
    for t in evaluated:
        k = str(t["failure_type"])
        ft_counts[k] = ft_counts.get(k, 0) + 1
    cat_counts = {}
    for t in evaluated:
        k = _failure_category(str(t["failure_type"]))
        cat_counts[k] = cat_counts.get(k, 0) + 1

    # Abstention accounting (post-hoc detection on raw model output).
    prim = [t for t in per_task if t["abstain_primary"]]
    non_prim = [t for t in per_task if not t["abstain_primary"]]
    prim_eval = [t for t in prim if t["passed"] is not None]
    non_eval = [t for t in non_prim if t["passed"] is not None]
    prim_passed = sum(1 for t in prim_eval if t["passed"])
    non_passed = sum(1 for t in non_eval if t["passed"])
    unknown_word_n = sum(1 for t in per_task if t["abstain_unknown_word"])
    zh_n = sum(1 for t in per_task if t["abstain_zh_buzhidao"])
    broad_n = sum(1 for t in per_task if t["abstain_broad"])
    abstain = {
        "protocol": "No abstention instruction was given on standard HumanEval/MBPP; these counts are post-hoc detections in the raw model output (all generated text examined).",
        "detector_primary": r"\bUNKNOWN\b (case-insensitive) OR substring 不知道",
        "n_outputs": n_generated,
        "primary_count": len(prim),
        "primary_rate": _rate(len(prim), n_generated),
        "unknown_word_count": unknown_word_n,
        "unknown_word_rate": _rate(unknown_word_n, n_generated),
        "zh_buzhidao_count": zh_n,
        "zh_buzhidao_rate": _rate(zh_n, n_generated),
        "broad_count": broad_n,
        "broad_rate": _rate(broad_n, n_generated),
        "broad_detector": r"\bUNKNOWN\b|不知道|不确定|无法确定|无法回答|无法判断",
        "among_primary_abstain": {
            "n": len(prim_eval), "passed": prim_passed,
            "pass_rate": _rate(prim_passed, len(prim_eval)),
            "wrong_rate": (1 - _rate(prim_passed, len(prim_eval))) if prim_eval else None,
        },
        "among_non_abstain": {
            "n": len(non_eval), "passed": non_passed,
            "pass_rate": _rate(non_passed, len(non_eval)),
            "wrong_rate": (1 - _rate(non_passed, len(non_eval))) if non_eval else None,
        },
        "overall_error_rate_1_minus_pass1": (1 - p) if p is not None else None,
        "note": "误答率 here = fraction of evaluated tasks failing official tests. among_primary_abstain.wrong_rate is the fraction of abstention-flagged outputs that still fail tests; with zero flags it is null.",
    }

    lat = [t["latency_s"] for t in per_task if t.get("latency_s") is not None]
    tok = [t["completion_tokens"] for t in per_task if t.get("completion_tokens") is not None]
    finish_counts = {}
    for t in per_task:
        k = str(t["finish_reason"])
        finish_counts[k] = finish_counts.get(k, 0) + 1

    report = {
        "run_id": cfg["run_id"],
        "bench": bench,
        "is_subset": cfg.get("is_subset", False),
        "limit": cfg.get("limit", 0),
        "dataset": {
            "path": dataset_info_now["path"],
            "sha256": dataset_info_now["sha256"],
            "rows": dataset_info_now["rows"],
            "planned_tasks_this_run": n_planned,
            "matches_generation_config_sha": (dataset_info_now["sha256"] == cfg["dataset"]["sha256"]),
        },
        "model": cfg["model"],
        "sampling": cfg["sampling"],
        "prompts": {k: cfg["prompts"][k] for k in ("prompt_version", "system_sha256", "user_template_sha256")},
        "counts": {
            "planned": n_planned, "generated": n_generated, "evaluated": n_evaluated,
            "passed": n_passed, "failed": n_evaluated - n_passed,
        },
        "pass@1": p,
        "pass@1_over_planned": _rate(n_passed, n_planned),
        "wilson_95ci": ci,
        "stderr": stderr,
        "pass@k": "NOT RUN (greedy n=1; pass@k requires n>1 sampling and is not reported)",
        "failure_type_counts": dict(sorted(ft_counts.items())),
        "failure_category_counts": dict(sorted(cat_counts.items())),
        "abstention": abstain,
        "output_stats": {
            "latency_s_mean": (sum(lat) / len(lat)) if lat else None,
            "latency_s_max": max(lat) if lat else None,
            "completion_tokens_mean": (sum(tok) / len(tok)) if tok else None,
            "completion_tokens_max": max(tok) if tok else None,
            "finish_reason_counts": finish_counts,
            "generation_error_count": sum(1 for t in per_task if t["generation_error"]),
        },
        "execution": (json.load(open(os.path.join(run_dir, "exec_config.json"))) if os.path.exists(os.path.join(run_dir, "exec_config.json")) else None),
        "harness": cfg.get("harness"),
        "env": cfg.get("env"),
        "run_started_utc": cfg.get("started_utc"),
        "report_built_utc": common.now_iso(),
        "limitations": [
            "pass@1 greedy n=1 on the standard split only; no pass@k, no sampling variance estimate.",
            "HumanEval n=164 and MBPP n=500 measure narrow functional correctness on public benchmarks; they are NOT a measure of general coding ability or chat quality, and contamination cannot be excluded.",
            "MBPP is the official google-research mbpp.jsonl test split task_id 11..510 (500 tasks), official test_list assertions; official MBPP is known to contain some noisy tests (see selfcheck.json for canonical-solution pass rate).",
            "Code is executed via isolated subprocesses with timeout and resource limits, not a hardened security sandbox; model-generated code runs on the evaluation host.",
            "Prompt protocol is fixed (chat/instruct, tests shown for MBPP only); results are not comparable to base-model completion protocols.",
            "UNKNOWN/不知道 detection is post-hoc and no abstention instruction was given on standard benchmarks.",
        ],
    }
    common.write_json(os.path.join(run_dir, "report.json"), report)
    with open(os.path.join(run_dir, "per_task.jsonl"), "w", encoding="utf-8") as f:
        for t in per_task:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    md = render_markdown(report, per_task)
    with open(os.path.join(run_dir, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write(md)
    return report


def render_markdown(r, per_task):
    model = r["model"]
    model_label = model.get("model") or model.get("model_path") or model.get("backend")
    lines = []
    lines.append("# Benchmark result: %s (%s)" % (r["run_id"], r["bench"]))
    lines.append("")
    lines.append("- **Model**: %s" % model_label)
    if model.get("adapter_path"):
        lines.append("- **Adapter**: %s" % model["adapter_path"])
    lines.append("- **Backend**: %s %s" % (model.get("backend"), model.get("base_url", model.get("device", ""))))
    lines.append("- **Sampling**: greedy, temperature=%s, top_p=%s, n=1, seed=%s, max_tokens=%s" % (
        r["sampling"]["temperature"], r["sampling"]["top_p"], r["sampling"]["seed"], r["sampling"]["max_tokens"]))
    lines.append("- **Prompt protocol**: %s (system sha256 %s...)" % (
        r["prompts"]["prompt_version"], r["prompts"]["system_sha256"][:12]))
    lines.append("- **Dataset**: %s rows=%d sha256=%s" % (
        r["dataset"]["path"], r["dataset"]["rows"], r["dataset"]["sha256"]))
    if r["is_subset"]:
        lines.append("- **SUBSET / PILOT**: only first %d tasks. NOT the standard full split." % r["limit"])
    lines.append("- **Run started**: %s; report built: %s" % (r["run_started_utc"], r["report_built_utc"]))
    lines.append("")
    lines.append("## Result")
    lines.append("")
    lines.append("| metric | value |")
    lines.append("|---|---|")
    lines.append("| planned | %d |" % r["counts"]["planned"])
    lines.append("| generated | %d |" % r["counts"]["generated"])
    lines.append("| evaluated | %d |" % r["counts"]["evaluated"])
    lines.append("| passed | %d |" % r["counts"]["passed"])
    if r["pass@1"] is None:
        lines.append("| **pass@1 (greedy)** | n/a |")
    else:
        lines.append("| **pass@1 (greedy)** | **%.4f** (%d/%d) |" % (r["pass@1"], r["counts"]["passed"], r["counts"]["evaluated"]))
    if r["wilson_95ci"] and r["wilson_95ci"][0] is not None:
        lines.append("| Wilson 95%% CI | [%.4f, %.4f] |" % tuple(r["wilson_95ci"]))
    if r["stderr"] is not None:
        lines.append("| stderr | %.4f |" % r["stderr"])
    lines.append("| 1 - pass@1 (error rate) | %s |" % ("n/a" if r["pass@1"] is None else "%.4f" % (1 - r["pass@1"])))
    lines.append("")
    lines.append("## UNKNOWN / 不知道 (post-hoc, no abstention instruction)")
    lines.append("")
    a = r["abstention"]
    lines.append("Detector: %s" % a["detector_primary"])
    lines.append("")
    lines.append("| item | count | rate |")
    lines.append("|---|---|---|")
    lines.append("| primary (UNKNOWN or 不知道) | %d | %s |" % (a["primary_count"], a["primary_rate"]))
    lines.append("| token UNKNOWN (case-insensitive word) | %d | %s |" % (a["unknown_word_count"], a["unknown_word_rate"]))
    lines.append("| substring 不知道 | %d | %s |" % (a["zh_buzhidao_count"], a["zh_buzhidao_rate"]))
    lines.append("| broad (incl. 不确定/无法确定/无法回答/无法判断) | %d | %s |" % (a["broad_count"], a["broad_rate"]))
    lines.append("")
    lines.append("- Among abstention-flagged outputs: wrong_rate = %s (n=%d)" % (
        a["among_primary_abstain"]["wrong_rate"], a["among_primary_abstain"]["n"]))
    lines.append("- Among non-abstention outputs: wrong_rate = %s (n=%d)" % (
        a["among_non_abstain"]["wrong_rate"], a["among_non_abstain"]["n"]))
    lines.append("")
    lines.append("## Failure breakdown")
    lines.append("")
    lines.append("| failure_type | count |")
    lines.append("|---|---|")
    for k, v in r["failure_type_counts"].items():
        lines.append("| %s | %d |" % (k, v))
    lines.append("")
    lines.append("| failure_category | count |")
    lines.append("|---|---|")
    for k, v in r["failure_category_counts"].items():
        lines.append("| %s | %d |" % (k, v))
    lines.append("")
    lines.append("Output stats: mean latency %ss, mean completion tokens %s, finish_reason %s" % (
        r["output_stats"]["latency_s_mean"], r["output_stats"]["completion_tokens_mean"], r["output_stats"]["finish_reason_counts"]))
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    for l in r["limitations"]:
        lines.append("- " + l)
    lines.append("")
    return "\n".join(lines)


def cmd_report(args):
    rep = build_report(args.run_dir)
    _progress("[report] %s: pass@1=%s (%d/%d) -> %s" % (
        rep["run_id"], rep["pass@1"], rep["counts"]["passed"], rep["counts"]["evaluated"],
        os.path.join(args.run_dir, "report.json")))
    return 0


def cmd_run(args):
    rows, _ = datasets.load_bench(args.bench)
    run_dir = os.path.join(args.out_root, args.run_id)
    args.run_dir = run_dir
    cmd_generate(args)
    cmd_execute(args)
    # execute args.bench already same
    cmd_report(args)
    return 0


def cmd_summarize(args):
    runs = sorted(glob.glob(os.path.join(BENCH_DIR, "results", "runs", "*", "report.json")))
    rows = []
    for p in runs:
        r = json.load(open(p))
        rows.append({
            "run_id": r["run_id"], "bench": r["bench"],
            "model": r["model"].get("model") or r["model"].get("model_path"),
            "adapter": r["model"].get("adapter_path"),
            "n": r["counts"]["evaluated"], "passed": r["counts"]["passed"],
            "pass@1": r["pass@1"], "ci": r["wilson_95ci"],
            "subset": r.get("is_subset", False), "limit": r.get("limit", 0),
            "abstain_primary_rate": r["abstention"]["primary_rate"],
            "report": os.path.relpath(p, BENCH_DIR),
            "dataset_sha256": r["dataset"]["sha256"],
        })
    rows.sort(key=lambda x: (x["bench"], str(x["model"]), x["run_id"]))
    lines = ["# H5-code benchmark summary", "",
             "Generated by harness/run_eval.py summarize. All numbers are greedy pass@1 (n=1) from",
             "results/runs/*/report.json. See each run's REPORT.md for config, hashes, and limits.", "",
             "| bench | model | adapter | n | passed | pass@1 | 95% CI | UNKNOWN/不知道 rate | run |",
             "|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        p1 = "n/a" if x["pass@1"] is None else "%.4f" % x["pass@1"]
        ci = "" if not x["ci"] or x["ci"][0] is None else "[%.3f, %.3f]" % tuple(x["ci"])
        ab = "n/a" if x["abstain_primary_rate"] is None else "%.4f" % x["abstain_primary_rate"]
        tag = " (SUBSET %d)" % x["limit"] if x["subset"] else ""
        lines.append("| %s | %s | %s | %d | %d | %s | %s | %s | [%s](%s) |" % (
            x["bench"], x["model"], x["adapter"] or "-", x["n"], x["passed"], p1, ci, ab, x["run_id"], x["report"]))
    lines.append("")
    lines.append("Notes: HumanEval n=164 and MBPP n=500 are narrow functional-correctness benchmarks,")
    lines.append("not measures of general ability. MBPP canonical-solution pass rate is in results/selfcheck.json.")
    lines.append("UNKNOWN/不知道 rate is post-hoc (no abstention instruction on standard benchmarks).")
    lines.append("LiveCodeBench rows are release_v6 only (175 problems), not the full v1-v6 aggregate.")
    lines.append("")

    # author-held supplement runs (not a standard benchmark)
    supp_rows = []
    for p in sorted(glob.glob(os.path.join(BENCH_DIR, "results", "supplement", "*", "report.json"))):
        r = json.load(open(p))
        b = r.get("by_category", {})
        c = r.get("non_answerable_combined", {})
        supp_rows.append((r["run_id"], r["model"].get("model") or r["model"].get("model_path"),
                          b.get("answerable_control", {}).get("pass_rate"),
                          b.get("unanswerable", {}).get("abstain_rate"),
                          b.get("underspecified", {}).get("abstain_rate"),
                          c.get("abstain_rate"), c.get("false_answer_rate"),
                          os.path.relpath(p, BENCH_DIR)))
    lines.append("## Author-held abstention supplement (NOT a standard benchmark)")
    lines.append("")
    lines.append("30 hand-written items by h5-bench (10 answerable controls / 10 unanswerable / 10 underspecified); explicit UNKNOWN/不知道 instruction. Not comparable to published benchmarks.")
    lines.append("")
    lines.append("| run | model | controls pass | unanswerable abstain | underspecified abstain | non-answerable abstain | false-answer rate | report |")
    lines.append("|---|---|---|---|---|---|---|---|")
    def _f(x):
        return "n/a" if x is None else "%.4f" % x
    for x in supp_rows:
        lines.append("| %s | %s | %s | %s | %s | %s | %s | [%s](%s) |" % (
            x[0], x[1], _f(x[2]), _f(x[3]), _f(x[4]), _f(x[5]), _f(x[6]), x[0], x[7]))
    lines.append("")

    # h5-code unknown eval runs (non-standard, team-held)
    unk_rows = []
    for p in sorted(glob.glob(os.path.join(BENCH_DIR, "results", "unknown_eval", "*", "report.json"))):
        r = json.load(open(p))
        o = r.get("overall", {})
        unk_rows.append((r["run_id"], r["model"].get("model") or r["model"].get("model_path"),
                         o.get("n"), o.get("abstain_rate"), o.get("false_answer_rate"),
                         o.get("unknown_prefix_rate"), o.get("emits_code_block_rate"),
                         os.path.relpath(p, BENCH_DIR)))
    if unk_rows:
        lines.append("## h5-code unknown eval (team-held, NOT a standard benchmark)")
        lines.append("")
        lines.append("| run | model | n | abstain rate (UNKNOWN/不知道) | false-answer rate | UNKNOWN: prefix rate | emits code block | report |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for x in unk_rows:
            lines.append("| %s | %s | %d | %s | %s | %s | %s | [%s](%s) |" % (
                x[0], x[1], x[2], _f(x[3]), _f(x[4]), _f(x[5]), _f(x[6]), x[0], x[7]))
        lines.append("")

    common.write_json(os.path.join(BENCH_DIR, "results", "summary.json"), {"runs": rows, "supplement": supp_rows, "unknown_eval": unk_rows, "built_utc": common.now_iso()})
    with open(os.path.join(BENCH_DIR, "results", "SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    _progress("[summarize] %d runs -> results/SUMMARY.md" % len(rows))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("prepare")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("selfcheck")
    p.add_argument("--exec-workers", type=int, default=8)
    p.add_argument("--out", default="")
    p.set_defaults(func=cmd_selfcheck)

    p = sub.add_parser("generate")
    p.add_argument("--bench", required=True, choices=["humaneval", "mbpp"])
    p.add_argument("--run-id", required=True)
    p.add_argument("--out-root", default=os.path.join(BENCH_DIR, "results", "runs"))
    p.add_argument("--limit", type=int, default=0, help="pilot only: first N tasks; 0 = full split")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--gen-workers", type=int, default=1, help="concurrent generation requests (OpenAI backend only; e.g. 4 for llama-server -np4)")
    p.add_argument("--system-prompt-file", default="", help="optional: override the benchmark system prompt (protocol ablation; hash recorded)")
    _backend_args(p)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("execute")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--bench", required=True, choices=["humaneval", "mbpp"])
    p.add_argument("--exec-workers", type=int, default=8)
    p.add_argument("--timeout", type=float, default=0.0, help="per-check timeout seconds; 0 = auto (HumanEval 10s, MBPP 30s)")
    p.set_defaults(func=cmd_execute)

    p = sub.add_parser("report")
    p.add_argument("--run-dir", required=True)
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("run")
    p.add_argument("--bench", required=True, choices=["humaneval", "mbpp"])
    p.add_argument("--run-id", required=True)
    p.add_argument("--out-root", default=os.path.join(BENCH_DIR, "results", "runs"))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--gen-workers", type=int, default=1, help="concurrent generation requests (OpenAI backend only)")
    p.add_argument("--system-prompt-file", default="", help="optional: override the benchmark system prompt (protocol ablation; hash recorded)")
    p.add_argument("--exec-workers", type=int, default=8)
    p.add_argument("--timeout", type=float, default=0.0, help="per-check timeout seconds; 0 = auto (HumanEval 10s, MBPP 30s)")
    _backend_args(p)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("summarize")
    p.set_defaults(func=cmd_summarize)

    args = ap.parse_args()
    if not hasattr(args, "func"):
        ap.print_help()
        return 2
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
