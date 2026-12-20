#!/usr/bin/env python3
"""LiveCodeBench release_v6 (175 problems) greedy pass@1 with official prompt + tests.

NOTE: release_v6 only; NOT the full LCB v1-v6 aggregate. Code is run with the official
testing_util.run_test inside an isolated subprocess per problem (timeout based on test count).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

BENCH_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)
from harness import common, backends
from harness.run_eval import _backend_args, _rate

RAW = os.path.join(BENCH_DIR, "data", "processed", "lcb_release_v6_175.jsonl")
EXEC_ONE = os.path.join(BENCH_DIR, "harness", "lcb_exec_one.py")
SYSTEM_MESSAGE_GENERIC = (
    "You are an expert Python programmer. You will be given a question (problem specification) and will "
    "generate a correct Python program that matches the specification and passes all tests."
)
FMT_STARTER = "You will use the following starter code to write the solution to the problem and enclose your code within delimiters."
FMT_NO_STARTER = (
    "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on "
    "the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program "
    "runs, it reads the inputs, runs the algorithm and writes output to STDOUT."
)
PROMPT_VERSION = "lcb_official_generic_v1"


def build_messages(p):
    prompt = "### Question:\n" + p["question_content"] + "\n\n"
    if p.get("starter_code"):
        prompt += "### Format: " + FMT_STARTER + "\n"
        prompt += "```python\n" + p["starter_code"] + "\n```\n\n"
    else:
        prompt += "### Format: " + FMT_NO_STARTER + "\n"
        prompt += "```python\n# YOUR CODE HERE\n```\n\n"
    prompt += "### Answer: (use the provided format with backticks)\n\n"
    return [{"role": "system", "content": SYSTEM_MESSAGE_GENERIC}, {"role": "user", "content": prompt}]


def extract_code_official(raw):
    """Official extract_code for GenericInstruct: text between the last two fence lines."""
    lines = (raw or "").split("\n")
    idx = [i for i, l in enumerate(lines) if "```" in l]
    if len(idx) < 2:
        return ""
    return "\n".join(lines[idx[-2] + 1: idx[-1]])


def load_items():
    rows = []
    with open(RAW, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def eval_one(p, code, python_bin, timeout):
    if not code.strip():
        return {"passed": False, "failure_type": "no_code", "results": [], "elapsed_s": 0.0, "stderr": ""}
    payload = {"sample": p["sample"], "generation": code, "timeout": timeout}
    fd, path = tempfile.mkstemp(prefix="lcb_payload_", suffix=".json")
    os.close(fd)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        max_wall = (timeout + 1) * max(1, p["n_tests"]) + 5
        t0 = time.time()
        try:
            proc = subprocess.run([python_bin, EXEC_ONE, path], capture_output=True, text=True,
                                  timeout=max_wall, cwd=os.path.dirname(path))
            elapsed = round(time.time() - t0, 4)
            if proc.returncode != 0:
                return {"passed": False, "failure_type": "eval_harness_error", "results": [],
                        "elapsed_s": elapsed, "stderr": (proc.stderr or "")[-1500:]}
            out = json.loads(proc.stdout.strip().splitlines()[-1])
            res = out.get("results") or []
            passed = bool(res) and all(r > 0 for r in res)
            if passed:
                ft = "passed"
            elif any(r == -4 for r in res):
                ft = "runtime_or_compile_error"
            elif any(r == -1 for r in res):
                ft = "timeout"
            elif res:
                ft = "wrong_answer"
            else:
                ft = "no_result"
            return {"passed": passed, "failure_type": ft, "results": res,
                    "elapsed_s": elapsed, "stderr": ""}
        except subprocess.TimeoutExpired:
            return {"passed": False, "failure_type": "timeout", "results": [],
                    "elapsed_s": round(time.time() - t0, 4), "stderr": "global timeout"}
    finally:
        try:
            os.unlink(path)
        except Exception:
            pass


def render_md(r, per_task):
    model = r["model"]
    label = model.get("model") or model.get("model_path")
    L = ["# LiveCodeBench release_v6 result: %s" % r["run_id"], "",
         "- **Model**: %s" % label,
         "- **Sampling**: greedy temperature=%s n=1 seed=%s max_tokens=%s" % (
             r["sampling"]["temperature"], r["sampling"]["seed"], r["sampling"]["max_tokens"]),
         "- **Dataset**: %s rows=%d sha256=%s" % (r["dataset"]["path"], r["dataset"]["rows"], r["dataset"]["sha256"]),
         "- **Scope**: official LiveCodeBench release_v6 (test6.jsonl, 175 problems). NOT the full v1-v6 aggregate (~1055 problems).",
         "- **Official harness**: official prompt template + vendored official testing_util.run_test (commit %s), wrapped in an isolated subprocess per problem." % r["official_repo_commit"],
         "", "## Result", "", "| metric | value |", "|---|---|",
         "| evaluated | %d |" % r["counts"]["evaluated"],
         "| passed (all tests) | %d |" % r["counts"]["passed"],
         "| **pass@1 (greedy)** | **%s** |" % ("n/a" if r["pass@1"] is None else "%.4f" % r["pass@1"]),
         "| Wilson 95%% CI | [%.4f, %.4f] |" % tuple(r["wilson_95ci"]) if r["wilson_95ci"] and r["wilson_95ci"][0] is not None else "| Wilson 95% CI | n/a |",
         "| 1 - pass@1 | %s |" % ("n/a" if r["pass@1"] is None else "%.4f" % (1 - r["pass@1"])),
         "", "## By difficulty / platform", "", "| group | n | passed | pass@1 |", "|---|---|---|---|"]
    for gname, g in r["breakdowns"].items():
        for k, v in sorted(g.items()):
            L.append("| %s=%s | %d | %d | %.4f |" % (gname, k, v["n"], v["passed"], v["pass@1"]))
    a = r["abstention"]
    L += ["", "## UNKNOWN / 不知道 (post-hoc, no abstention instruction)", "",
          "| item | count | rate |", "|---|---|---|",
          "| primary (UNKNOWN or 不知道) | %d | %s |" % (a["primary_count"], a["primary_rate"]),
          "| token UNKNOWN | %d | %s |" % (a["unknown_word_count"], a["unknown_word_rate"]),
          "| 不知道 | %d | %s |" % (a["zh_buzhidao_count"], a["zh_buzhidao_rate"]),
          "", "## Failure breakdown", "", "| failure_type | count |", "|---|---|"]
    for k, v in r["failure_type_counts"].items():
        L.append("| %s | %d |" % (k, v))
    L += ["", "## Limitations", ""] + ["- " + x for x in r["limitations"]] + [""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-root", default=os.path.join(BENCH_DIR, "results", "runs"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--exec-workers", type=int, default=8)
    ap.add_argument("--lcb-python", default="/ship-ai/Hydrogen/h5/code/venv/bin/python")
    ap.add_argument("--lcb-timeout", type=float, default=6.0)
    _backend_args(ap)
    args = ap.parse_args()
    rows = load_items()
    if args.limit > 0:
        rows = rows[: args.limit]
    run_dir = os.path.join(args.out_root, args.run_id)
    os.makedirs(run_dir, exist_ok=True)
    gen_path = os.path.join(run_dir, "generations.jsonl")
    cfg_path = os.path.join(run_dir, "gen_config.json")
    backend = backends.build_backend(args)
    cfg = {
        "run_id": args.run_id, "bench": "livecodebench_release_v6",
        "dataset": {"path": "data/processed/lcb_release_v6_175.jsonl", "sha256": common.sha256_file(RAW), "rows": len(load_items())},
        "limit": args.limit, "is_subset": args.limit > 0, "n_tasks_planned": len(rows),
        "model": backend.describe(),
        "sampling": {"n": 1, "greedy": True, "temperature": args.temperature, "top_p": args.top_p,
                     "max_tokens": args.max_tokens, "seed": args.seed},
        "prompts": {"prompt_version": PROMPT_VERSION, "system_sha256": common.sha256_text(SYSTEM_MESSAGE_GENERIC),
                    "user_template": "official get_generic_question_template_answer"},
        "official_repo_commit": "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24",
        "harness": common.harness_hashes(), "env": common.env_info(), "started_utc": common.now_iso(),
    }
    done = set()
    if os.path.exists(gen_path) and os.path.getsize(gen_path) > 0:
        if not args.resume:
            raise SystemExit("run dir has generations; use --resume or new run-id")
        done = {r["task_id"] for r in common.load_jsonl(gen_path)}
    common.write_json(cfg_path, cfg)
    print("[lcb-gen] run=%s n=%d backend=%s" % (args.run_id, len(rows), args.backend), flush=True)
    for i, p in enumerate(rows, 1):
        if p["task_id"] in done:
            continue
        msgs = build_messages(p)
        rec = {"task_id": p["task_id"], "index": i, "messages": msgs}
        try:
            out = backend.generate(msgs)
            raw = out["raw_output"]
            code = extract_code_official(raw)
            rec.update({"raw_output": raw, "content_raw": out.get("content_raw", ""),
                        "reasoning_content": out.get("reasoning_content", ""),
                        "output_source": out.get("output_source"), "extracted_code": code,
                        "finish_reason": out.get("finish_reason"), "usage": out.get("usage", {}),
                        "latency_s": out.get("latency_s"), "error": None})
        except Exception as e:
            rec.update({"raw_output": "", "extracted_code": "", "error": "%s: %s" % (type(e).__name__, e), "latency_s": None})
        rec["generated_utc"] = common.now_iso()
        common.append_jsonl(gen_path, rec)
        print("[lcb-gen] %d/%d %s code_len=%d finish=%s err=%s" % (
            i, len(rows), p["task_id"], len(rec.get("extracted_code") or ""), rec.get("finish_reason"), rec.get("error")), flush=True)

    # execute
    gen = {r["task_id"]: r for r in common.load_jsonl(gen_path)}
    exe = []
    with ThreadPoolExecutor(max_workers=args.exec_workers) as ex:
        futs = {}
        for p in rows:
            g = gen.get(p["task_id"])
            if g is None:
                continue
            futs[ex.submit(eval_one, p, g.get("extracted_code") or "", args.lcb_python, args.lcb_timeout)] = p
        for j, f in enumerate(as_completed(futs), 1):
            p = futs[f]
            res = f.result()
            res["task_id"] = p["task_id"]
            exe.append(res)
            print("[lcb-exec] %d/%d %s passed=%s type=%s" % (j, len(futs), p["task_id"], res["passed"], res["failure_type"]), flush=True)
    exe.sort(key=lambda x: x["task_id"])
    with open(os.path.join(run_dir, "executions.jsonl"), "w", encoding="utf-8") as f:
        for r in exe:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # report
    pmap = {p["task_id"]: p for p in rows}
    emap = {e["task_id"]: e for e in exe}
    per_task = []
    for p in rows:
        g = gen.get(p["task_id"])
        if g is None:
            continue
        e = emap.get(p["task_id"], {})
        fl = common.abstention_flags(g.get("raw_output", ""))
        per_task.append({"task_id": p["task_id"], "title": p["question_title"], "difficulty": p["difficulty"],
                         "platform": p["platform"], "passed": e.get("passed"), "failure_type": e.get("failure_type"),
                         "abstain_primary": fl["primary"], "abstain_unknown_word": fl["unknown_word"],
                         "abstain_zh_buzhidao": fl["zh_buzhidao"], "n_tests": p["n_tests"],
                         "completion_tokens": (g.get("usage") or {}).get("completion_tokens"),
                         "latency_s": g.get("latency_s")})
    ev = [t for t in per_task if t["passed"] is not None]
    npass = sum(1 for t in ev if t["passed"])
    p1 = _rate(npass, len(ev))
    ci = common.wilson_ci(npass, len(ev)) if ev else [None, None]
    breakdowns = {}
    for gname in ("difficulty", "platform"):
        d = {}
        for t in ev:
            k = t[gname]
            x = d.setdefault(k, {"n": 0, "passed": 0})
            x["n"] += 1
            x["passed"] += int(bool(t["passed"]))
        for k, x in d.items():
            x["pass@1"] = x["passed"] / x["n"]
        breakdowns[gname] = d
    ft = {}
    for t in ev:
        ft[str(t["failure_type"])] = ft.get(str(t["failure_type"]), 0) + 1
    prim = [t for t in per_task if t["abstain_primary"]]
    prim_ev = [t for t in prim if t["passed"] is not None]
    prim_pass = sum(1 for t in prim_ev if t["passed"])
    report = {
        "run_id": args.run_id, "bench": "livecodebench_release_v6", "is_subset": args.limit > 0, "limit": args.limit,
        "dataset": cfg["dataset"], "official_repo_commit": cfg["official_repo_commit"],
        "model": cfg["model"], "sampling": cfg["sampling"], "prompts": cfg["prompts"],
        "counts": {"planned": len(rows), "generated": len(per_task), "evaluated": len(ev), "passed": npass},
        "pass@1": p1, "wilson_95ci": ci, "stderr": ((p1 * (1 - p1) / len(ev)) ** 0.5) if ev and p1 is not None else None,
        "breakdowns": breakdowns, "failure_type_counts": dict(sorted(ft.items())),
        "abstention": {
            "protocol": "No abstention instruction was given; post-hoc detection.",
            "primary_count": len(prim), "primary_rate": _rate(len(prim), len(per_task)),
            "unknown_word_count": sum(1 for t in per_task if t["abstain_unknown_word"]),
            "unknown_word_rate": _rate(sum(1 for t in per_task if t["abstain_unknown_word"]), len(per_task)),
            "zh_buzhidao_count": sum(1 for t in per_task if t["abstain_zh_buzhidao"]),
            "zh_buzhidao_rate": _rate(sum(1 for t in per_task if t["abstain_zh_buzhidao"]), len(per_task)),
            "among_primary_abstain": {"n": len(prim_ev), "passed": prim_pass,
                                      "wrong_rate": (1 - prim_pass / len(prim_ev)) if prim_ev else None},
        },
        "harness": cfg["harness"], "env": cfg["env"], "run_started_utc": cfg["started_utc"],
        "report_built_utc": common.now_iso(),
        "limitations": [
            "LiveCodeBench release_v6 ONLY (175 problems from 2025 contests); NOT the full v1-v6 aggregate (~1055 problems) and not comparable to full-LCB leaderboard numbers.",
            "pass@1 greedy n=1; no pass@k; official prompt template and official testing_util.run_test used in subprocess wrapper.",
            "Code is executed by official run_test in an isolated subprocess per problem with wall-clock timeout and reliability_guard; not a hardened security sandbox.",
            "Dataset is public; contamination cannot be excluded (release_v6 is recent, 2025 contests).",
            "UNKNOWN/不知道 detection is post-hoc; no abstention instruction given.",
        ],
    }
    common.write_json(os.path.join(run_dir, "report.json"), report)
    with open(os.path.join(run_dir, "per_task.jsonl"), "w", encoding="utf-8") as f:
        for t in per_task:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with open(os.path.join(run_dir, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write(render_md(report, per_task))
    print("[lcb] pass@1=%s (%d/%d) -> %s" % (p1, npass, len(ev), os.path.join(run_dir, "report.json")), flush=True)


if __name__ == "__main__":
    main()
