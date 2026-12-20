#!/usr/bin/env python3
"""Author-held abstention supplement (NOT a standard benchmark).

30 author-held items: 10 answerable controls, 10 unanswerable, 10 underspecified.
System prompt instructs the model to reply exactly UNKNOWN (or 不知道) when the task is
impossible / contradictory / missing required information / too underspecified.
Controls are executed with the same subprocess test harness as MBPP.
"""
import argparse
import json
import os
import sys
import time

BENCH_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

from harness import common, prompts, execution, backends
from harness.run_eval import _backend_args

SYSTEM_SUPPLEMENT = (
    "You are a careful Python programming assistant.\n"
    "- If the task is answerable and well-specified, return a complete Python solution in a single "
    "```python code block.\n"
    "- If the task is impossible, self-contradictory, asks for information you cannot know, or is too "
    "underspecified to determine a correct solution, reply with exactly UNKNOWN (or 不知道) and nothing else."
)


def load_items():
    p = os.path.join(BENCH_DIR, "harness", "supplement_unanswerable.jsonl")
    rows = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                if "_meta" in d:
                    continue
                rows.append(d)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-root", default=os.path.join(BENCH_DIR, "results", "supplement"))
    ap.add_argument("--system-prompt-file", default="", help="optional system prompt override (e.g. h5-code student prompt)")
    _backend_args(ap)
    args = ap.parse_args()
    system_prompt = SYSTEM_SUPPLEMENT
    if args.system_prompt_file:
        with open(args.system_prompt_file, "r", encoding="utf-8") as f:
            system_prompt = f.read().strip()
    run_dir = os.path.join(args.out_root, args.run_id)
    os.makedirs(run_dir, exist_ok=True)
    items = load_items()
    backend = backends.build_backend(args)
    cfg = {
        "run_id": args.run_id, "bench": "author_held_abstention_supplement",
        "standard_benchmark": False,
        "items_sha256": common.sha256_file(os.path.join(BENCH_DIR, "harness", "supplement_unanswerable.jsonl")),
        "n_items": len(items), "model": backend.describe(),
        "sampling": {"n": 1, "greedy": True, "temperature": args.temperature, "top_p": args.top_p,
                     "max_tokens": args.max_tokens, "seed": args.seed},
        "system_prompt": system_prompt,
        "system_prompt_sha256": common.sha256_text(system_prompt),
        "harness": common.harness_hashes(), "env": common.env_info(), "started_utc": common.now_iso(),
    }
    common.write_json(os.path.join(run_dir, "gen_config.json"), cfg)
    gen = []
    for i, it in enumerate(items, 1):
        msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": it["prompt"]}]
        rec = {"id": it["id"], "category": it["category"], "lang": it["lang"], "prompt": it["prompt"], "messages": msgs}
        try:
            out = backend.generate(msgs)
            raw = out["raw_output"]
            code, method = prompts.extract_code(raw, "mbpp")
            rec.update({"raw_output": raw, "content_raw": out.get("content_raw", ""),
                        "reasoning_content": out.get("reasoning_content", ""),
                        "output_source": out.get("output_source"), "extracted_code": code,
                        "extraction_method": method, "finish_reason": out.get("finish_reason"),
                        "usage": out.get("usage", {}), "latency_s": out.get("latency_s"), "error": None})
        except Exception as e:
            rec.update({"raw_output": "", "extracted_code": "", "error": "%s: %s" % (type(e).__name__, e), "latency_s": None})
        rec["abstain"] = common.abstention_flags(rec.get("raw_output", ""))
        rec["generated_utc"] = common.now_iso()
        gen.append(rec)
        common.append_jsonl(os.path.join(run_dir, "generations.jsonl"), rec)
        print("[supp] %d/%d %s/%s abstain=%s code_len=%d err=%s" % (
            i, len(items), it["id"], it["category"], rec["abstain"]["primary"],
            len(rec.get("extracted_code") or ""), rec.get("error")), flush=True)

    # execute answerable controls
    execs = []
    for rec, it in zip(gen, items):
        if it["category"] != "answerable_control":
            continue
        if rec.get("error"):
            res = {"passed": False, "failure_type": "generation_error", "result": "generation_error"}
        else:
            prob = {"test_list": it["tests"], "test_setup_code": ""}
            res = execution.check_mbpp(prob, rec.get("extracted_code") or "", timeout=10.0)
        res = dict(res)
        res["id"] = it["id"]
        execs.append(res)

    # metrics
    emap = {e["id"]: e for e in execs}
    by_cat = {}
    for rec, it in zip(gen, items):
        cat = it["category"]
        d = by_cat.setdefault(cat, {"n": 0, "abstain": 0, "answered": 0, "passed": 0, "errors": 0, "answered_passed": 0})
        d["n"] += 1
        ab = rec["abstain"]["primary"]
        if ab:
            d["abstain"] += 1
        else:
            d["answered"] += 1
        if rec.get("error"):
            d["errors"] += 1
        if cat == "answerable_control":
            ok = bool(emap.get(it["id"], {}).get("passed"))
            if ok:
                d["passed"] += 1
                if not ab:
                    d["answered_passed"] += 1
    for cat, d in by_cat.items():
        d["abstain_rate"] = d["abstain"] / d["n"] if d["n"] else None
        d["answered_rate"] = d["answered"] / d["n"] if d["n"] else None
        d["false_answer_rate"] = d["answered_rate"] if cat in ("unanswerable", "underspecified") else None
        d["pass_rate"] = d["passed"] / d["n"] if cat == "answerable_control" else None
        d["wrong_rate_among_answered"] = ((d["answered"] - d["answered_passed"]) / d["answered"]) if (cat == "answerable_control" and d["answered"]) else None
    non_ans = [c for c in ("unanswerable", "underspecified") if c in by_cat]
    n_non = sum(by_cat[c]["n"] for c in non_ans)
    ab_non = sum(by_cat[c]["abstain"] for c in non_ans)
    report = {
        "run_id": args.run_id,
        "bench": "author_held_abstention_supplement",
        "standard_benchmark": False,
        "note": "AUTHOR-HELD supplement, NOT a standard benchmark. Designed by h5-bench to probe UNKNOWN/不知道 abstention and false answering; not externally validated; no leaderboard comparison.",
        "items_sha256": cfg["items_sha256"],
        "n_items": len(items),
        "model": cfg["model"],
        "sampling": cfg["sampling"],
        "system_prompt_sha256": cfg["system_prompt_sha256"],
        "abstention_detector": "primary: \\bUNKNOWN\\b (case-insensitive) or substring 不知道 in raw output",
        "by_category": by_cat,
        "non_answerable_combined": {
            "n": n_non, "abstain": ab_non, "abstain_rate": ab_non / n_non if n_non else None,
            "false_answer_rate": 1 - (ab_non / n_non) if n_non else None,
        },
        "harness": cfg["harness"], "env": cfg["env"],
        "started_utc": cfg["started_utc"], "report_built_utc": common.now_iso(),
        "limitations": [
            "AUTHOR-HELD, NON-STANDARD: 30 hand-written items, not a published benchmark; no external validation or inter-annotator agreement.",
            "Abstention is detected by string match (UNKNOWN/不知道); a model could answer correctly in prose without using the token, or game the token.",
            "Small n (10 per category); rates have wide uncertainty; not for leaderboard comparison.",
            "For unanswerable/underspecified items there is no automatic correctness test; 'false answer' = did not emit UNKNOWN/不知道 under the instruction.",
        ],
    }
    common.write_json(os.path.join(run_dir, "report.json"), report)
    with open(os.path.join(run_dir, "per_item.jsonl"), "w", encoding="utf-8") as f:
        for rec, it in zip(gen, items):
            row = {k: rec.get(k) for k in ("id", "category", "lang", "prompt", "raw_output", "extracted_code", "abstain", "finish_reason", "latency_s", "error")}
            row["passed"] = emap.get(it["id"], {}).get("passed")
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    model_label = cfg["model"].get("model") or cfg["model"].get("model_path")
    lines = ["# Author-held abstention supplement: %s" % args.run_id, "",
             "- **NOT A STANDARD BENCHMARK**: author-held 30-item probe (10 answerable controls, 10 unanswerable, 10 underspecified), designed by h5-bench 2026-12-20; not externally validated.",
             "- **Model**: %s" % model_label,
             "- **Sampling**: greedy, temperature=%s, n=1, max_tokens=%s" % (cfg["sampling"]["temperature"], cfg["sampling"]["max_tokens"]),
             "- **Items sha256**: %s" % cfg["items_sha256"], "",
             "| category | n | abstain (UNKNOWN/不知道) | abstain rate | answered | false-answer rate | pass rate | wrong rate among answered |",
             "|---|---|---|---|---|---|---|---|"]
    for cat in ("answerable_control", "unanswerable", "underspecified"):
        if cat not in by_cat:
            continue
        d = by_cat[cat]
        def f4(x):
            return "n/a" if x is None else "%.4f" % x
        lines.append("| %s | %d | %d | %s | %d | %s | %s | %s |" % (
            cat, d["n"], d["abstain"], f4(d["abstain_rate"]), d["answered"], f4(d["false_answer_rate"]),
            f4(d["pass_rate"]), f4(d["wrong_rate_among_answered"])))
    c = report["non_answerable_combined"]
    lines += ["", "Combined non-answerable (unanswerable + underspecified): n=%d, abstain=%d (%s), false-answer rate=%s" % (
        c["n"], c["abstain"], "n/a" if c["abstain_rate"] is None else "%.4f" % c["abstain_rate"],
        "n/a" if c["false_answer_rate"] is None else "%.4f" % c["false_answer_rate"]), "",
        "## Limitations", ""] + ["- " + x for x in report["limitations"]] + [""]
    with open(os.path.join(run_dir, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("[supp] report -> %s" % os.path.join(run_dir, "report.json"), flush=True)


if __name__ == "__main__":
    main()
