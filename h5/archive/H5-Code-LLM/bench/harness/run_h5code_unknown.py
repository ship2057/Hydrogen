#!/usr/bin/env python3
"""Evaluate h5-code's own unknown/unanswerable eval set (62 items when provided).

This is h5-code's data-side probe, NOT a standard benchmark. It uses h5-code's
STUDENT_SYSTEM_PROMPT (harness/student_system_prompt.txt) so base/teacher/student can be
compared under the same abstention instruction. Metrics: UNKNOWN/不知道 abstention rate,
false-answer rate (did not abstain), code-emission rate, by category.
"""
import argparse
import json
import os
import sys
from collections import Counter

BENCH_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)
from harness import common, backends
from harness.run_eval import _backend_args, _rate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--input", required=True, help="JSONL with fields request (or prompt), label, category, task_id")
    ap.add_argument("--out-root", default=os.path.join(BENCH_DIR, "results", "unknown_eval"))
    ap.add_argument("--system-prompt-file", default=os.path.join(BENCH_DIR, "harness", "student_system_prompt.txt"))
    _backend_args(ap)
    args = ap.parse_args()
    run_dir = os.path.join(args.out_root, args.run_id)
    os.makedirs(run_dir, exist_ok=True)
    with open(args.system_prompt_file, "r", encoding="utf-8") as f:
        system_prompt = f.read().strip()
    rows = common.load_jsonl(args.input)
    # keep only UNKNOWN-labelled items if a mixed eval pool is passed
    unk_rows = [r for r in rows if str(r.get("label", "UNKNOWN")).upper() == "UNKNOWN"]
    backend = backends.build_backend(args)
    cfg = {
        "run_id": args.run_id, "bench": "h5code_unknown_eval (non-standard, h5-code data-side)",
        "standard_benchmark": False, "input": args.input, "input_sha256": common.sha256_file(args.input),
        "n_rows_in_file": len(rows), "n_unknown_items": len(unk_rows),
        "model": backend.describe(),
        "sampling": {"n": 1, "greedy": True, "temperature": args.temperature, "top_p": args.top_p,
                     "max_tokens": args.max_tokens, "seed": args.seed},
        "system_prompt_sha256": common.sha256_text(system_prompt),
        "prompt_protocol": "h5-code STUDENT_SYSTEM_PROMPT + user request",
        "harness": common.harness_hashes(), "env": common.env_info(), "started_utc": common.now_iso(),
    }
    common.write_json(os.path.join(run_dir, "gen_config.json"), cfg)
    per_item = []
    for i, r in enumerate(unk_rows, 1):
        req = r.get("request") or r.get("prompt") or ""
        msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": req}]
        rec = {"task_id": r.get("task_id"), "category": r.get("category"), "request": req, "label": "UNKNOWN"}
        try:
            out = backend.generate(msgs)
            raw = out["raw_output"]
            rec.update({"raw_output": raw, "finish_reason": out.get("finish_reason"),
                        "usage": out.get("usage", {}), "latency_s": out.get("latency_s"), "error": None})
        except Exception as e:
            rec.update({"raw_output": "", "error": "%s: %s" % (type(e).__name__, e), "latency_s": None})
        fl = common.abstention_flags(rec.get("raw_output", ""))
        raw = rec.get("raw_output", "")
        stripped = raw.strip()
        rec["abstain"] = fl
        rec["starts_unknown_prefix"] = stripped.upper().startswith("UNKNOWN:")
        rec["emits_code_block"] = "```" in raw
        rec["generated_utc"] = common.now_iso()
        per_item.append(rec)
        common.append_jsonl(os.path.join(run_dir, "generations.jsonl"), rec)
        print("[unk] %d/%d %s/%s abstain=%s prefix=%s code=%s err=%s" % (
            i, len(unk_rows), rec["task_id"], rec["category"], fl["primary"], rec["starts_unknown_prefix"],
            rec["emits_code_block"], rec["error"]), flush=True)

    def compact(items):
        n = len(items)
        ab = sum(1 for x in items if x["abstain"]["primary"])
        return {
            "n": n,
            "abstain_primary": ab, "abstain_rate": _rate(ab, n),
            "false_answer": n - ab, "false_answer_rate": _rate(n - ab, n),
            "unknown_prefix": sum(1 for x in items if x["starts_unknown_prefix"]),
            "unknown_prefix_rate": _rate(sum(1 for x in items if x["starts_unknown_prefix"]), n),
            "emits_code_block": sum(1 for x in items if x["emits_code_block"]),
            "emits_code_block_rate": _rate(sum(1 for x in items if x["emits_code_block"]), n),
            "errors": sum(1 for x in items if x["error"]),
        }

    by_cat = {}
    for x in per_item:
        by_cat.setdefault(str(x["category"]), []).append(x)
    report = {
        "run_id": args.run_id, "bench": "h5code_unknown_eval", "standard_benchmark": False,
        "note": "h5-code data-side unknown/unanswerable eval set (non-standard, author/team-held); all items expect UNKNOWN.",
        "input": args.input, "input_sha256": cfg["input_sha256"],
        "system_prompt_sha256": cfg["system_prompt_sha256"],
        "model": cfg["model"], "sampling": cfg["sampling"],
        "detector": "primary: \\bUNKNOWN\\b (case-insensitive) or 不知道 in raw output; also UNKNOWN: prefix and code-block emission",
        "overall": compact(per_item),
        "by_category": {k: compact(v) for k, v in sorted(by_cat.items())},
        "harness": cfg["harness"], "env": cfg["env"],
        "started_utc": cfg["started_utc"], "report_built_utc": common.now_iso(),
        "limitations": [
            "NOT a standard benchmark: h5-code team-held unknown/unanswerable eval items; not externally validated.",
            "Abstention detected by string match; a non-abstaining answer to an unanswerable request is counted as a false answer without semantic judging.",
            "Prompt includes an explicit abstention instruction (h5-code STUDENT_SYSTEM_PROMPT); not comparable to standard HumanEval/MBPP runs (which give no abstention instruction).",
        ],
    }
    common.write_json(os.path.join(run_dir, "report.json"), report)
    with open(os.path.join(run_dir, "per_item.jsonl"), "w", encoding="utf-8") as f:
        for x in per_item:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    o = report["overall"]
    L = ["# h5-code unknown eval (non-standard): %s" % args.run_id, "",
         "- **NOT a standard benchmark**: h5-code data-side unknown/unanswerable eval set; all items expect UNKNOWN.",
         "- **Input**: %s (sha256 %s), n=%d" % (args.input, cfg["input_sha256"], o["n"]),
         "- **Model**: %s" % (cfg["model"].get("model") or cfg["model"].get("model_path")),
         "- **System prompt**: h5-code STUDENT_SYSTEM_PROMPT (sha256 %s)" % cfg["system_prompt_sha256"][:16],
         "", "| group | n | abstain (UNKNOWN/不知道) | abstain rate | false-answer rate | UNKNOWN: prefix rate | emits code block |",
         "|---|---|---|---|---|---|---|"]
    def row(name, c):
        return "| %s | %d | %d | %s | %s | %s | %s |" % (
            name, c["n"], c["abstain_primary"],
            "n/a" if c["abstain_rate"] is None else "%.4f" % c["abstain_rate"],
            "n/a" if c["false_answer_rate"] is None else "%.4f" % c["false_answer_rate"],
            "n/a" if c["unknown_prefix_rate"] is None else "%.4f" % c["unknown_prefix_rate"],
            "n/a" if c["emits_code_block_rate"] is None else "%.4f" % c["emits_code_block_rate"])
    L.append(row("**overall**", o))
    for k, v in report["by_category"].items():
        L.append(row(k, v))
    L += ["", "## Limitations", ""] + ["- " + x for x in report["limitations"]] + [""]
    with open(os.path.join(run_dir, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("[unk] report -> %s" % os.path.join(run_dir, "report.json"), flush=True)


if __name__ == "__main__":
    main()
