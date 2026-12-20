"""Ask the teacher to solve our template tasks; validate by execution; write JSONL."""
import argparse, concurrent.futures as cf, json, os, random, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import task_templates as ta
import task_templates_b as tb
import task_templates_c as tc
import task_templates_d as td
import task_templates_e as te
from common import check_code_syntax, clean_text, extract_json, run_tests, sha1
from teacher_client import chat

ALL_FAMS = [ta.fam_string_ops, ta.fam_caesar, ta.fam_rle, ta.fam_list_ops, ta.fam_numbers, ta.fam_dict_ops,
            tb.fam_sliding, tb.fam_prefix, tb.fam_chunk_rotate, tb.fam_intervals, tb.fam_two_sum, tb.fam_top_k,
            tb.fam_matrix, tb.fam_grid, tb.fam_binary_search, tb.fam_primes, tb.fam_gcd, tb.fam_fib, tb.fam_roman,
            tb.fam_dates, tb.fam_stacks, tc.fam_ledger, tc.fam_inventory, tc.fam_grades, tc.fam_game_of_life,
            tc.fam_state, tc.fam_version, tc.fam_checksum, tc.fam_bits, tc.fam_graphs, tc.fam_dp,
            tc.fam_text_parsing, tc.fam_validation, tc.fam_vectors, tc.fam_schedule,
            td.fam_digits_extra, td.fam_string_extra, td.fam_identifiers, td.fam_list_extra, td.fam_math_extra,
            td.fam_stats, td.fam_records, td.fam_time_utils, td.fam_games, td.fam_encoding, td.fam_rpn,
            td.fam_freeform_small, te.fam_word_games, te.fam_list_more, te.fam_nested_dict, te.fam_text_more,
            te.fam_numbers_more, te.fam_geometry, te.fam_shopping, te.fam_queue, te.fam_validation_more,
            te.fam_sorting, te.fam_dp_more, te.fam_matrix_more, te.fam_arrival, te.fam_file_names]
# families held out entirely for template eval (unseen families)
EVAL_FAMS = {"fam_caesar", "fam_roman", "fam_dates", "fam_stacks", "fam_graphs", "fam_text_more", "fam_validation_more", "fam_encoding", "fam_dp_more"}

SYSTEM = ("You are a Python coding teacher. Solve the programming task with clean, correct Python using only the standard library. "
          "Output ONLY a JSON object with keys: reasoning (1-2 sentences, at most 40 words), code (a string with the complete function, no markdown fences).")


def task_id(sp, split):
    return "tpl_" + sha1(split + "|" + sp["family"] + "|" + sp["fn_name"] + "|" + sp["description"])[:12]


def build_pool():
    rng = random.Random(20261220)
    pool = {"train": [], "eval": []}
    for fam in ALL_FAMS:
        for sp in fam(rng):
            sp = ta.finalize(sp)
            split = "eval" if fam.__name__ in EVAL_FAMS else "train"
            sp["split"] = split
            sp["task_id"] = task_id(sp, split)
            pool[split].append(sp)
    return pool


def validate(sp, item):
    if not isinstance(item, dict):
        return None, "not a dict"
    code = item.get("code", "")
    reasoning = clean_text(str(item.get("reasoning", "")))
    if not isinstance(code, str) or not code.strip() or "```" in code:
        return None, "bad code"
    code = code.strip() + "\n"
    if len(code.splitlines()) > 60:
        return None, "code too long"
    low = code.lower()
    for bad in ("placeholder", "todo", "notimplemented", "your code here"):
        if bad in low:
            return None, "placeholder"
    ok, msg = check_code_syntax(code, sp["fn_name"])
    if not ok:
        return None, "syntax: " + msg
    if not (8 <= len(reasoning) <= 400):
        return None, "reasoning length"
    res = run_tests(code, sp["tests"], timeout=8.0)
    if not res.get("compiled") or res.get("passed") != res.get("total"):
        return None, "failed tests: %s" % str(res.get("failed", res.get("error")))[:200]
    rec = {
        "task_id": sp["task_id"], "source": "template", "split": sp["split"], "family": sp["family"],
        "title": sp["title"], "function_name": sp["fn_name"], "prompt": sp["prompt"],
        "description": sp["description"], "solution": code, "reasoning": reasoning,
        "tests": sp["tests"], "public_tests": sp["public_tests"], "private_tests": sp["private_tests"],
        "n_tests": len(sp["tests"]), "test_source": "template_ref",
        "ref_code": sp["ref_code"],
    }
    return rec, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=750)
    ap.add_argument("--temperature", type=float, default=0.25)
    ap.add_argument("--only", default="", help="comma separated split filter")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    pool = build_pool()
    if args.selftest:
        print({k: len(v) for k, v in pool.items()})
        for k, v in pool.items():
            mn = min(len(x["private_tests"]) for x in v)
            print(k, "min private tests", mn, "min total", min(len(x["tests"]) for x in v))
        return
    os.makedirs(args.out_dir, exist_ok=True)
    lock = threading.Lock()
    t0 = time.time()
    for split in ("train", "eval"):
        if args.only and split not in args.only.split(","):
            continue
        out_path = os.path.join(args.out_dir, "template_%s.jsonl" % split)
        done = set()
        if os.path.exists(out_path):
            for line in open(out_path, encoding="utf-8"):
                line = line.strip()
                if line:
                    try:
                        done.add(json.loads(line)["task_id"])
                    except Exception:
                        pass
        todo = [sp for sp in pool[split] if sp["task_id"] not in done]
        stats = {"split": split, "total": len(pool[split]), "already": len(done), "todo": len(todo),
                 "accepted": 0, "rejected": 0, "reasons": {}}
        fout = open(out_path, "a", encoding="utf-8")
        rawf = open(os.path.join(args.out_dir, "..", "logs", "template_raw_%s.jsonl" % split), "a", encoding="utf-8")

        def work(sp):
            user = "Task: %s\n\nExamples:\n%s\n\nReturn the JSON object." % (sp["description"], "\n".join(sp["public_tests"]))
            r = chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                     max_tokens=args.max_tokens, temperature=args.temperature)
            return sp, r

        with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(work, sp) for sp in todo]
            for i, fut in enumerate(cf.as_completed(futs)):
                try:
                    sp, r = fut.result()
                except Exception as e:
                    print("worker err", repr(e)[:160], flush=True)
                    continue
                rec = None
                reason = "call failed"
                if r["ok"]:
                    item = extract_json(r["content"])
                    rec, reason = validate(sp, item)
                with lock:
                    if rec is None:
                        stats["rejected"] += 1
                        key = reason.split(":")[0]
                        stats["reasons"][key] = stats["reasons"].get(key, 0) + 1
                    else:
                        stats["accepted"] += 1
                        rec["elapsed"] = round(r["elapsed"], 2)
                        rec["teacher_completion_tokens"] = r["usage"].get("completion_tokens")
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                    rawf.write(json.dumps({"task_id": sp["task_id"], "ok": r["ok"], "reason": reason,
                                           "usage": r.get("usage", {}), "elapsed": round(r.get("elapsed", 0), 2),
                                           "content_head": (r.get("content") or "")[:200]}) + "\n")
                    rawf.flush()
                if (i + 1) % 25 == 0:
                    print("[%s] %d/%d accepted=%d rejected=%d elapsed=%.0fs" % (split, i + 1, len(todo), stats["accepted"], stats["rejected"], time.time() - t0), flush=True)
        fout.close()
        rawf.close()
        stats["elapsed_s"] = round(time.time() - t0, 1)
        with open(os.path.join(args.out_dir, "template_%s_stats.json" % split), "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
        print("DONE", split, json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
