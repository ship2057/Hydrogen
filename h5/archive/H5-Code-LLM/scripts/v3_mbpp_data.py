"""v3: teacher solves MBPP official train split (task_id 1-10, 511-974); validate with official tests."""
import argparse, ast, concurrent.futures as cf, json, os, re, sys, threading, time
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/ship-ai/Hydrogen/h5/code"
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "bench", "harness"))
import prompts as bench_prompts
import execution as bench_exec
from teacher_client import chat

RAW = os.path.join(ROOT, "bench", "data", "raw", "mbpp.jsonl")
TRAIN_IDS = set(range(1, 11)) | set(range(511, 975))
TEST_IDS = set(range(11, 511))


def load_train():
    rows = [json.loads(l) for l in open(RAW, encoding="utf-8") if l.strip()]
    train = [r for r in rows if int(r["task_id"]) in TRAIN_IDS]
    train.sort(key=lambda r: int(r["task_id"]))
    assert len(train) == 474, len(train)
    assert not (set(int(r["task_id"]) for r in train) & TEST_IDS)
    return train


def find_entry(code, tests):
    try:
        tree = ast.parse(code)
    except Exception:
        return None, None
    defs = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    calls = Counter()
    for t in tests:
        for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", t):
            calls[m.group(1)] += 1
    best = None
    for name in defs:
        if calls.get(name, 0) > 0 and (best is None or calls[name] > calls[best]):
            best = name
    if best is None and defs:
        best = next(iter(defs))
    return best, (defs.get(best) if best else None)


def build_humaneval_prompt(problem, code):
    """Build a HumanEval-style signature+docstring prompt derived from the task and teacher code."""
    tests = problem.get("test_list") or []
    entry, node = find_entry(code, tests)
    if entry is None or node is None:
        return None, None
    try:
        args_src = ast.unparse(node.args)
    except Exception:
        return None, None
    sig = "def %s(%s):" % (entry, args_src)
    q3 = chr(34) * 3
    text = (problem.get("text") or "").strip().replace(q3, chr(92) + chr(34) + chr(92) + chr(34) + chr(92) + chr(34))
    ex = []
    for t in tests:
        t = (t or "").strip()
        m = re.match(r"^assert\s+(.+?)\s*==\s*(.+)$", t)
        if not m:
            continue
        call, expected = m.group(1).strip(), m.group(2).strip()
        if not re.match(r"^" + re.escape(entry) + r"\s*\(", call):
            continue
        if "\n" in call or "\n" in expected:
            continue
        ex.append(">>> " + call)
        ex.append(expected)
        if len(ex) >= 4:
            break
    lines = text.splitlines() or [text]
    doc = ["    \"\"\"" + lines[0]]
    for l in lines[1:]:
        doc.append("    " + l)
    if ex:
        doc.append("")
        for l in ex:
            doc.append("    " + l)
    doc.append("    \"\"\"")
    src = sig + "\n" + "\n".join(doc) + "\n"
    try:
        ast.parse(src)
    except Exception:
        return None, None
    return src, entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", default=os.path.join(ROOT, "data", "v3", "mbpp_train_474.jsonl"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "v3", "teacher_mbpp_train.jsonl"))
    ap.add_argument("--rejects", default=os.path.join(ROOT, "data", "v3", "teacher_mbpp_train_rejects.jsonl"))
    ap.add_argument("--limit", type=int, default=0, help="only first N train tasks (pilot)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--retry-rejects", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if not os.path.exists(args.train_jsonl):
        os.makedirs(os.path.dirname(args.train_jsonl), exist_ok=True)
        with open(args.train_jsonl, "w", encoding="utf-8") as f:
            for r in load_train():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    problems = [json.loads(l) for l in open(args.train_jsonl, encoding="utf-8") if l.strip()]
    assert len(problems) == 474
    assert not (set(int(r["task_id"]) for r in problems) & TEST_IDS)
    if args.limit:
        problems = problems[:args.limit]
    done = set()
    for p in (args.out, args.rejects):
        if os.path.exists(p):
            for l in open(p, encoding="utf-8"):
                l = l.strip()
                if l:
                    try:
                        done.add(int(json.loads(l)["task_id"]))
                    except Exception:
                        pass
    if args.retry_rejects and os.path.exists(args.rejects):
        # drop rejects from done so they are retried; rewrite rejects file afterwards
        for l in open(args.rejects, encoding="utf-8"):
            l = l.strip()
            if l:
                done.discard(int(json.loads(l)["task_id"]))
        open(args.rejects, "w").close()
    todo = [p for p in problems if int(p["task_id"]) not in done]
    print("problems", len(problems), "already", len(problems) - len(todo), "todo", len(todo), flush=True)
    lock = threading.Lock()
    stats = {"total": len(problems), "todo": len(todo), "accepted": 0, "rejected": 0, "reasons": {}}
    t0 = time.time()
    fout = open(args.out, "a", encoding="utf-8")
    frej = open(args.rejects, "a", encoding="utf-8")

    def work(p):
        msgs = bench_prompts.build_mbpp_messages(p)
        r = chat(msgs, max_tokens=args.max_tokens, temperature=args.temperature, timeout=300)
        if not r["ok"]:
            return p, r, None, None, "call_failed"
        content = r["content"]
        code, method = bench_prompts.extract_code(content, "mbpp")
        if not code or not code.strip():
            return p, r, None, method, "no_code"
        res = bench_exec.check_mbpp(p, code, timeout=args.timeout)
        return p, r, code, method, res

    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, fut in enumerate(cf.as_completed([ex.submit(work, p) for p in todo])):
            try:
                p, r, code, method, res = fut.result()
            except Exception as e:
                print("worker err", repr(e)[:160], flush=True)
                continue
            tid = int(p["task_id"])
            ok = isinstance(res, dict) and res.get("passed")
            with lock:
                if ok:
                    stats["accepted"] += 1
                    ha_prompt, entry = build_humaneval_prompt(p, code)
                    rec = {"task_id": tid, "split": "mbpp_train", "text": p["text"],
                           "test_setup_code": p.get("test_setup_code", ""), "test_list": p["test_list"],
                           "teacher_code": code, "extraction_method": method, "entry_point": entry,
                           "humaneval_prompt": ha_prompt,
                           "tests_passed": res.get("tests_passed"), "tests_total": res.get("tests_total"),
                           "teacher_completion_tokens": r["usage"].get("completion_tokens"),
                           "teacher_prompt_tokens": r["usage"].get("prompt_tokens"),
                           "elapsed": round(r["elapsed"], 2), "failure_type": "passed"}
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                else:
                    stats["rejected"] += 1
                    ft = res.get("failure_type", res) if isinstance(res, dict) else str(res)
                    stats["reasons"][str(ft)] = stats["reasons"].get(str(ft), 0) + 1
                    frej.write(json.dumps({"task_id": tid, "text": p["text"], "failure_type": ft,
                                           "teacher_raw": (r.get("content") or "")[:2000],
                                           "extraction_method": method,
                                           "tests_passed": res.get("tests_passed") if isinstance(res, dict) else None,
                                           "tests_total": res.get("tests_total") if isinstance(res, dict) else None,
                                           "teacher_completion_tokens": r["usage"].get("completion_tokens")}, ensure_ascii=False) + "\n")
                    frej.flush()
                if (i + 1) % 20 == 0:
                    print("[v3] %d/%d accepted=%d rejected=%d elapsed=%.0fs" % (i + 1, len(todo), stats["accepted"], stats["rejected"], time.time() - t0), flush=True)
    fout.close()
    frej.close()
    stats["elapsed_s"] = round(time.time() - t0, 1)
    print("DONE", json.dumps(stats, ensure_ascii=False), flush=True)
    with open(os.path.dirname(args.out) + "/teacher_mbpp_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
