"""Generate original Python coding tasks with the local teacher and validate them by execution."""
import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (check_code_syntax, clean_text, extract_json, jaccard, ngrams, norm_prompt,
                    run_tests, sha1, tokenize)
from teacher_client import chat

SYSTEM = ("You are a senior Python engineer who writes original coding exercises for a small code model. "
          "Invent NEW tasks. Never copy or paraphrase HumanEval, MBPP, LeetCode, Codeforces or any known benchmark problem. "
          "Every task must be self-contained, deterministic, and solvable with the Python standard library in at most 35 lines. "
          "Output ONLY a JSON array, no prose, no markdown fences.")

TOPICS_TRAIN = [
    "string cleaning and validation", "run-length encoding and decoding", "interval merging and coverage",
    "date arithmetic on ISO dates", "matrix and grid traversal", "simple inventory or ledger bookkeeping",
    "parsing key=value configuration text", "tokenizing and counting words", "number base conversion and digit operations",
    "sliding window statistics", "stack and queue simulations", "priority ordering and scheduling",
    "nested dictionary lookup and flattening", "CSV-like line parsing", "checksum and hash-like simple algorithms",
    "caesar and substitution ciphers", "range queries with prefix sums", "simple game-of-life or cellular automaton steps",
    "bank account transaction validation", "version string comparison", "bracket and delimiter balancing",
    "grouping records by a key", "deduplication with tie-breaking", "binary search variants",
    "greedy coin and change problems", "small dynamic programming on sequences", "graph reachability on small maps",
    "sentence case and identifier conversion", "masking and redaction utilities", "time window bucketing",
    "pagination and chunking", "roman numeral conversion", "password strength rules",
    "log line severity summaries", "queue ticket simulation", "shortest path on tiny weighted graphs",
    "top-k frequency ranking", "matrix rotation and reflection", "board game move validation", "event overlap detection",
    "IP-like dotted number validation", "simple template placeholder rendering", "student grade statistics",
    "polygon or rectangle geometry on integers", "card game scoring rules", "employee shift scheduling",
    "set operations on tag lists", "state machine for a traffic light or vending machine", "expense splitting and settlement",
]
TOPICS_EVAL = [
    "file path normalization on posix paths", "calendar business-day counting", "text wrapping and alignment",
    "graph cycle detection on small directed graphs", "bit manipulation on small integers", "monotonic stack problems",
    "sparse vector dot products", "matrix determinant for 2x2 and 3x3", "seat reservation state transitions",
    "token bucket rate limiting simulation", "weighted average and rounding rules", "tree traversal on nested dict nodes",
    "string interning and canonical forms", "run-length compression of sorted pairs", "URL query string parsing",
    "priority queue task draining", "interval scheduling with profits", "simple regex-free glob matching",
    "grid island counting", "inventory reorder point alerts", "booking conflict resolution",
    "temperature conversion tables", "invoice line-item aggregation", "parking lot occupancy simulation",
    "polynomial evaluation and addition", "simple matrix multiplication", "scoreboard ranking with ties",
    "word ladder reachability on small sets", "bracket expansion from shorthand", "word frequency deltas between drafts",
]

def build_prompt(topic, n, difficulty, avoid_titles):
    avoid = "; ".join(avoid_titles[-30:]) if avoid_titles else "none"
    return (f"Generate {n} ORIGINAL Python coding tasks about: {topic}. Difficulty: {difficulty}.\n"
            f"Avoid duplicating these previous titles: {avoid}.\n"
            "Return a JSON array where each element has exactly these keys:\n"
            "  title: short unique title\n"
            "  description: problem statement starting with 'Write a function <name>(<params>) that ...'; include constraints, edge cases and 2 short examples; 40-110 words\n"
            "  function_name: snake_case name of the single entry-point function\n"
            "  solution: complete Python source (def <function_name>(...): ...) with only stdlib imports\n"
            "  reasoning: 1-2 sentences explaining the approach and complexity (max 55 words)\n"
            "  tests: 8-10 standalone assert statements with literal arguments and expected literal results; cover typical cases and at least 3 edge cases; each assert must call <function_name>; deterministic; no floats"
            )

def validate_task(item, topic, split):
    """Return (record, reason). record is None when rejected."""
    if not isinstance(item, dict):
        return None, "not a dict"
    fn = str(item.get("function_name", "")).strip()
    desc = clean_text(str(item.get("description", "")))
    sol = item.get("solution", "")
    reasoning = clean_text(str(item.get("reasoning", "")))
    tests = item.get("tests", [])
    title = clean_text(str(item.get("title", "")))
    if not re.fullmatch(r"[a-z_][a-z0-9_]{2,40}", fn):
        return None, "bad function_name"
    if not (40 <= len(desc) <= 900):
        return None, "description length"
    if not (10 <= len(reasoning) <= 500):
        return None, "reasoning length"
    if not isinstance(sol, str) or not sol.strip() or "```" in sol:
        return None, "bad solution"
    if len(sol.splitlines()) > 60 or len(sol) > 3500:
        return None, "solution too long"
    ok, msg = check_code_syntax(sol, fn)
    if not ok:
        return None, "solution: " + msg
    if not isinstance(tests, list):
        return None, "tests not list"
    tests = [clean_text(t) if isinstance(t, str) else "" for t in tests]
    tests = [t for t in tests if t]
    if len(tests) < 7:
        return None, "too few tests"
    if len(tests) > 14:
        tests = tests[:14]
    for t in tests:
        if fn not in t or not re.search(r"==|!=|<=|>=| in | is ", t):
            return None, "weak test: " + t[:80]
        if re.search(r"\b(print|input|open|random|time|datetime\.now|os\.)\b", t):
            return None, "nondeterministic/unsafe test: " + t[:80]
    # Ensure each test is a single assert statement that compiles
    for t in tests:
        try:
            compile(t, "<test>", "exec")
        except SyntaxError:
            return None, "bad test syntax: " + t[:80]
    # all tests must pass against the reference solution
    res = run_tests(sol, tests, timeout=8.0)
    if not res.get("compiled") or res.get("passed") != res.get("total"):
        return None, "ref solution failed tests: %s" % str(res.get("failed", res.get("error")))[:160]
    # at least 5 distinct asserts
    if len(set(tests)) < 5:
        return None, "duplicate tests"
    # public examples: first 2 tests; hidden: remaining (ensure >= 4 hidden)
    public = tests[:2]
    private = tests[2:]
    if len(private) < 5:
        return None, "too few hidden tests"
    prompt = desc
    if not prompt.rstrip().endswith("."):
        prompt += "."
    prompt += "\n\nExamples:\n" + "\n".join(public)
    rec = {
        "task_id": "t_" + sha1(split + "|" + title + "|" + norm_prompt(desc))[:12],
        "source": "teacher", "split": split, "topic": topic, "title": title,
        "function_name": fn, "prompt": prompt, "description": desc,
        "solution": sol.strip() + "\n", "reasoning": reasoning,
        "tests": tests, "public_tests": public, "private_tests": private,
        "n_tests": len(tests), "test_source": "teacher",
    }
    return rec, "ok"


class Deduper:
    def __init__(self, existing_records):
        self.prompt_shingles = []
        self.norm_prompts = set()
        self.titles = set()
        for r in existing_records:
            self.add(r)

    def add(self, r):
        np = norm_prompt(r.get("description", r.get("prompt", "")))
        toks = tokenize(np)
        self.prompt_shingles.append(ngrams(toks, 8))
        self.norm_prompts.add(np)
        self.titles.add((r.get("title", "") or "").lower())

    def is_dup(self, rec, max_jac=0.55):
        np = norm_prompt(rec.get("description", rec.get("prompt", "")))
        if np in self.norm_prompts:
            return True, "exact prompt"
        if (rec.get("title", "") or "").lower() in self.titles:
            return True, "same title"
        sh = ngrams(tokenize(np), 8)
        for old in self.prompt_shingles:
            j = jaccard(sh, old)
            if j > max_jac:
                return True, "near-dup jaccard=%.2f" % j
        return False, ""

    def add_rec(self, rec):
        self.add(rec)


def selftest():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    r = validate_task({"title": "Add", "description": "Write a function add(a, b) that returns the sum of two integers a and b. Constraints: -1000 <= a, b <= 1000. Example: add(1, 2) == 3.",
                      "function_name": "add", "solution": "def add(a, b):\n    return a + b\n", "reasoning": "Return a+b.",
                      "tests": ["assert add(1, 2) == 3", "assert add(0, 0) == 0", "assert add(-1, 1) == 0", "assert add(100, 200) == 300", "assert add(-5, -7) == -12", "assert add(10, -3) == 7", "assert add(2, 2) == 4", "assert add(999, 1) == 1000"]}, "math", "train")
    print("selftest:", r[1], "prompt:", (r[0] or {}).get("prompt", "")[:120])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "eval"])
    ap.add_argument("--out", default="")
    ap.add_argument("--batches", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--difficulty", default="medium")
    ap.add_argument("--max-tokens", type=int, default=1700)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--templates-file", default="")
    ap.add_argument("--raw-log", default="")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.out:
        ap.error("--out is required")
    rng = random.Random(args.seed)
    topics = TOPICS_TRAIN if args.split == "train" else TOPICS_EVAL
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    existing = []
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        existing.append(json.loads(line))
                    except Exception:
                        pass
    # cross-split dedup against the other split file if present
    other = args.out.replace("train", "eval") if args.split == "train" else args.out.replace("eval", "train")
    if os.path.exists(other):
        with open(other, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        existing.append(json.loads(line))
                    except Exception:
                        pass
    dedup = Deduper(existing)
    titles = [r.get("title", "") for r in existing if r.get("title")]
    lock = threading.Lock()
    seen_batches = set()
    # batch seeds: deterministic unique per index
    todo = [i for i in range(args.batches) if i not in seen_batches]
    t0 = time.time()
    stats = {"batches": 0, "accepted": 0, "rejected": 0, "dup": 0, "reasons": {}}
    out_f = open(args.out, "a", encoding="utf-8")
    raw_f = open(args.raw_log, "a", encoding="utf-8") if args.raw_log else None

    def work(bi):
        local_rng = random.Random(args.seed * 100003 + bi)
        topic = topics[(bi + args.seed * 7) % len(topics)]
        with lock:
            avoid = titles[-20:]
        user = build_prompt(topic, args.batch_size, args.difficulty, avoid)
        resp = chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                    max_tokens=args.max_tokens, temperature=args.temperature)
        if not resp["ok"]:
            return bi, topic, [], {"error": resp.get("error", "call failed")}, 0
        arr = extract_json(resp["content"])
        if isinstance(arr, dict):
            arr = arr.get("tasks") or arr.get("items") or [arr]
        if not isinstance(arr, list):
            arr = []
        return bi, topic, arr, {"usage": resp.get("usage", {}), "elapsed": resp.get("elapsed", 0), "raw_len": len(resp["content"])}, len(resp["content"])

    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(work, bi): bi for bi in todo}
        for fut in cf.as_completed(futs):
            try:
                bi, topic, arr, info, raw_len = fut.result()
            except Exception as e:
                print("worker error", repr(e)[:200], flush=True)
                continue
            stats["batches"] += 1
            with lock:
                for item in arr:
                    rec, reason = validate_task(item, topic, args.split)
                    if rec is None:
                        stats["rejected"] += 1
                        stats["reasons"][reason.split(":")[0]] = stats["reasons"].get(reason.split(":")[0], 0) + 1
                        continue
                    dup, why = dedup.is_dup(rec)
                    if dup:
                        stats["dup"] += 1
                        stats["reasons"]["dup:" + why.split("=")[0]] = stats["reasons"].get("dup:" + why.split("=")[0], 0) + 1
                        continue
                    dedup.add_rec(rec)
                    if rec.get("title"):
                        titles.append(rec["title"])
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_f.flush()
                    stats["accepted"] += 1
                if raw_f is not None:
                    raw_f.write(json.dumps({"batch": bi, "topic": topic, "n_items": len(arr), **info}) + "\n")
                    raw_f.flush()
            if stats["batches"] % 5 == 0:
                el = time.time() - t0
                print(f"[{args.split}] batches={stats["batches"]}/{args.batches} accepted={stats["accepted"]} rejected={stats["rejected"]} dup={stats["dup"]} elapsed={el:.0f}s", flush=True)
    out_f.close()
    if raw_f is not None:
        raw_f.close()
    stats["elapsed_s"] = round(time.time() - t0, 1)
    print("DONE", json.dumps(stats, ensure_ascii=False), flush=True)
    stats_path = os.path.splitext(args.out)[0] + "_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()