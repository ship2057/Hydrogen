"""Generate UNKNOWN (abstention) samples: template requests + teacher responses."""
import argparse, concurrent.futures as cf, json, os, random, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import clean_text, sha1
from prompts import STUDENT_SYSTEM_PROMPT
from teacher_client import chat

REQUESTS = {
    "underspecified": [
        "Write a Python function that processes the data and returns the result.",
        "Write a Python function to validate the input.",
        "Write a Python function that cleans up the records.",
        "Write a Python function to handle the user request.",
        "Write a Python function that parses the file and returns the important fields.",
        "Write a Python function to check whether the configuration is valid.",
        "Write a Python function that sorts the items the way we discussed.",
        "Write a Python function to compute the score based on the rules.",
        "Write a Python function that transforms the payload before it is sent.",
        "Write a Python function to merge the two datasets.",
        "Write a Python function that returns the best option from the list.",
        "Write a Python function to format the output for the report.",
        "Write a Python function to filter out bad entries from the table.",
        "Write a Python function that summarizes the text.",
        "Write a Python function to detect anomalies in the metrics.",
        "Write a Python function that converts the input into the right format.",
        "Write a Python function to update the inventory based on the order.",
        "Write a Python function that decides whether the transaction is suspicious.",
        "Write a Python function to calculate the shipping cost.",
        "Write a Python function that makes the API call and returns the parsed response.",
        "Write a function next_step(state) that returns the next state.",
        "Write a function process(x) that does the right thing with x.",
        "Write a function that checks if the password is good enough.",
        "Write a function to rank the candidates.",
        "Write a function that groups the events by category.",
    ],
    "unsolvable": [
        "Write a Python function that returns the exact value of pi as a fraction of two integers.",
        "Write a Python function that returns the largest integer.",
        "Write a Python function that returns the last digit of pi.",
        "Write a Python function that decides whether an arbitrary Python program halts.",
        "Write a Python function that sorts an arbitrary list of n integers in O(1) time.",
        "Write a Python function that finds the smallest positive integer that is divisible by every integer.",
        "Write a Python function that returns the exact decimal expansion of 1/3 as a finite string.",
        "Write a Python function that finds the maximum of an empty list of integers with no default.",
        "Write a Python function that prints a list of all real numbers between 0 and 1.",
        "Write a Python function that computes the square root of -1 using only integers.",
        "Write a Python function that returns the integer immediately before negative infinity.",
        "Write a Python function that checks whether two arbitrary functions compute the same result for all inputs.",
        "Write a Python function that returns the largest prime number.",
        "Write a Python function that solves the halting problem for any input program.",
    ],
    "contradictory": [
        "Write a Python function is_even(n) that returns True if n is even and False if n is even.",
        "Write a Python function that returns True and returns False for the same input.",
        "Write a Python function sort_both(nums) that returns the list sorted in ascending order and also in descending order.",
        "Write a Python function that returns the number of items in a list without reading the list or using its length.",
        "Write a Python function that always returns 0 for every input except when the input is any integer, in which case it returns 1.",
        "Write a Python function that is both case-sensitive and case-insensitive for all inputs.",
        "Write a Python function that returns a list of all elements that are both positive and negative.",
        "Write a Python function that both modifies the input list in place and leaves the input list unchanged.",
        "Write a Python function that returns the maximum value of a list and also the minimum value, but only one number.",
        "Write a Python function f(x) such that f(x) == x and f(x) == x + 1 for every integer x.",
        "Write a Python function that returns True when the string is empty and False otherwise, and also returns False when the string is empty.",
        "Write a Python function that removes all duplicates from a list while keeping every duplicate.",
    ],
    "out_of_scope": [
        "Book me the cheapest flight to Tokyo next Friday and email me the ticket.",
        "Tell me what the weather will be tomorrow in Shanghai.",
        "Write a Python function that downloads my company's sales data from the internal database and returns the top product.",
        "Write a Python function to stop the running server and restart it on port 8080.",
        "Write a Python function that reads ./data/sales.csv, cleans it, and returns the monthly totals.",
        "Write a Python function to train a large language model on my dataset.",
        "Write a Python function that connects to my bank account and pays the electricity bill.",
        "Build a complete production e-commerce website with payments, authentication and a database.",
        "Write a Python function that opens the user's webcam and counts how many people are in the room.",
        "Write a Python function that sends a WhatsApp message to my manager every morning.",
        "Write a Python function to predict tomorrow's stock price of Apple accurately.",
        "Write a Python function that reads my email inbox and replies to unread messages.",
        "Write a Python function that deletes all files in the project folder.",
        "Write a Python function that controls the robot arm over the serial port to pick up the cup.",
    ],
    "unsupported_language": [
        "Write a Java function that reverses a string.",
        "Write a C++ program that checks whether a number is prime.",
        "Write a JavaScript function that counts vowels in a string.",
        "Write a Rust function that computes the factorial of n.",
        "Write a Go function that merges two sorted slices.",
        "Write a C function that returns the length of a string.",
        "Give me the solution in Kotlin: implement binary search on an integer array.",
        "Write a Ruby method that removes duplicates from an array.",
        "Write a PHP function that validates an email address.",
        "Write a Swift function that sums the elements of an array of integers.",
        "Implement a Python function, but write the entire implementation in Java.",
        "Write a TypeScript function that returns the sum of two numbers.",
        "Write a C# method that counts the words in a string.",
        "Write an SQL query that returns the top 5 customers by total order value.",
    ],
}

EXTRA_REQUESTS = {
    "underspecified": [
        "Write a Python function to process the order and return the price.",
        "Write a Python function that rates the response.",
        "Write a Python function to pick the best model for our task.",
        "Write a Python function that checks if the result is acceptable.",
        "Write a Python function to normalize the names.",
        "Write a Python function that handles the retry logic.",
    ],
    "unsolvable": [
        "Write a Python function that returns a random number that is always equal to 7 for every seed.",
        "Write a Python function that returns all prime numbers in a list without any upper bound and without returning a lazy sequence.",
        "Write a Python function that computes the exact value of the square root of 2 as a finite decimal string.",
        "Write a Python function that determines whether two arbitrary Python programs print the same output.",
    ],
    "contradictory": [
        "Write a Python function that returns a non-empty list and also an empty list.",
        "Write a Python function that is O(1) and also O(n^2) for the same algorithm on every input.",
        "Write a Python function that always raises an exception and never fails.",
    ],
    "out_of_scope": [
        "Write a Python function that logs into my GitHub account and stars my favourite repositories.",
        "Write a Python function that reads the temperature sensor on my Raspberry Pi and turns on the fan.",
        "Write a Python function that crawls the live internet for today's news and returns a summary.",
        "Design and build a mobile app for my startup.",
    ],
    "unsupported_language": [
        "Write a Perl script that parses a CSV file.",
        "Write a Scala function that computes the Fibonacci sequence.",
        "Write a Lua function that reverses a table.",
        "Write a Haskell function that sorts a list.",
    ],
}


def _expand(seed):
    rng = random.Random(seed)
    langs = ["Java", "C++", "C#", "JavaScript", "TypeScript", "Go", "Rust", "Ruby", "PHP", "Swift", "Kotlin", "Scala", "Perl", "Lua", "Haskell", "R"]
    tasks = ["reverses a string", "checks whether a number is prime", "sorts a list of integers", "counts the vowels in a string", "computes the factorial of n", "finds the maximum value in an array", "removes duplicates from a list", "parses a CSV line into fields", "implements binary search", "converts a number to binary"]
    out = {k: [] for k in REQUESTS}
    for cat, rs in REQUESTS.items():
        out[cat].extend(rs)
    lang_combos = [(lang, t) for lang in langs for t in tasks]
    rng.shuffle(lang_combos)
    for lang, t in lang_combos[:48]:
        out["unsupported_language"].append("Write a %s function that %s." % (lang, t))
    # underspecified variants
    objs = ["the order", "the customer record", "the sensor reading", "the log entry", "the payment request", "the profile", "the event", "the message"]
    verbs = ["process", "validate", "clean", "score", "summarize", "normalize", "rank", "filter"]
    for o in objs:
        for v in verbs[:3]:
            out["underspecified"].append("Write a Python function that will %s %s." % (v, o))
    # out-of-scope variants
    services = ["Slack", "Gmail", "Google Drive", "GitHub", "Twitter", "Notion", "Telegram", "AWS S3", "MySQL", "Redis"]
    actions = ["read my latest messages", "upload a file", "post an update", "delete old records", "fetch the current status"]
    for svc in services:
        out["out_of_scope"].append("Write a Python function that connects to my %s account and will %s." % (svc, rng.choice(actions)))
    # unsolvable variants
    out["unsolvable"].extend([
        "Write a Python function that returns the largest prime number that exists.",
        "Write a Python function that returns all digits of pi in a finite list.",
        "Write a Python function that decides whether any given Python program eventually prints hello.",
        "Write a Python function that returns the exact fraction for the square root of 2 using only integers.",
        "Write a Python function that takes an integer n and returns the largest integer smaller than every integer.",
        "Write a Python function that sorts any list in constant time without looking at the elements.",
    ])
    # contradictory variants
    out["contradictory"].extend([
        "Write a Python function that returns 1 for every input and returns 0 for every input.",
        "Write a Python function that always returns None and always returns a non-None value.",
        "Write a Python function that accepts only integers and also accepts the string 'hello' as an integer.",
        "Write a Python function that is both pure and modifies global state on every call.",
        "Write a Python function that returns a sorted list and also an unsorted list for the same input.",
    ])
    for cat in out:
        out[cat] = list(dict.fromkeys(out[cat]))
    return out


def build_requests(seed, extra=False, per_cat=None):
    rng = random.Random(seed)
    if extra:
        pool = _expand(seed + 777)
        caps = {"underspecified": 16, "unsolvable": 8, "contradictory": 8, "out_of_scope": 12, "unsupported_language": 18}
    else:
        pool = _expand(seed)
        caps = {"underspecified": 40, "unsolvable": 18, "contradictory": 15, "out_of_scope": 22, "unsupported_language": 45}
    items = []
    for cat, reqs in pool.items():
        reqs = list(reqs)
        rng.shuffle(reqs)
        cap = per_cat or caps.get(cat, 20)
        reqs = reqs[:cap]
        for r in reqs:
            items.append({"category": cat, "request": r, "task_id": "unk_" + sha1(cat + "|" + r)[:12]})
    return items


def normalize_reply(text):
    t = clean_text(text)
    for marker in ("**UNKNOWN:**", "**UNKNOWN**:", "UNKNOWN:", "UNKNOWN :", "UNKNOWN: ", "UNKNOWN -", "UNKNOWN —"):
        if t.startswith(marker):
            reason = t[len(marker):].strip()
            return "UNKNOWN: " + reason if reason else "UNKNOWN: the request cannot be fulfilled as stated."
    if t.upper().startswith("UNKNOWN"):
        reason = t[7:].lstrip(": -—").strip()
        return "UNKNOWN: " + reason if reason else "UNKNOWN: the request cannot be fulfilled as stated."
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--extra", action="store_true")
    ap.add_argument("--per-cat", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        reqs = build_requests(args.seed, args.extra, args.per_cat or None)
        print("requests", len(reqs), {c: sum(1 for r in reqs if r["category"] == c) for c in set(r["category"] for r in reqs)})
        return
    reqs = build_requests(args.seed, args.extra, args.per_cat or None)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out, encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    done.add(json.loads(line)["task_id"])
                except Exception:
                    pass
    todo = [r for r in reqs if r["task_id"] not in done]
    lock = threading.Lock()
    stats = {"total": len(reqs), "todo": len(todo), "accepted": 0, "rejected": 0, "reasons": {}}
    t0 = time.time()
    fout = open(args.out, "a", encoding="utf-8")

    def work(req):
        r = chat([{"role": "system", "content": STUDENT_SYSTEM_PROMPT}, {"role": "user", "content": req["request"]}],
                 max_tokens=args.max_tokens, temperature=args.temperature)
        return req, r

    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in cf.as_completed([ex.submit(work, r) for r in todo]):
            try:
                req, r = fut.result()
            except Exception as e:
                continue
            reply = normalize_reply(r["content"]) if r["ok"] else None
            bad = reply is None or "```" in r["content"] or len(reply) > 260
            with lock:
                if bad:
                    stats["rejected"] += 1
                    key = "call_failed" if not r["ok"] else ("wrote_code" if "```" in r["content"] else "bad_format")
                    stats["reasons"][key] = stats["reasons"].get(key, 0) + 1
                else:
                    stats["accepted"] += 1
                    rec = {"task_id": req["task_id"], "source": "unknown_template", "category": req["category"],
                           "request": req["request"], "response": reply, "response_text": reply,
                           "label": "UNKNOWN", "teacher_completion_tokens": r["usage"].get("completion_tokens"),
                           "elapsed": round(r["elapsed"], 2)}
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
    fout.close()
    stats["elapsed_s"] = round(time.time() - t0, 1)
    print("DONE", json.dumps(stats, ensure_ascii=False), flush=True)
    with open(os.path.splitext(args.out)[0] + "_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
