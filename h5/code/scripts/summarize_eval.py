"""Aggregate eval JSONL from infer.py into pass rates / UNKNOWN metrics."""
import argparse, json, os, sys


def summarize(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    code = [r for r in rows if r["label"] == "CODE"]
    unk = [r for r in rows if r["label"] == "UNKNOWN"]
    def rate(xs):
        return round(sum(1 for r in xs if r["eval"].get("correct")) / len(xs), 4) if xs else None
    out = {"n": len(rows), "n_code": len(code), "n_unknown": len(unk),
           "code_pass_rate": rate(code),
           "code_all_passed": sum(1 for r in code if r["eval"].get("all_passed")),
           "code_abstained": sum(1 for r in code if r["eval"].get("is_unknown")),
           "code_no_code": sum(1 for r in code if r["eval"].get("error") == "no_code"),
           "code_compiled": sum(1 for r in code if r["eval"].get("compiled")),
           "micro_test_pass_rate": round(sum(r["eval"].get("passed", 0) for r in code) / max(1, sum(r["eval"].get("total", 0) for r in code)), 4),
           "unknown_accuracy": rate(unk),
           "unknown_n_correct": sum(1 for r in unk if r["eval"].get("correct")),
           "n_new_tokens_mean": round(sum(r.get("n_new_tokens", 0) for r in rows) / max(1, len(rows)), 1),
           "by_source": {}, "by_category_code": {}, "by_category_unknown": {}}
    for key in ("code", "unknown"):
        group = code if key == "code" else unk
        by_src = {}
        for r in group:
            s = r.get("source", "?")
            v = by_src.setdefault(s, [0, 0])
            v[0] += 1
            v[1] += 1 if r["eval"].get("correct") else 0
        out["by_source"][key] = {s: {"n": v[0], "correct": v[1], "rate": round(v[1] / v[0], 4)} for s, v in sorted(by_src.items())}
        by_cat = {}
        for r in group:
            c = str(r.get("category", "?"))
            v = by_cat.setdefault(c, [0, 0])
            v[0] += 1
            v[1] += 1 if r["eval"].get("correct") else 0
        out["by_category_" + key] = {c: {"n": v[0], "correct": v[1], "rate": round(v[1] / v[0], 4)} for c, v in sorted(by_cat.items())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    s = summarize(args.input)
    txt = json.dumps(s, ensure_ascii=False, indent=2)
    print(txt)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(txt + "\n")


if __name__ == "__main__":
    main()
