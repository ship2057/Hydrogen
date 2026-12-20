"""Build SFT train/dev and eval pool from generated records; run dedup and contamination audit."""
import argparse, glob, gzip, hashlib, json, os, random, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import jaccard, ngrams, norm_prompt, sha1, tokenize
from prompts import build_sft_messages, code_assistant_text


def load_jsonl(path):
    rows = []
    if not path or not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canon_code(rec):
    return {"task_id": rec["task_id"], "source": rec.get("source", "template"), "label": "CODE",
            "category": rec.get("family") or rec.get("topic") or "code", "title": rec.get("title", ""),
            "prompt": rec["prompt"], "response": code_assistant_text(rec["reasoning"], rec["solution"]),
            "tests": rec["tests"], "public_tests": rec.get("public_tests", []),
            "private_tests": rec.get("private_tests", []), "n_tests": len(rec["tests"]),
            "test_source": rec.get("test_source", ""), "reasoning": rec["reasoning"], "code": rec["solution"]}


def canon_unknown(rec):
    return {"task_id": rec["task_id"], "source": rec.get("source", "unknown_template"), "label": "UNKNOWN",
            "category": rec.get("category", "unknown"), "title": rec.get("category", "unknown"),
            "prompt": rec["request"], "response": rec["response"], "tests": [], "public_tests": [],
            "private_tests": [], "n_tests": 0, "test_source": "none"}


def load_bench_texts(bench_dir):
    """Return list of (id, text_blob) for HumanEval and MBPP for contamination audit only."""
    out = []
    he = os.path.join(bench_dir, "data", "humaneval_164.jsonl")
    mb = os.path.join(bench_dir, "data", "mbpp_500.jsonl")
    for r in load_jsonl(he):
        blob = " ".join(str(r.get(k, "")) for k in ("prompt", "canonical_solution", "entry_point"))
        out.append((r.get("task_id", "HE"), "humaneval", blob))
    for r in load_jsonl(mb):
        blob = " ".join([str(r.get("text", "")), str(r.get("code", "")), " ".join(r.get("test_list", []))])
        out.append((r.get("task_id", "MBPP"), "mbpp", blob))
    return out


def contamination_audit(train_rows, eval_rows, bench_dir):
    bench = load_bench_texts(bench_dir)
    bench_sh = []
    for bid, ds, blob in bench:
        toks = tokenize(blob)
        bench_sh.append((bid, ds, ngrams(toks, 8), ngrams(toks, 5)))
    report = {"n_bench": len(bench), "he_max_jaccard": 0.0, "he_max_item": None, "mbpp_max_jaccard": 0.0,
              "mbpp_max_item": None, "train_flag_gt_0.5": 0, "train_flag_gt_0.3": 0, "eval_flag_gt_0.5": 0,
              "top_matches": [], "threshold": 0.5}
    all_items = [("train", r) for r in train_rows] + [("eval", r) for r in eval_rows]
    top = []
    for split, r in all_items:
        blob = " ".join([str(r.get("prompt", "")), str(r.get("code", "")), str(r.get("response", ""))])
        sh = ngrams(tokenize(blob), 8)
        best_j = 0.0
        best_id = None
        best_ds = None
        for bid, ds, bsh, b5 in bench_sh:
            j = jaccard(sh, bsh)
            if j > best_j:
                best_j = j
                best_id = bid
                best_ds = ds
        if best_ds == "humaneval" and best_j > report["he_max_jaccard"]:
            report["he_max_jaccard"] = round(best_j, 4)
            report["he_max_item"] = {"task_id": r["task_id"], "split": split, "he_id": best_id}
        if best_ds == "mbpp" and best_j > report["mbpp_max_jaccard"]:
            report["mbpp_max_jaccard"] = round(best_j, 4)
            report["mbpp_max_item"] = {"task_id": r["task_id"], "split": split, "mbpp_id": best_id}
        if split == "train" and best_j > 0.5:
            report["train_flag_gt_0.5"] += 1
        if split == "train" and best_j > 0.3:
            report["train_flag_gt_0.3"] += 1
        if split == "eval" and best_j > 0.5:
            report["eval_flag_gt_0.5"] += 1
        top.append((round(best_j, 4), split, r["task_id"], r.get("title", ""), best_id, best_ds))
    top.sort(reverse=True)
    report["top_matches"] = [{"jaccard": t[0], "split": t[1], "task_id": t[2], "title": t[3], "bench_id": t[4], "dataset": t[5]} for t in top[:12]]
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/ship-ai/Hydrogen/h5/code/data")
    ap.add_argument("--bench-dir", default="/ship-ai/Hydrogen/h5/code/bench")
    ap.add_argument("--near-dup-threshold", type=float, default=0.80)
    ap.add_argument("--dev-every", type=int, default=22)
    args = ap.parse_args()
    d = args.data_dir
    # ---- training sources
    train = []
    counts = {}
    for r in load_jsonl(os.path.join(d, "template_train.jsonl")):
        train.append(canon_code(r))
    for r in load_jsonl(os.path.join(d, "train_teacher.jsonl")):
        train.append(canon_code(r))
    for r in load_jsonl(os.path.join(d, "unknown_train.jsonl")):
        train.append(canon_unknown(r))
    # ---- eval sources
    eval_pool = []
    for r in load_jsonl(os.path.join(d, "template_eval.jsonl")):
        eval_pool.append(canon_code(r))
    for r in load_jsonl(os.path.join(d, "eval_teacher.jsonl")):
        eval_pool.append(canon_code(r))
    for r in load_jsonl(os.path.join(d, "unknown_eval.jsonl")):
        eval_pool.append(canon_unknown(r))
    raw_counts = {"train_raw": len(train), "eval_raw": len(eval_pool)}
    # ---- dedup within train (exact prompt + near-dup)
    seen_ids = set()
    seen_prompts = {}
    kept = []
    dedup = {"exact_id": 0, "exact_prompt": 0, "near_dup": 0}
    shingles = []
    for r in train:
        if r["task_id"] in seen_ids:
            dedup["exact_id"] += 1
            continue
        np_ = norm_prompt(r["prompt"])
        if np_ in seen_prompts:
            dedup["exact_prompt"] += 1
            continue
        sh = ngrams(tokenize(np_), 8)
        is_near = False
        for old in shingles:
            if jaccard(sh, old) >= args.near_dup_threshold:
                is_near = True
                break
        if is_near:
            dedup["near_dup"] += 1
            continue
        seen_ids.add(r["task_id"])
        seen_prompts[np_] = r["task_id"]
        shingles.append(sh)
        kept.append(r)
    # ---- remove eval items that duplicate / near-duplicate train or each other
    train_sh = shingles
    eval_kept = []
    eval_drop = {"exact_id": 0, "exact_prompt": 0, "near_dup_train": 0, "near_dup_eval": 0}
    eval_prompts = set()
    eval_sh = []
    for r in eval_pool:
        if r["task_id"] in seen_ids:
            eval_drop["exact_id"] += 1
            continue
        np_ = norm_prompt(r["prompt"])
        if np_ in seen_prompts:
            eval_drop["exact_prompt"] += 1
            continue
        if np_ in eval_prompts:
            eval_drop["exact_prompt"] += 1
            continue
        sh = ngrams(tokenize(np_), 8)
        if any(jaccard(sh, old) >= 0.9 for old in train_sh):
            eval_drop["near_dup_train"] += 1
            continue
        if any(jaccard(sh, old) >= 0.9 for old in eval_sh):
            eval_drop["near_dup_eval"] += 1
            continue
        eval_prompts.add(np_)
        eval_sh.append(sh)
        eval_kept.append(r)
    # ---- deterministic dev split
    rng = random.Random(12345)
    by_label = {}
    for r in kept:
        by_label.setdefault(r["label"], []).append(r)
    dev, tr = [], []
    for label, rows in by_label.items():
        rows = sorted(rows, key=lambda x: x["task_id"])
        for i, r in enumerate(rows):
            (dev if i % args.dev_every == args.dev_every - 1 else tr).append(r)
    rng.shuffle(tr)
    rng.shuffle(dev)
    for r in tr:
        r["messages"] = build_sft_messages(r["prompt"], r["response"])
        r["split"] = "train"
    for r in dev:
        r["messages"] = build_sft_messages(r["prompt"], r["response"])
        r["split"] = "dev"
    for r in eval_kept:
        r["messages"] = build_sft_messages(r["prompt"], r["response"]) if r["label"] == "CODE" else None
        r["split"] = "eval"
    write_jsonl(os.path.join(d, "sft_train.jsonl"), tr)
    write_jsonl(os.path.join(d, "sft_dev.jsonl"), dev)
    write_jsonl(os.path.join(d, "eval_pool.jsonl"), eval_kept)
    # ---- audit
    bench_dir = args.bench_dir
    contam = contamination_audit(tr + dev, eval_kept, bench_dir) if os.path.exists(os.path.join(bench_dir, "data", "humaneval_164.jsonl")) else {"error": "bench data not found"}
    def dist(rows, key):
        out = {}
        for r in rows:
            k = str(r.get(key, ""))
            out[k] = out.get(k, 0) + 1
        return dict(sorted(out.items()))
    report = {"raw_counts": raw_counts, "dedup_train": dedup, "dedup_eval": eval_drop,
              "sft_train_n": len(tr), "sft_dev_n": len(dev), "eval_n": len(eval_kept),
              "train_by_label": dist(tr, "label"), "train_by_source": dist(tr, "source"),
              "train_by_category": dist(tr, "category"), "dev_by_label": dist(dev, "label"),
              "eval_by_label": dist(eval_kept, "label"), "eval_by_source": dist(eval_kept, "source"),
              "eval_by_category": dist(eval_kept, "category"),
              "train_prompt_unique": len(set(norm_prompt(r["prompt"]) for r in tr)),
              "eval_prompt_unique": len(set(norm_prompt(r["prompt"]) for r in eval_kept)),
              "contamination": contam,
              "files_sha256": {os.path.basename(p): sha256_file(p) for p in [
                  os.path.join(d, "sft_train.jsonl"), os.path.join(d, "sft_dev.jsonl"), os.path.join(d, "eval_pool.jsonl")]}}
    with open(os.path.join(d, "audit_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k not in ("files_sha256", "contamination")}, ensure_ascii=False, indent=2))
    print("contamination:", json.dumps(contam, ensure_ascii=False)[:800])


if __name__ == "__main__":
    main()
