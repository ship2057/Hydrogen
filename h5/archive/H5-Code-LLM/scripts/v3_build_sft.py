"""v3: build code-only SFT (HumanEval-style + MBPP-style prompts) from accepted MBPP-train teacher solutions; audit."""
import argparse, glob, hashlib, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = "/ship-ai/Hydrogen/h5/code"
from common import jaccard, ngrams, tokenize
import importlib.util
_spec = importlib.util.spec_from_file_location("v3_bench_prompts", os.path.join(ROOT, "bench", "harness", "prompts.py"))
bench_prompts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench_prompts)

TRAIN_IDS = set(range(1, 11)) | set(range(511, 975))
TEST_IDS = set(range(11, 511))
FENCE = chr(96) * 3


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def assistant_text(code):
    return FENCE + "python\n" + code.strip() + "\n" + FENCE


def make_samples(rec):
    tid = int(rec["task_id"])
    code = rec["teacher_code"].strip()
    asst = assistant_text(code)
    out = []
    ha = rec.get("humaneval_prompt")
    if ha:
        msgs = bench_prompts.build_humaneval_messages({"prompt": ha.rstrip("\n")})
        out.append({"sample_id": "v3_%d_humaneval" % tid, "task_id": tid, "style": "humaneval",
                    "prompt": msgs[1]["content"], "messages": msgs + [{"role": "assistant", "content": asst}],
                    "assistant": asst, "code": code, "entry_point": rec.get("entry_point"),
                    "text": rec["text"], "tests": rec.get("test_list", []), "label": "CODE", "source": "mbpp_train"})
    problem = {"text": rec["text"], "test_setup_code": rec.get("test_setup_code", ""), "test_list": rec.get("test_list", [])}
    msgs = bench_prompts.build_mbpp_messages(problem)
    out.append({"sample_id": "v3_%d_mbpp" % tid, "task_id": tid, "style": "mbpp",
                "prompt": msgs[1]["content"], "messages": msgs + [{"role": "assistant", "content": asst}],
                "assistant": asst, "code": code, "entry_point": rec.get("entry_point"),
                "text": rec["text"], "tests": rec.get("test_list", []), "label": "CODE", "source": "mbpp_train"})
    return out


def bench_blobs():
    he = load_jsonl(os.path.join(ROOT, "bench", "data", "humaneval_164.jsonl"))
    mb = load_jsonl(os.path.join(ROOT, "bench", "data", "mbpp_500.jsonl"))
    he_items = [(r.get("task_id"), "humanEval", " ".join(str(r.get(k, "")) for k in ("prompt", "canonical_solution", "entry_point"))) for r in he]
    mb_test_items = [(r.get("task_id") or ("MBPP/%s" % r.get("orig_task_id")), "mbpp_test",
                      " ".join([str(r.get("text", "")), str(r.get("code", "")), " ".join(r.get("test_list", []))])) for r in mb]
    return he_items, mb_test_items


def contamination(samples, he_items, mb_test_items):
    ref = [("HE", bid, ngrams(tokenize(b), 8)) for bid, _, b in he_items] + [("MBPP_TEST", bid, ngrams(tokenize(b), 8)) for bid, _, b in mb_test_items]
    # also prompt-only (text) shingles for MBPP test split to detect prompt-level near-duplicates
    mb_text = [("MBPP_TEST_TEXT", r.get("task_id") or ("MBPP/%s" % r.get("orig_task_id")), ngrams(tokenize(str(r.get("text", ""))), 8)) for r in load_jsonl(os.path.join(ROOT, "bench", "data", "mbpp_500.jsonl"))]
    he_text = [("HE_TEXT", r.get("task_id"), ngrams(tokenize(str(r.get("prompt", ""))), 8)) for r in load_jsonl(os.path.join(ROOT, "bench", "data", "humaneval_164.jsonl"))]
    rep = {"n_he": len(he_items), "n_mbpp_test": len(mb_test_items), "train_ids_in_test_split": 0,
           "max_jaccard": {"HE": 0.0, "MBPP_TEST": 0.0, "MBPP_TEST_TEXT": 0.0, "HE_TEXT": 0.0},
           "count_gt_0.5": {"HE": 0, "MBPP_TEST": 0, "MBPP_TEST_TEXT": 0, "HE_TEXT": 0},
           "count_gt_0.3": {"HE": 0, "MBPP_TEST": 0, "MBPP_TEST_TEXT": 0, "HE_TEXT": 0}, "top_matches": []}
    top = []
    for s in samples:
        blob = s["prompt"] + "\n" + s["assistant"]
        sh = ngrams(tokenize(blob), 8)
        text_sh = ngrams(tokenize(s["text"]), 8)
        best = {}
        for ds, bid, rsh in ref:
            j = jaccard(sh, rsh)
            if j > rep["max_jaccard"].get(ds, 0.0):
                rep["max_jaccard"][ds] = round(j, 4)
            if j > 0.5:
                rep["count_gt_0.5"][ds] += 1
            if j > 0.3:
                rep["count_gt_0.3"][ds] += 1
            if j > best.get(ds, (0, None))[0]:
                best[ds] = (j, bid)
        for ds, bid, rsh in mb_text:
            j = jaccard(text_sh, rsh)
            if j > rep["max_jaccard"]["MBPP_TEST_TEXT"]:
                rep["max_jaccard"]["MBPP_TEST_TEXT"] = round(j, 4)
            if j > 0.5:
                rep["count_gt_0.5"]["MBPP_TEST_TEXT"] += 1
            if j > 0.3:
                rep["count_gt_0.3"]["MBPP_TEST_TEXT"] += 1
        for ds, bid, rsh in he_text:
            j = jaccard(text_sh, rsh)
            if j > rep["max_jaccard"]["HE_TEXT"]:
                rep["max_jaccard"]["HE_TEXT"] = round(j, 4)
            if j > 0.5:
                rep["count_gt_0.5"]["HE_TEXT"] += 1
            if j > 0.3:
                rep["count_gt_0.3"]["HE_TEXT"] += 1
        top.append({"sample_id": s["sample_id"], "task_id": s["task_id"], "style": s["style"],
                    "best": {k: {"jaccard": round(v[0], 4), "bench_id": str(v[1])} for k, v in best.items()}})
    top.sort(key=lambda x: -max([v["jaccard"] for v in x["best"].values()] or [0.0]))
    rep["top_matches"] = top[:10]
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accepted", default=os.path.join(ROOT, "data", "v3", "teacher_mbpp_train.jsonl"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "data", "v3"))
    ap.add_argument("--dev-every", type=int, default=24)
    args = ap.parse_args()
    recs = load_jsonl(args.accepted)
    recs = [r for r in recs if int(r["task_id"]) in TRAIN_IDS]
    recs.sort(key=lambda r: int(r["task_id"]))
    bad = [r["task_id"] for r in recs if int(r["task_id"]) in TEST_IDS]
    assert not bad, bad
    samples = []
    no_ha = []
    for r in recs:
        ss = make_samples(r)
        if not any(s["style"] == "humaneval" for s in ss):
            no_ha.append(int(r["task_id"]))
        samples.extend(ss)
    # deterministic task-level dev split
    dev_ids = set(int(r["task_id"]) for i, r in enumerate(recs) if i % args.dev_every == args.dev_every - 1)
    train = [s for s in samples if s["task_id"] not in dev_ids]
    dev = [s for s in samples if s["task_id"] in dev_ids]
    for s in train:
        s["split"] = "train"
    for s in dev:
        s["split"] = "dev"
    write_jsonl(os.path.join(args.out_dir, "sft_v3_train.jsonl"), train)
    write_jsonl(os.path.join(args.out_dir, "sft_v3_dev.jsonl"), dev)
    write_jsonl(os.path.join(args.out_dir, "sft_v3_all.jsonl"), samples)
    # audit
    he_items, mb_test_items = bench_blobs()
    contam = contamination(samples, he_items, mb_test_items)
    all_ids = set(int(r["task_id"]) for r in recs)
    # basic assistant/content checks
    bad_assistant = 0
    unknown_leak = 0
    for s in samples:
        a = s["assistant"].strip()
        if not (a.startswith(FENCE + "python") and a.endswith(FENCE) and a.count(FENCE) == 2):
            bad_assistant += 1
        if "UNKNOWN" in a or "不知道" in a:
            unknown_leak += 1
    # canonical-code similarity (same MBPP train task; informational, not contamination)
    raw = {int(r["task_id"]): r for r in load_jsonl(os.path.join(ROOT, "bench", "data", "raw", "mbpp.jsonl"))}
    canon_sim = {"exact_code_matches": 0, "max_jaccard": 0.0, "mean_jaccard": 0.0}
    sims = []
    for r in recs:
        c = raw.get(int(r["task_id"]), {}).get("code", "")
        j = jaccard(ngrams(tokenize(r["teacher_code"]), 8), ngrams(tokenize(c), 8))
        sims.append(j)
        if r["teacher_code"].strip() == str(c).strip():
            canon_sim["exact_code_matches"] += 1
    if sims:
        canon_sim["max_jaccard"] = round(max(sims), 4)
        canon_sim["mean_jaccard"] = round(sum(sims) / len(sims), 4)
    audit = {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": "MBPP official raw mbpp.jsonl, train split only",
        "allowed_train_ids": "1-10, 511-974 (474 tasks)",
        "forbidden_test_ids": "11-510 (500 tasks)",
        "accepted_tasks": len(recs), "accepted_task_ids_min": min(all_ids), "accepted_task_ids_max": max(all_ids),
        "accepted_ids_subset_of_train": all_ids.issubset(TRAIN_IDS),
        "accepted_ids_intersect_test": sorted(all_ids & TEST_IDS),
        "samples_total": len(samples), "samples_train": len(train), "samples_dev": len(dev),
        "samples_by_style": {"humaneval": sum(1 for s in samples if s["style"] == "humaneval"),
                              "mbpp": sum(1 for s in samples if s["style"] == "mbpp")},
        "tasks_without_humaneval_prompt": no_ha, "dev_task_ids": sorted(dev_ids),
        "assistant_contains_only_code_block": bad_assistant == 0, "bad_assistant": bad_assistant,
        "assistant_unknown_leak": unknown_leak,
        "contamination": contam, "canonical_code_similarity": canon_sim,
        "contamination_note": "8-gram Jaccard over prompt+assistant vs HumanEval-164 and MBPP test split (11-510). MBPP train/test are official disjoint splits; any lexical near-overlap is inherent to MBPP and reported above. HumanEval is never read for training; only used here for audit.",
        "files_sha256": {os.path.basename(p): sha256_file(os.path.join(args.out_dir, p)) for p in ("sft_v3_train.jsonl", "sft_v3_dev.jsonl", "sft_v3_all.jsonl")},
    }
    with open(os.path.join(args.out_dir, "audit_v3.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in audit.items() if k not in ("dev_task_ids", "contamination_note")}, ensure_ascii=False, indent=2)[:2600])


if __name__ == "__main__":
    main()
