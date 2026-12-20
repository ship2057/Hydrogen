#!/usr/bin/env python3
"""Prepare LiveCodeBench release_v6 (code_generation_lite test6.jsonl, 175 problems).

Official sources:
- Dataset: livecodebench/code_generation_lite @ 0fe84c3912ea0c4d4a78037083943e8f0c4dd505,
  file test6.jsonl (release_v6, 175 problems, 2025 contests).
- Repo: LiveCodeBench/LiveCodeBench @ 28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24
  (official prompt template, official testing_util.py vendored).
Private test cases are decoded exactly as in lcb_runner/benchmarks/code_generation.py
(CodeGenerationProblem.__post_init__). Official scoring: a problem passes iff all
public+private tests pass (pass@1, greedy).
"""
import base64
import json
import os
import pickle
import sys
import zlib

BENCH_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)
from harness.common import sha256_file, write_json, now_iso

RAW = os.path.join(BENCH_DIR, "data", "raw", "lcb", "test6.jsonl")
OUT = os.path.join(BENCH_DIR, "data", "processed", "lcb_release_v6_175.jsonl")
LCB_COMMIT = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"
DATASET_SHA = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"


def decode_tests(raw_private, raw_public):
    try:
        private = json.loads(raw_private)
    except Exception:
        private = json.loads(
            pickle.loads(zlib.decompress(base64.b64decode(raw_private.encode("utf-8"))))
        )
    public = json.loads(raw_public)
    return public, private


def main():
    rows = []
    with open(RAW, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    out = []
    for r in rows:
        public, private = decode_tests(r["private_test_cases"], r["public_test_cases"])
        tests = public + private
        metadata = json.loads(r["metadata"]) if isinstance(r["metadata"], str) else (r["metadata"] or {})
        fn_name = metadata.get("func_name", None)
        sample = {
            "input_output": json.dumps({
                "inputs": [t["input"] for t in tests],
                "outputs": [t["output"] for t in tests],
                "fn_name": fn_name,
            })
        }
        out.append({
            "task_id": "LCB/" + r["question_id"],
            "question_id": r["question_id"],
            "question_title": r["question_title"],
            "question_content": r["question_content"],
            "platform": r["platform"],
            "difficulty": r["difficulty"],
            "contest_id": r["contest_id"],
            "contest_date": r["contest_date"],
            "starter_code": r.get("starter_code", ""),
            "fn_name": fn_name,
            "n_public_tests": len(public),
            "n_private_tests": len(private),
            "n_tests": len(tests),
            "test_types": sorted(set(t.get("testtype") for t in tests)),
            "sample": sample,
        })
    # stable order: contest_date, question_id
    out.sort(key=lambda x: (x["contest_date"], x["question_id"]))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    manifest = {
        "built_utc": now_iso(),
        "dataset": "livecodebench/code_generation_lite release_v6 (test6.jsonl)",
        "dataset_commit": DATASET_SHA,
        "raw": {"data/raw/lcb/test6.jsonl": {"sha256": sha256_file(RAW), "rows": len(rows)}},
        "processed": {"data/processed/lcb_release_v6_175.jsonl": {"sha256": sha256_file(OUT), "rows": len(out)}},
        "official_repo": "LiveCodeBench/LiveCodeBench",
        "official_repo_commit": LCB_COMMIT,
        "official_testing_util": {"third_party/lcb/testing_util.py": {"sha256": sha256_file(os.path.join(BENCH_DIR, "third_party", "lcb", "testing_util.py"))}},
        "note": "This is the official LiveCodeBench release_v6 split (175 problems), NOT the full v1-v6 aggregate (~1055 problems). Official prompt and testing_util.py are used; with a subprocess wrapper around official run_test for isolation.",
    }
    write_json(os.path.join(BENCH_DIR, "data", "lcb_manifest.json"), manifest)
    print(json.dumps({"rows": len(out), "processed_sha256": manifest["processed"]["data/processed/lcb_release_v6_175.jsonl"]["sha256"]}, indent=2))


if __name__ == "__main__":
    main()
