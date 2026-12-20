"""Official dataset loading + manifest generation with recorded SHA-256 hashes.

Sources (pinned commits fetched 2026-12-20 UTC):
- HumanEval: openai/human-eval @ b9453e8f1865df0a0057a1383767caa400acfbcf
  data/HumanEval.jsonl.gz (164 problems, HumanEval/0..163), official tests included in
  each problem's "test" field; execution follows official human_eval/execution.py.
- MBPP: google-research/google-research @ 49a903f099d140bc4793760b115ded6cc2845e2b
  mbpp/mbpp.jsonl (974 problems). Standard MBPP test split = task_id 11..510 (500 tasks).
  Official "test_list" assertions and "test_setup_code" are used.
"""
import gzip
import json
import os
from datetime import datetime, timezone

from .common import BENCH_DIR, sha256_file, sha256_text, write_json

RAW_DIR = os.path.join(BENCH_DIR, "data", "raw")
PROC_DIR = os.path.join(BENCH_DIR, "data", "processed")

OPENAI_HE_COMMIT = "b9453e8f1865df0a0057a1383767caa400acfbcf"
GOOGLE_MBPP_COMMIT = "49a903f099d140bc4793760b115ded6cc2845e2b"

RAW_FILES = {
    "data/raw/HumanEval.jsonl.gz": {
        "sha256": "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef",
        "source": "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz",
        "repo": "openai/human-eval",
        "commit": OPENAI_HE_COMMIT,
        "license": "MIT (see third_party/openai_human-eval_LICENSE)",
    },
    "data/raw/mbpp.jsonl": {
        "sha256": "ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f",
        "source": "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl",
        "repo": "google-research/google-research",
        "commit": GOOGLE_MBPP_COMMIT,
        "license": "Apache-2.0 (google-research repository)",
    },
    "data/raw/sanitized-mbpp.json": {
        "sha256": "ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9",
        "source": "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/sanitized-mbpp.json",
        "repo": "google-research/google-research",
        "commit": GOOGLE_MBPP_COMMIT,
        "license": "Apache-2.0 (not used for the primary MBPP-500 run; 427 rows, reference only)",
    },
}


def _read_humaneval_raw():
    path = os.path.join(RAW_DIR, "HumanEval.jsonl.gz")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _read_mbpp_raw():
    path = os.path.join(RAW_DIR, "mbpp.jsonl")
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def prepare(verify_raw=True):
    raw_manifest = {}
    for rel, meta in RAW_FILES.items():
        p = os.path.join(BENCH_DIR, rel)
        actual = sha256_file(p) if os.path.exists(p) else None
        ok = (actual == meta["sha256"])
        if verify_raw and not ok:
            raise SystemExit("RAWSHA256 MISMATCH for %s: expected %s got %s" % (rel, meta["sha256"], actual))
        raw_manifest[rel] = dict(meta, actual_sha256=actual, verified=ok)

    he = _read_humaneval_raw()
    he.sort(key=lambda r: int(r["task_id"].split("/")[1]))
    he_out = []
    for r in he:
        he_out.append({
            "task_id": r["task_id"],
            "dataset": "openai/human-eval",
            "prompt": r["prompt"],
            "test": r["test"],
            "entry_point": r["entry_point"],
            "canonical_solution": r["canonical_solution"],
        })
    os.makedirs(PROC_DIR, exist_ok=True)
    he_path = os.path.join(PROC_DIR, "humaneval_164.jsonl")
    with open(he_path, "w", encoding="utf-8") as f:
        for r in he_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    mb = _read_mbpp_raw()
    mb_sel = sorted([r for r in mb if 11 <= int(r["task_id"]) <= 510], key=lambda r: int(r["task_id"]))
    if len(mb_sel) != 500:
        raise SystemExit("MBPP test split expected 500 rows, got %d" % len(mb_sel))
    mb_out = []
    for r in mb_sel:
        mb_out.append({
            "task_id": "MBPP/%d" % int(r["task_id"]),
            "orig_task_id": int(r["task_id"]),
            "dataset": "google-research/mbpp",
            "text": r["text"],
            "test_list": r["test_list"],
            "test_setup_code": r.get("test_setup_code", ""),
            "challenge_test_list": r.get("challenge_test_list", []),
            "code": r["code"],
        })
    mb_path = os.path.join(PROC_DIR, "mbpp_500.jsonl")
    with open(mb_path, "w", encoding="utf-8") as f:
        for r in mb_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "raw_sources": raw_manifest,
        "processed": {
            "data/processed/humaneval_164.jsonl": {
                "sha256": sha256_file(he_path),
                "rows": len(he_out),
                "task_ids": [he_out[0]["task_id"], he_out[-1]["task_id"]],
                "note": "Official OpenAI HumanEval, 164 problems; test field is the official test; canonical_solution kept only for harness self-check, never shown to models.",
            },
            "data/processed/mbpp_500.jsonl": {
                "sha256": sha256_file(mb_path),
                "rows": len(mb_out),
                "task_ids": [mb_out[0]["task_id"], mb_out[-1]["task_id"]],
                "note": "Official Google MBPP full mbpp.jsonl, standard test split task_id 11..510 = 500 tasks. Official test_list (3 asserts/task) and test_setup_code. challenge_test_list excluded from standard pass@1.",
            },
        },
        "third_party": {
            "third_party/openai_execution.py": {
                "sha256": sha256_file(os.path.join(BENCH_DIR, "third_party", "openai_execution.py")),
                "note": "Official OpenAI human-eval execution.py, reference for test semantics. Harness reimplements with subprocess isolation.",
            },
            "third_party/openai_data.py": {
                "sha256": sha256_file(os.path.join(BENCH_DIR, "third_party", "openai_data.py")),
            },
        },
        "prompt_protocol": "harness/prompts.py (PROMPT_VERSION=he_mbpp_chat_v1)",
        "licenses": "HumanEval MIT; MBPP Apache-2.0 (google-research).",
    }
    write_json(os.path.join(BENCH_DIR, "data", "manifest.json"), manifest)
    print(json.dumps({"humaneval": len(he_out), "mbpp": len(mb_out), "humaneval_sha256": manifest["processed"]["data/processed/humaneval_164.jsonl"]["sha256"], "mbpp_sha256": manifest["processed"]["data/processed/mbpp_500.jsonl"]["sha256"]}, indent=2))
    return manifest


def load_bench(bench):
    if bench == "humaneval":
        path = os.path.join(PROC_DIR, "humaneval_164.jsonl")
    elif bench == "mbpp":
        path = os.path.join(PROC_DIR, "mbpp_500.jsonl")
    else:
        raise ValueError("unknown bench: " + str(bench))
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows, {"path": "data/processed/" + os.path.basename(path), "sha256": sha256_file(path), "rows": len(rows)}
