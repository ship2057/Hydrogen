# SPDX-License-Identifier: AGPL-3.0-or-later
"""Refresh split counts in stats.json after post-guard test filtering (no data rewrite)."""
import hashlib
import json
import os
from collections import Counter

base = "/ship-ai/Hydrogen/h2/llm_from_scratch"
stats_path = os.path.join(base, "data_llm_final", "stats.json")
with open(stats_path) as f:
    stats = json.load(f)
for split in ("train", "val", "test"):
    p = os.path.join(base, "data_llm_final", split + ".jsonl")
    rows = [json.loads(l) for l in open(p) if l.strip()]
    by_task = Counter(e["task"] for e in rows)
    by_origin = Counter(e["origin"] for e in rows)
    by_bo = Counter(e["origin"] + ":" + e["task"] for e in rows)
    s = stats["splits"][split]
    s["total"] = len(rows)
    s["by_task"] = dict(by_task)
    s["by_origin"] = dict(by_origin)
    s["by_origin_task"] = dict(by_bo)
    s["teacher_kept"] = sum(1 for e in rows if e["origin"] == "teacher")
    s["fallback_kept"] = sum(1 for e in rows if e["origin"] == "fallback")
    s["code_synth_kept"] = sum(1 for e in rows if e["origin"] == "code_synth")
    s["file_sha256"] = hashlib.sha256(open(p, "rb").read()).hexdigest()
stats["notes"] = [
    "test counts recomputed after post-guard test filter (4 synth test rows dropped for train/val collision).",
    "train and val share 3 exact synth prompt forms (e.g. '你好呀', 'Hey') by synthetic design; benign.",
    "test contains the frozen teacher_test rows (held out from train/val) that also source data/eval.",
]
with open(stats_path, "w") as f:
    json.dump(stats, f, ensure_ascii=False, indent=2)
with open("/ship-ai/Hydrogen/h2/results/llm/final_data_stats.json", "w") as f:
    json.dump(stats, f, ensure_ascii=False, indent=2)
print({sp: (stats["splits"][sp]["total"], stats["splits"][sp]["by_origin"]) for sp in ("train", "val", "test")})
print("verification", stats["verification"])
