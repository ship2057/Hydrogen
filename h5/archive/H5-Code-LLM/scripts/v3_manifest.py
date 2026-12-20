"""Build DATA_MANIFEST_V3.json + MODEL_SHA256SUMS_V3 and print summary."""
import collections, hashlib, json, os, time
ROOT = "/ship-ai/Hydrogen/h5/code"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    try:
        return json.load(open(path, encoding="utf-8"))
    except Exception:
        return None


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if os.path.exists(path) else []


acc = jl(os.path.join(ROOT, "data/v3/teacher_mbpp_train.jsonl"))
rej = jl(os.path.join(ROOT, "data/v3/teacher_mbpp_train_rejects.jsonl"))
audit = load(os.path.join(ROOT, "data/v3/audit_v3.json"))
info = load(os.path.join(ROOT, "models/student-lora-v3/train_info.json"))
files = {}
for sub in ("data/v3", "scripts", "logs", "results"):
    d = os.path.join(ROOT, sub)
    if not os.path.isdir(d):
        continue
    for name in sorted(os.listdir(d)):
        p = os.path.join(d, name)
        if os.path.isfile(p) and not name.endswith(".pyc") and (sub != "scripts" or name.startswith(("v3_", "run_v3", "train_lora", "infer", "prompts", "teacher_client", "common"))):
            files[sub + "/" + name] = {"bytes": os.path.getsize(p), "sha256": sha256(p)}
for name in ("README_v3.md", "DATA_MANIFEST_V3.json"):
    p = os.path.join(ROOT, name)
    if os.path.isfile(p):
        files[name] = {"bytes": os.path.getsize(p), "sha256": sha256(p)}
model_files = {}
for m in ("student-lora-v3", "student-merged-v3"):
    d = os.path.join(ROOT, "models", m)
    for name in sorted(os.listdir(d)):
        p = os.path.join(d, name)
        if os.path.isfile(p) and name.endswith((".safetensors", ".json", ".jinja")):
            model_files["models/%s/%s" % (m, name)] = {"bytes": os.path.getsize(p), "sha256": sha256(p)}
bench_he = {}
for label, run in (("base", "humaneval164_base_qwen2.5-coder-1.5b-instruct_greedy_v1"),
                   ("v1", "humaneval164_student_merged_v1"), ("v2", "humaneval164_student_merged_v2"),
                   ("v3", "humaneval164_student_merged_v3"), ("teacher", "humaneval164_teacher_qwen4-35b-a3b_nothink_greedy_v1")):
    r = load(os.path.join(ROOT, "bench/results/runs", run, "report.json"))
    if r:
        bench_he[label] = {"run_id": run, "pass@1": r.get("pass@1"), "counts": r.get("counts"), "wilson_95ci": r.get("wilson_95ci"),
                           "output_stats": r.get("output_stats"), "failure_type_counts": r.get("failure_type_counts"),
                           "abstention_primary": (r.get("abstention") or {}).get("primary_count"), "report_built_utc": r.get("report_built_utc")}
bench_mbpp = {}
for label, run in (("base", "mbpp500_base_qwen2.5-coder-1.5b-instruct_greedy_v1"),
                   ("teacher", "mbpp500_teacher_qwen4-35b-a3b_nothink_greedy_v1"),
                   ("v3", "mbpp500_student_merged_v3")):
    r = load(os.path.join(ROOT, "bench/results/runs", run, "report.json"))
    if r:
        bench_mbpp[label] = {"run_id": run, "pass@1": r.get("pass@1"), "counts": r.get("counts"), "wilson_95ci": r.get("wilson_95ci"),
                             "output_stats": r.get("output_stats"), "failure_type_counts": r.get("failure_type_counts"),
                             "abstention_primary": (r.get("abstention") or {}).get("primary_count"), "report_built_utc": r.get("report_built_utc")}
train_log = ""
try:
    train_log = open(os.path.join(ROOT, "logs/v3_train.log"), encoding="utf-8", errors="ignore").read()
except Exception:
    pass
import re
m = re.search(r"examples (\d+) max_len (\d+) mean_len ([0-9.]+) mean_supervised_tokens ([0-9.]+) truncated (\d+)", train_log)
token_stats = {"examples": int(m.group(1)), "max_len": int(m.group(2)), "mean_len": float(m.group(3)), "mean_supervised_tokens": float(m.group(4)), "truncated": int(m.group(5))} if m else {}
stats = {
    "teacher": {"first_pass": {"tasks": 474, "accepted": 391, "rejected": 83}, "retry_rejects": {"todo": 83, "accepted": 13, "rejected": 70},
                "final": {"accepted": len(acc), "rejected": len(rej), "accept_rate": round(len(acc) / 474, 4)},
                "accepted_tokens": {"completion_mean": round(sum(r.get("teacher_completion_tokens") or 0 for r in acc) / max(1, len(acc)), 1),
                                     "prompt_mean": round(sum(r.get("teacher_prompt_tokens") or 0 for r in acc) / max(1, len(acc)), 1)},
                "final_reject_reasons": dict(collections.Counter(r.get("failure_type") for r in rej))},
    "sft": {"samples": audit.get("samples_total") if audit else None, "train": audit.get("samples_train") if audit else None, "dev": audit.get("samples_dev") if audit else None, "by_style": audit.get("samples_by_style") if audit else None},
    "training": {k: info.get(k) for k in ("n_train", "n_dev", "epochs", "lr", "batch_size", "grad_accum", "max_len", "lora_r", "lora_alpha", "elapsed_s", "peak_vram_alloc_gb", "peak_vram_reserved_gb", "train_metrics")} if info else None,
    "token_stats": token_stats,
}
manifest = {"project": "Hydrogen H5-Code v3 (MBPP official train split, code-only SFT)", "owner": "h5-code", "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "status": "v3: HumanEval negative (see README_v3.md); student-merged-v3 NOT deployed",
            "source_policy": {"dataset": "bench/data/raw/mbpp.jsonl (974 tasks)", "train_ids": "1-10 and 511-974 (474 tasks)", "test_ids_forbidden": "11-510 (500 tasks)", "humaneval": "not used for training; read-only for contamination audit and standard eval"},
            "stats": stats, "audit": audit, "humaneval164": bench_he, "mbpp500": bench_mbpp,
            "files": files, "model_files": model_files}
with open(os.path.join(ROOT, "DATA_MANIFEST_V3.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)
with open(os.path.join(ROOT, "MODEL_SHA256SUMS_V3"), "w", encoding="utf-8") as f:
    f.write("\n".join("%s  %s" % (v["sha256"], k) for k, v in sorted(model_files.items())) + "\n")
print(json.dumps(stats["teacher"], ensure_ascii=False))
print("sft", stats["sft"], "train", {k: stats["training"][k] for k in ("elapsed_s", "peak_vram_alloc_gb", "train_metrics")})
print("HE", {k: (round(v["pass@1"], 4), v["counts"]) for k, v in bench_he.items()})
print("MBPP", {k: (round(v["pass@1"], 4), v["counts"]) for k, v in bench_mbpp.items()})
