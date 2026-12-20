"""Build DATA_MANIFEST.json / MODEL_SHA256SUMS for H5/code deliverables."""
import hashlib, json, os, subprocess, sys
root = "/ship-ai/Hydrogen/h5/code"

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def fsize(path):
    return os.path.getsize(path)

def load(path):
    try:
        return json.load(open(path, encoding="utf-8"))
    except Exception:
        return None

files = {}
for sub in ("data", "scripts", "results", "logs"):
    d = os.path.join(root, sub)
    for name in sorted(os.listdir(d)):
        p = os.path.join(d, name)
        if not os.path.isfile(p):
            continue
        if name.endswith((".pyc",)) or name.startswith("_test") or name.startswith("_pilot"):
            continue
        files[sub + "/" + name] = {"bytes": fsize(p), "sha256": sha256(p)}
for name in ("README.md", "DATA_MANIFEST.json"):
    p = os.path.join(root, name)
    if os.path.isfile(p):
        files[name] = {"bytes": fsize(p), "sha256": sha256(p)}
model_files = {}
for m in ("student-merged-v1", "student-lora-v1"):
    d = os.path.join(root, "models", m)
    for name in sorted(os.listdir(d)):
        p = os.path.join(d, name)
        if os.path.isfile(p) and name.endswith((".safetensors", ".json", ".jinja")):
            model_files["models/%s/%s" % (m, name)] = {"bytes": fsize(p), "sha256": sha256(p)}
base_dir = os.path.join(root, "models", "Qwen2.5-Coder-1.5B-Instruct")
for name in ("config.json", "model.safetensors", "tokenizer.json"):
    p = os.path.join(base_dir, name)
    if os.path.isfile(p):
        model_files["models/Qwen2.5-Coder-1.5B-Instruct/" + name] = {"bytes": fsize(p), "sha256": sha256(p)}
audit = load(os.path.join(root, "data", "audit_report.json"))
train = load(os.path.join(root, "models", "student-lora-v1", "train_info.json"))
summ = {}
for n in ("base", "student", "base_neutral", "student_neutral"):
    s = load(os.path.join(root, "results", "summary_%s.json" % n))
    if s:
        summ[n] = {k: s[k] for k in ("n", "n_code", "n_unknown", "code_pass_rate", "code_all_passed", "code_abstained", "micro_test_pass_rate", "unknown_accuracy", "unknown_n_correct", "n_new_tokens_mean")}
bench_he = {}
for run, label in (("humaneval164_base_qwen2.5-coder-1.5b-instruct_greedy_v1", "base"), ("humaneval164_student_merged_v1", "student"), ("humaneval164_teacher_qwen4-35b-a3b_nothink_greedy_v1", "teacher")):
    r = load(os.path.join(root, "bench", "results", "runs", run, "report.json"))
    if r:
        bench_he[label] = {"run_id": run, "pass@1": r.get("pass@1"), "stderr": r.get("stderr"), "bench": r.get("bench"), "report_built_utc": r.get("report_built_utc"), "source": "h5-bench (read-only reference)"}
raw_stats = {}
for n in ("template_train_stats", "template_eval_stats", "unknown_train_stats", "unknown_eval_stats", "gen_train_stats"):
    s = load(os.path.join(root, "data", n + ".json"))
    if s:
        raw_stats[n] = s
manifest = {
    "project": "Hydrogen H5 code capability (H5/code)",
    "owner": "h5-code",
    "status": "v1 negative result: student-merged-v1 NOT deployed as H5-Coder replacement",
    "teacher": {"endpoint": "http://127.0.0.1:21650/v1", "alias": "teacher", "model": "Qwen4-35B-A3B GGUF UD-IQ2_M (llama-server ROCm, -np 4, -c 16384, n_ctx_train 1048576)", "thinking": "disabled via chat_template_kwargs.enable_thinking=false"},
    "student_base": {"model": "Qwen/Qwen2.5-Coder-1.5B-Instruct", "local_path": "/ship-ai/Hydrogen/h5/code/models/Qwen2.5-Coder-1.5B-Instruct", "download": "ModelScope (hf-mirror attempt stalled)"},
    "counts": {"raw": {"template_train": 242, "template_train_accepted": 236, "template_eval": 45, "template_eval_accepted": 44, "unknown_train_requests": 140, "unknown_train_accepted": 121, "unknown_eval_requests": 62, "unknown_eval_accepted": 46}, "sft": {"train": 342, "train_code": 226, "train_unknown": 116, "dev": 15, "dev_code": 10, "dev_unknown": 5}, "eval_pool": {"n": 63, "code": 44, "unknown": 19}},
    "audit": audit, "training": train, "self_eval": summ, "humaneval_standard_eval": bench_he, "raw_generation_stats": raw_stats,
    "files": files, "model_files": model_files,
}
with open(os.path.join(root, "DATA_MANIFEST.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)
sha_lines = []
for p, meta in sorted(model_files.items()):
    sha_lines.append("%s  %s" % (meta["sha256"], p))
with open(os.path.join(root, "MODEL_SHA256SUMS"), "w", encoding="utf-8") as f:
    f.write("\n".join(sha_lines) + "\n")
print("manifest files", len(files), "model files", len(model_files))
print("HE:", {k: round(v["pass@1"], 4) for k, v in bench_he.items()})
print("self_eval:", {k: {kk: v[kk] for kk in ("code_pass_rate", "unknown_accuracy", "n")} for k, v in summ.items()})
print("train:", {k: train[k] for k in ("elapsed_s", "train_metrics", "peak_vram_alloc_gb", "n_train") if k in train})
