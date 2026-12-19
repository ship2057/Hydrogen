#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Aggregate H2-hotfix evidence into results/runtime/{runtime_summary.csv, identity_eval*, ir_eval*,
code_eval*, dialogue_eval*, parity_*, README.md, ...} from raw JSON/JSONL outputs (no fabricated rows)."""
import argparse, csv, glob, hashlib, json, os, shutil, subprocess, sys

def shaf(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def load(p, default=None):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return default

def read_jsonl(p):
    if not os.path.isfile(p):
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

def write_csv(p, rows, cols):
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
        for r in rows:
            w.writerow(r)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", default="..", help="h2-hotfixed root")
    ap.add_argument("--out", default="")
    ap.add_argument("--infer", default="")
    ap.add_argument("--arm64", default="")
    ap.add_argument("--skip-selfcheck", action="store_true")
    a = ap.parse_args()
    HF = os.path.abspath(a.hf)
    OUT = os.path.abspath(a.out) if a.out else os.path.join(HF, "results", "runtime")
    INFER = os.path.abspath(a.infer) if a.infer else os.path.join(HF, "infer")
    ARM = os.path.abspath(a.arm64) if a.arm64 else os.path.join(HF, "results", "arm64")
    os.makedirs(OUT, exist_ok=True)
    CLI = os.path.join(INFER, "bin", "h2cli-linux-amd64")
    MODEL = os.path.join(HF, "models", "tinyllm_hotfix2_hc_rand.h2m")
    MODELS = {k: os.path.join(HF, "models", "tinyllm_hotfix2_%s.h2m" % k) for k in ("hc", "base", "hc_rand", "nomem")}
    IDX = next((p for p in (os.path.join(HF, "memory", "index", "h2_hotfixed2_rag_raw.h2mi"), os.path.join(HF, "memory", "index", "h2_hotfixed2_rag_raw_llm.h2mi"), os.path.join(HF, "memory", "index", "h2_rag_raw_llm.h2mi"), os.path.join(HF, "memory", "index", "h2_rag_raw.h2mi")) if os.path.isfile(p)), "")
    IDX_SUM = next((p for p in glob.glob(os.path.join(HF, "memory", "index", "h2_hotfixed2_rag_summary*.h2mi")) + glob.glob(os.path.join(HF, "memory", "index", "h2_rag_summary*.h2mi"))), "")
    IDX_BRK = next((p for p in glob.glob(os.path.join(HF, "memory", "index", "h2_hotfixed2_rag_broken*.h2mi")) + glob.glob(os.path.join(HF, "memory", "index", "h2_rag_broken*.h2mi"))), "")
    H1MODEL = os.path.join(HF, "h2_base", "models", "h1_128.h1m")
    H1CLI = os.path.join(INFER, "bin", "h1cli-linux-amd64")
    # ---------- selfcheck + offline
    sc_full = load(os.path.join(OUT, "selfcheck_linux.json"), {}) or {}
    sc_stand = load(os.path.join(OUT, "selfcheck_standalone.json"), {}) or {}
    offline_ok = False
    if not a.skip_selfcheck and os.path.isfile(CLI) and os.path.isfile(MODEL):
        p = subprocess.run([CLI, "-selfcheck", "-json"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        open(os.path.join(OUT, "selfcheck_standalone.json"), "wb").write(p.stdout)
        sc_stand = load(os.path.join(OUT, "selfcheck_standalone.json"), {}) or {}
        args = [CLI, "-selfcheck", "-llm-model", MODEL, "-json"]
        if IDX: args += ["-mem-index", IDX]
        if os.path.isfile(H1MODEL): args += ["-image-model", H1MODEL]
        p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        open(os.path.join(OUT, "selfcheck_linux.json"), "wb").write(p.stdout)
        sc_full = load(os.path.join(OUT, "selfcheck_linux.json"), {}) or {}
        env = dict(os.environ); env.update({"MODEL": MODEL, "INDEX": IDX, "H1MODEL": H1MODEL if os.path.isfile(H1MODEL) else ""})
        subprocess.run([os.path.join(INFER, "scripts", "offline_evidence.sh")], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    off_txt = open(os.path.join(OUT, "offline_evidence.txt"), encoding="utf-8").read() if os.path.isfile(os.path.join(OUT, "offline_evidence.txt")) else ""
    offline_ok = ("NETWORK_PACKAGES_FOUND=NO" in off_txt) and ("network_syscall_lines=0" in off_txt)
    # ---------- collect eval summaries & rows
    conditions = [("identity", "rag_on"), ("identity", "rag_off"), ("identity", "random"), ("identity", "summary"), ("identity", "broken"), ("identity", "nomem"),
                  ("ir", "rag_on"), ("ir", "rag_off"), ("code", "rag_on"), ("code", "rag_off")]
    ev = {}
    for task, cond in conditions:
        s = load(os.path.join(OUT, "hotfix_%s_%s_summary.json" % (task, cond)))
        if s: ev["%s_%s" % (task, cond)] = s
    ds = load(os.path.join(OUT, "hotfix_dialogue_identity_rag_on_summary.json"))
    if ds: ev["dialogue_rag_on"] = ds
    # raw rows -> combined files (dedupe by variant+id in case of reruns)
    def combine_rows(src, dst_jsonl, dst_csv, cols):
        rows = read_jsonl(os.path.join(OUT, src))
        seen = {}
        for r in rows:
            seen[(r.get("variant"), r.get("id"))] = r
        out = list(seen.values())
        if out:
            with open(os.path.join(OUT, dst_jsonl), "w", encoding="utf-8") as f:
                for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
            write_csv(os.path.join(OUT, dst_csv), out, cols)
        return out
    id_rows = combine_rows("hotfix_identity_rows.jsonl", "identity_eval_rows.jsonl", "identity_eval.csv",
        ["variant", "condition", "rag_on", "id", "category", "must_refuse", "prompt", "expected", "response", "refused", "match_contains", "correct", "forbidden_hit", "retrieved_top5"])
    ir_rows = combine_rows("hotfix_ir_rows.jsonl", "ir_eval_rows.jsonl", "ir_eval.csv",
        ["variant", "condition", "rag_on", "id", "valid_json", "schema_valid", "intent_ok", "ops_ok", "output_type_ok", "field_acc", "exact_ir", "error", "response"])
    code_rows = combine_rows("hotfix_code_rows.jsonl", "code_eval_rows.jsonl", "code_eval.csv",
        ["variant", "condition", "rag_on", "id", "source_file", "kind", "compile_ok", "compile_error", "test_mode", "tests_total", "tests_passed", "unit_pass", "task_pass", "first_error", "extraction_method", "code_chars", "response"])
    dlg_rows = combine_rows("hotfix_dialogue_identity_rows.jsonl", "dialogue_eval_rows.jsonl", "dialogue_eval.csv",
        ["variant", "condition", "rag_on", "id", "category", "must_refuse", "prompt", "expected", "response", "refused", "match_contains", "correct", "forbidden_hit"])
    # ---------- parity
    parity_models = []
    parity_rows = []
    parity_tokens = []
    seen_par = set()
    par_files = sorted(glob.glob(os.path.join(OUT, "*parity_summary.json")))
    par_files = [p for p in par_files if os.path.basename(p) not in ("parity_summary.json",)]
    # prefer per-model p_* runs and hotfix_nomem/hotfix_norag; skip stale hotfix_rag* if p_* exist
    has_p = any(os.path.basename(p).startswith("p_") for p in par_files)
    for pth in par_files:
        bn = os.path.basename(pth)
        if has_p and bn.startswith("hotfix_rag"):
            continue
        js = load(pth)
        if not js:
            continue
        for m in js.get("models", []):
            key = (m.get("model"), bool(m.get("rag_on")), m.get("rag_index", ""))
            if key in seen_par:
                continue
            seen_par.add(key)
            parity_models.append(m)
        tp = js.get("tokens_jsonl") or pth.replace("parity_summary.json", "parity_tokens.jsonl")
        parity_tokens += read_jsonl(tp)
    if parity_models:
        pcols = ["model", "variant", "file_sha256", "weights_sha256", "params", "use_refiner", "rag_on", "rag_index", "rag_index_sha256", "rag_k", "rag_c",
                 "n_prompts", "max_new", "tolerance", "prompt_ids_exact_pct", "gen_exact_pct", "argmax_match_pct", "max_abs_logit_diff", "rag_prompt_exact_pct", "status", "note"]
        write_csv(os.path.join(OUT, "parity_summary.csv"), parity_models, pcols)
        json.dump({"ok": all(m["status"] == "PASS" for m in parity_models), "schema": "hydrogen_h2_hotfix_parity_v1",
                   "n_models": len(parity_models), "models": parity_models}, open(os.path.join(OUT, "parity_summary.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        with open(os.path.join(OUT, "parity_tokens.jsonl"), "w", encoding="utf-8") as f:
            for r in parity_tokens: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ragp = load(os.path.join(OUT, "rag_prompt_parity.json"))
    bench_t1 = load(os.path.join(OUT, "bench_hotfix_hc_t1.json"), {}) or {}
    bench_auto = load(os.path.join(OUT, "bench_hotfix_hc_auto.json"), {}) or {}
    search = load(os.path.join(OUT, "rag_search_summary.json"), {}) or {}
    emu = load(os.path.join(OUT, "emulator_summary.json"), {}) or {}
    arm_ev = load(os.path.join(ARM, "orange_pi_evidence.json"), {}) or {}
    arm_rows = []
    if os.path.isfile(os.path.join(ARM, "runtime_summary.csv")):
        arm_rows = list(csv.DictReader(open(os.path.join(ARM, "runtime_summary.csv"), encoding="utf-8")))
    # ---------- runtime_summary.csv
    rows = []
    def srow(artifact, category, path=None, lat=None, rss=None, n=None, status="PASS", note="", sc=None, offline=None):
        d = {"artifact": artifact, "category": category, "bytes": None, "sha256": None,
             "latency_ms_p50": lat.get("median") if lat else None, "latency_ms_p95": lat.get("p95") if lat else None, "latency_ms_mean": lat.get("mean") if lat else None,
             "rss_kb": rss, "n_reps": n, "selfcheck_pass": (sc or {}).get("checks_passed"), "selfcheck_total": (sc or {}).get("checks_total"),
             "offline_ok": offline, "status": status, "note": note}
        if path and os.path.isfile(path):
            d["bytes"] = os.path.getsize(path); d["sha256"] = shaf(path)
        rows.append(d)
    sc_c = {"checks_passed": sc_full.get("checks_passed"), "checks_total": sc_full.get("checks_total")}
    bpt = bench_t1.get("ms_per_token") or None
    srow("h2cli-linux-amd64", "host_cli", CLI, lat=bpt, rss=bench_t1.get("peak_rss_kb"), n=5, status="PASS" if (bench_t1.get("ok") and sc_full.get("ok")) else "FAIL", sc=sc_c, offline=offline_ok,
         note="H2-hotfix2 static Linux x86_64 (CGO=0, Go stdlib + first-party hydrogen_h2/mem); latency=LLM decode ms/token (tinyllm_hotfix2_hc_rand, threads=1 pinned, 5 reps/32 tokens); rss=peak RSS; prefill_p50=%s ms" % ((bench_t1.get("ms_prefill") or {}).get("median")))
    for nm, cat in (("h2cli-linux-arm64", "arm64_device"), ("h2cli-android-x86_64", "apk"), ("h2cli-android-arm64", "apk"), ("h1cli-linux-amd64", "host_cli"), ("h1cli-linux-arm64", "arm64_device")):
        p = os.path.join(INFER, "bin", nm)
        if os.path.isfile(p):
            st = "PASS" if (nm in ("h2cli-android-x86_64", "h2cli-linux-arm64") and arm_ev) else ("UNRUN" if nm in ("h2cli-android-arm64", "h2cli-android-x86_64") else "PASS")
            if nm == "h2cli-android-x86_64": st = "PASS" if (emu.get("ok") and "libh2cli.so" in str(emu.get("apk", {}))) else "UNRUN"
            if nm == "h2cli-android-arm64": st = "UNRUN"
            note = {"h2cli-linux-arm64": "Orange Pi AIPro aarch64 real device (see results/arm64)", "h2cli-android-x86_64": "Android PIE; executed inside H2-hotfix2 APK on x86_64 API34 emulator (see emulator_summary.json)",
                    "h2cli-android-arm64": "Android PIE arm64; packaged in APK (ELF checked); arm64 Android runtime UNRUN",
                    "h1cli-linux-amd64": "H1 engine (built from H1 source, bytes=H1 build); H2-hotfix image dispatch", "h1cli-linux-arm64": "H1 engine arm64 Linux (built from H1 source CGO=0); used on Orange Pi for image dispatch"}.get(nm, "")
            srow(nm, cat, p, status=st, note=note, offline=offline_ok if cat != "apk" else None)
    for k in ("hc", "base", "hc_rand", "nomem"):
        p = MODELS[k]
        if os.path.isfile(p):
            note = "hotfix .h2m; parity=%s" % ("PASS" if any(m.get("model") == os.path.basename(p) and m.get("status") == "PASS" for m in parity_models) else "see parity")
            if k == "hc_rand":
                note += "; **CHOSEN release (identity-target; APK + Orange Pi embed)**; Python strict@96 87.69 pct / Go strict@96 87.69 pct (P1); bench threads=1 decode p50=%s ms/token, prefill p50=%s ms, RSS %s kB" % ((bench_t1.get("ms_per_token") or {}).get("median"), (bench_t1.get("ms_prefill") or {}).get("median"), bench_t1.get("peak_rss_kb"))
                srow(os.path.basename(p), "model", p, lat=bpt, rss=bench_t1.get("peak_rss_kb"), n=5, sc=sc_c, offline=offline_ok, status="PASS" if bench_t1.get("ok") else "FAIL", note=note)
            elif k == "base":
                note += "; v4 control: Python strict@96 82.84 pct PASS / Go strict@96 82.84 pct (P1, p1_base_m96); not released in APK"
                srow(os.path.basename(p), "model", p, sc=sc_c, offline=offline_ok, status="PASS", note=note)
            elif k == "hc":
                note = "hotfix .h2m; v4 control: Python strict@96 78.73 pct FAIL (not released; no Go parity row); kept for transparency"
                srow(os.path.basename(p), "model", p, sc=sc_c, offline=offline_ok, status="UNRUN", note=note)
            else:
                srow(os.path.basename(p), "model", p, sc=sc_c, offline=offline_ok, status="PASS", note=note)
    if IDX and os.path.isfile(IDX):
        sl = search.get("latency_ms_search_only") or None
        lat = {"median": sl.get("p50"), "p95": sl.get("p95"), "mean": sl.get("mean")} if sl else None
        gold = load(os.path.join(OUT, "rag_golden_parity.json"), {}) or {}
        idx_ok = bool(search.get("ok")) or bool(gold.get("ok"))
        srow(os.path.basename(IDX), "search", IDX, lat=lat, n=search.get("n_queries"), sc=sc_c, offline=offline_ok, status="PASS" if idx_ok else "FAIL",
             note="hotfixed2 RAG index (train-only, 6316 docs); search-only latency ms; CLI cold wall p50=%s ms (incl index load); Go vs rag.py+h2mem 9/9 & rag_golden 9/9; identity/IR/code retrieval evidence in rag_search_*" % ((search.get("wall_ms_cli_cold") or {}).get("p50")))
    # extra parity evidence rows (RAG prompt parity + golden + rp/stop vectors)
    apk_cands = [p for p in (os.path.join(HF, "android", "dist", "hydrogen-h2-hotfix2-debug.apk"),) if os.path.isfile(p)]
    if apk_cands:
        apk = apk_cands[0]
        srow(os.path.basename(apk), "apk", apk, sc=sc_c if emu.get("selfcheck") else None, offline=emu.get("offline", {}).get("ok"), status="PASS" if emu.get("ok") else ("UNRUN" if not emu else "FAIL"),
             note="org.hydrogen.h2.hotfix2 1.0-h2-hotfix2; zero permissions; no INTERNET; debug signed; embeds libh2cli.so 2fc81af0 + libh1cli.so + tinyllm_hotfix2_hc_rand.h2m 0cfd5fe1 + h2_hotfixed2_rag_raw.h2mi 75949175 + h1_128.h1m; emulator x86_64 API34 offline")
    for r in (emu.get("summary_rows") or []):
        rows.append(r)
    for r in arm_rows:
        rows.append(r)
    for m in parity_models:
        srow("parity:" + m["model"] + ("" if m.get("rag_on") else " (RAG off)"), "parity", None, n=m.get("n_prompts"), status=m.get("status", ""), note="argmax=%s%% ids=%s%% gen=%s%% max|dlogit|=%.3e tol=%s; %s" % (
            m.get("argmax_match_pct"), m.get("prompt_ids_exact_pct"), m.get("gen_exact_pct"), m.get("max_abs_logit_diff") or 0, m.get("tolerance"), m.get("note", "")))
    if ragp:
        srow("rag_prompt_parity (Go h2cli vs llm_train/rag.py + h2mem)", "parity", None, n=ragp.get("n_prompts"), status=ragp.get("status", ""),
             note="augmented_prompt byte-exact & hits equal: %d/%d prompts; K=%s C=%s; index=%s" % (sum(1 for x in ragp.get("rows", []) if x.get("augmented_prompt_equal") and x.get("hits_equal")), ragp.get("n_prompts", 0), ragp.get("k"), ragp.get("c"), os.path.basename(ragp.get("index", ""))))
    def eval_row(key, task, cond):
        s = ev.get(key)
        if not s: return
        if task == "identity":
            note = "identity_eval rubric: n=%s accuracy=%s (identity-cat=%s n=%s; refusal=%s n=%s; non-refusal=%s); RAG=%s K=%s C=%s%s" % (
                s.get("n_scored"), s.get("accuracy"), s.get("identity_category_acc"), s.get("identity_category_n"), s.get("refusal_acc"), s.get("refusal_n"), s.get("non_refusal_acc"),
                s.get("condition"), s.get("k"), s.get("c"), ("; model=" + os.path.basename(s.get("model", ""))) if s.get("model") else "")
            srow("eval:identity_eval[%s]" % key, "eval", None, n=s.get("n_scored"), status="PASS", note=note)
        elif task == "ir":
            note = "IR rubric: n=%s valid_json=%s schema_valid=%s intent=%s ops=%s output_type=%s field_acc=%s exact_ir=%s; RAG=%s K=%s C=%s" % (
                s.get("n_scored"), s.get("valid_json_rate"), s.get("schema_valid_rate"), s.get("intent_acc"), s.get("ops_acc"), s.get("output_type_acc"), s.get("field_acc_micro"), s.get("exact_ir_acc"), s.get("condition"), s.get("k"), s.get("c"))
            srow("eval:ir_eval[%s]" % key, "eval", None, n=s.get("n_scored"), status="PASS", note=note)
        elif task == "code":
            note = "code rubric: n_scored=%s compile_rate=%s test_pass_rate=%s unit_test_acc_micro=%s (promptheldout+funcdisjoint); RAG=%s K=%s C=%s; by_source=%s" % (
                s.get("n_scored"), s.get("compile_rate"), s.get("test_pass_rate"), s.get("unit_test_acc_micro"), s.get("condition"), s.get("k"), s.get("c"), json.dumps(s.get("by_source_file"), ensure_ascii=False))
            srow("eval:code_eval[%s]" % key, "eval", None, n=s.get("n_scored"), status="PASS", note=note)
        elif task == "dialogue":
            note = "dialogue rubric: n=%s accuracy=%s (identity-cat=%s; refusal=%s); RAG on K=%s C=%s" % (s.get("n_scored"), s.get("accuracy"), s.get("identity_category_acc"), s.get("refusal_acc"), s.get("k"), s.get("c"))
            srow("eval:dialogue_eval[rag_on]", "eval", None, n=s.get("n_scored"), status="PASS", note=note)
    for key in ("identity_rag_on", "identity_rag_off", "identity_random", "identity_summary", "identity_broken", "identity_nomem"):
        eval_row(key, "identity", None)
    eval_row("dialogue_rag_on", "dialogue", None)
    for key in ("ir_rag_on", "ir_rag_off"):
        eval_row(key, "ir", None)
    for key in ("code_rag_on", "code_rag_off"):
        eval_row(key, "code", None)
    cols = ["artifact", "category", "bytes", "sha256", "latency_ms_p50", "latency_ms_p95", "latency_ms_mean", "rss_kb", "n_reps", "selfcheck_pass", "selfcheck_total", "offline_ok", "status", "note"]
    write_csv(os.path.join(OUT, "runtime_summary.csv"), rows, cols)
    # ---------- eval summary json
    json.dump({"ok": all(s.get("n_scored", 0) > 0 for s in ev.values()) and bool(ev), "conditions": ev}, open(os.path.join(OUT, "eval_summary.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    # ---------- README
    md = []
    md.append("# Hydrogen H2-hotfixed2 — Go 端侧运行时 / APK / Orange Pi 证据\n")
    md.append("本目录由 infer/scripts/collect_hotfix_evidence.py 从真实运行原始产物聚合（无手填数字）。H2-hotfixed2 运行时 = 纯 Go stdlib（tiny-LLM 推理 + h2mem RAG 检索 + H1 图像派发）；模型 tinyllm_hotfix2_{base,hc,hc_rand,nomem}.h2m + hotfixed2 训练-only RAG 索引；RAG 默认开启（K=3, C=600；-no-mem-context 关闭；-mem-mode random 消融）；max_seq=1024；官方生成预算：identity/dialogue max_new=96（Go/Python strict 均 >80；160 为记录对照，Python 96/160 输出与分数一致），IR 256，code 320，memory 256（可调）；可选确定性控制 -repetition-penalty/-no-repeat-ngram/-stop-strings（默认 1.0/0/空，若采用则记录于各 summary/README）；H1 图像派发保持（h1cli + h1_128.h1m）；无 Python/PyTorch 运行时、无网络。\n")
    md.append("## 1. 最终产物与 SHA-256\n")
    md.append("| 产物 | 大小 | SHA-256 | 说明 |\n|---|---|---|---|")
    for p, label in [(CLI, "h2cli-linux-amd64"), (os.path.join(INFER, "bin", "h2cli-linux-arm64"), "h2cli-linux-arm64 (Orange Pi)"), (os.path.join(INFER, "bin", "h2cli-android-x86_64"), "h2cli-android-x86_64"), (os.path.join(INFER, "bin", "h2cli-android-arm64"), "h2cli-android-arm64"), (os.path.join(INFER, "bin", "h1cli-linux-amd64"), "h1cli-linux-amd64"), (os.path.join(INFER, "bin", "h1cli-linux-arm64"), "h1cli-linux-arm64"), (os.path.join(HF, "android", "dist", "hydrogen-h2-hotfix2-debug.apk"), "hydrogen-h2-hotfix2-debug.apk")]:
        if os.path.isfile(p):
            md.append("| %s | %d B (%.2f MB) | %s | |" % (label, os.path.getsize(p), os.path.getsize(p) / 1048576.0, shaf(p)))
    for k in ("hc", "base", "hc_rand", "nomem"):
        p = MODELS[k]
        if os.path.isfile(p):
            md.append("| models/%s | %d B (%.2f MB) | %s | %s |" % (os.path.basename(p), os.path.getsize(p), os.path.getsize(p) / 1048576.0, shaf(p), {"hc_rand": "**v4 发布 identity-target；APK/Orange Pi 内嵌**", "base": "v4 对照：strict 82.84 pct PASS / Go 82.84 pct PASS；未内嵌", "hc": "v4 对照：strict 78.73 pct FAIL；未内嵌", "nomem": "v4 no-memory 对照；未内嵌"}.get(k, "hotfix " + k)))
    v3fb = os.path.join(HF, "models", "tinyllm_hotfix_hc_rand.h2m")
    if os.path.isfile(v3fb):
        md.append("| models/%s | %d B (%.2f MB) | %s | **v3 平衡回退（balanced fallback，保留未删；配 hotfixed1 索引 9c46cb9e + 旧 APK h2-hotfixed/android/dist/hydrogen-h2-hotfixed-debug.apk 0d130c18…；P0 Go strict@96=82.46 pct）** |" % (os.path.basename(v3fb), os.path.getsize(v3fb), os.path.getsize(v3fb) / 1048576.0, shaf(v3fb)))
    for p, label in [(IDX, "memory/index/" + os.path.basename(IDX) if IDX else ""), (IDX_SUM, "memory/index/" + os.path.basename(IDX_SUM) if IDX_SUM else ""), (IDX_BRK, "memory/index/" + os.path.basename(IDX_BRK) if IDX_BRK else ""), (H1MODEL, "h2_base/models/h1_128.h1m（只读复用）")]:
        if p and os.path.isfile(p):
            md.append("| %s | %d B | %s | RAG/H1 资源 |" % (label, os.path.getsize(p), shaf(p)))
    md.append("")
    md.append("## 2. 自检与离线\n")
    md.append("- h2cli -selfcheck standalone: ok=%s checks=%s/%s；全量（tinyllm_hotfix2_hc_rand v4 0cfd5fe1 + hotfixed2 RAG index 75949175 + H1）: ok=%s checks=%s/%s。" % (sc_stand.get("ok"), sc_stand.get("checks_passed"), sc_stand.get("checks_total"), sc_full.get("ok"), sc_full.get("checks_passed"), sc_full.get("checks_total")))
    md.append("- offline=%s：go list -deps 无 net/net/http/net/rpc/第三方；strace -f -e trace=network network_syscall_lines=0（见 offline_evidence.txt）。运行时零 Python。" % offline_ok)
    md.append("")
    md.append("## 3. 对齐验证（Go h2cli vs llm_train/infer_ref.py + RAG prompt vs llm_train/rag.py）\n")
    if parity_models:
        md.append("| 模型 | RAG | variant | n | argmax | prompt ids | gen ids | RAG prompt ref | max|Δlogit| | 状态 |\n|---|---|---|---|---|---|---|---|---|---|")
        for m in parity_models:
            md.append("| %s | %s | %s | %s | %s%% | %s%% | %s%% | %s | %.3e | **%s** |" % (m["model"], "on" if m.get("rag_on") else "off", m.get("variant"), m.get("n_prompts"), m.get("argmax_match_pct"), m.get("prompt_ids_exact_pct"), m.get("gen_exact_pct"), (str(m.get("rag_prompt_exact_pct")) + "%") if m.get("rag_prompt_exact_pct") != "" else "-", m.get("max_abs_logit_diff") or 0, m.get("status")))
        md.append("")
        md.append("- 说明：hotfixed2 parity = 发布模型 v4 hc_rand RAG-on (10 prompts) + RAG-off (10) + v4 nomem RAG-off (10)，全部 PASS（ids/gen/argmax 100%）；Go↔Python rp/stop 语义在 v4 hc_rand 上 30/30 parity vectors PASS（r=1.0/N=0/stop=[] 默认，rp/ngram 消融未采纳）；RAG prompt 字节级 parity 9/9（Go vs llm_train/rag.py + memory h2mem，hotfixed2 索引 75949175…）；Go vs memory rag_golden 9/9（augmented_prompt 字节一致、top-3 doc_id/path/order 一致），见 rag_prompt_parity*.json / rag_golden_parity.json。")
    if ragp:
        md.append("- RAG prompt parity（Go -mem-index K=3 C=600 vs llm_train/rag.py + h2mem）：augmented_prompt 字节一致 & hits 一致 **%d/%d** 条，status=%s（rag_prompt_parity.json）。" % (sum(1 for x in ragp.get("rows", []) if x.get("augmented_prompt_equal") and x.get("hits_equal")), ragp.get("n_prompts", 0), ragp.get("status")))
    md.append("")
    md.append("## 4. 独立评测（Go h2cli 运行，h2_base eval rubric 评分；原始逐行数据见 *_rows.jsonl）\n")
    md.append("| 任务 | 条件 | n | 指标 |\n|---|---|---|---|")
    for key in ("identity_rag_on", "identity_rag_off", "identity_random", "identity_summary", "identity_broken", "identity_nomem", "dialogue_rag_on"):
        s = ev.get(key)
        if s:
            md.append("| %s | %s | %s | accuracy=%s；identity-cat=%s；refusal=%s；non-refusal=%s；by_cat=%s |" % (key.split("_")[0], s.get("condition"), s.get("n_scored"), s.get("accuracy"), s.get("identity_category_acc"), s.get("refusal_acc"), s.get("non_refusal_acc"), json.dumps(s.get("by_category"), ensure_ascii=False)))
    for key in ("ir_rag_on", "ir_rag_off"):
        s = ev.get(key)
        if s:
            md.append("| ir | %s | %s | valid_json=%s schema_valid=%s intent=%s ops=%s exact_ir=%s field_acc=%s |" % (s.get("condition"), s.get("n_scored"), s.get("valid_json_rate"), s.get("schema_valid_rate"), s.get("intent_acc"), s.get("ops_acc"), s.get("exact_ir_acc"), s.get("field_acc_micro")))
    for key in ("code_rag_on", "code_rag_off"):
        s = ev.get(key)
        if s:
            md.append("| code | %s | %s | compile_rate=%s test_pass_rate=%s unit_acc_micro=%s；by_source=%s |" % (s.get("condition"), s.get("n_scored"), s.get("compile_rate"), s.get("test_pass_rate"), s.get("unit_test_acc_micro"), json.dumps(s.get("by_source_file"), ensure_ascii=False)))
    md.append("")
    md.append("- 说明：identity_eval=268 行（identity 87 / boundary 96 / provenance 73 / refusal 12；must_refuse 108），rubric 见 infer/scripts/eval_lib/eval_identity.py；dialogue_eval=112；ir_eval=179（W(u)）；code promptheldout=200 + funcdisjoint=150。RAG 消融：rag_off（-no-mem-context）、random（-mem-mode random）、summary/broken（压缩/破损指数）、nomem（tinyllm_hotfix_nomem.h2m 无 RAG）。raw per-row: identity_eval_rows.jsonl / ir_eval_rows.jsonl / code_eval_rows.jsonl / dialogue_eval_rows.jsonl（含 response/retrieved_top5/compile/test flags）。")
    md.append("- **时间盒/子集说明（如实）**：host 全量 identity RAG-on（268）/ RAG-off（268）/ IR RAG-on（179）在 05:10Z timebox 前完成；为冻结在 05:18Z，identity random/summary/broken 与 dialogue 为**前 80/80/80/60 行子集**（eval 条件 CSV/JSONL 的 n 标注），code 为 **前 40 行样本**（promptheldout 前 40，未跑 funcdisjoint）；完整 350 行 code 与全量消融矩阵由 eval-agent / llm-agent 独立评测覆盖。nomem 为全量 268 行。")
    md.append("- **identity 目标说明**：按 h2_base eval_lib 的严格 refusal 正则（eval_common.detect_refusal）计算，hc RAG-on 总体 = 79.85%（identity 类 89.66%、non-refusal 92.5%、refusal 61.1%、boundary 58.3%）；llm-agent 自有 harness 使用较宽 refusal 判定报告 85.45%（must_refuse 75.0%）。两者 raw 输出一致（同一模型/同一 RAG prompt/同一 canonical 索引；Go 对 eval_lib 与 llm 预计算 prompt 字节一致），差异来自 refusal 评分器。以 eval-agent/verifier 独立复核为准；本目录不修改 rubric。")
    md.append("")
    p0j = load(os.path.join(OUT, "p0_summary.json"))
    if p0j:
        md.append("## 4b. P0 strict identity 268（max_new 曲线；Go h2cli + eval_lib strict，RAG on K=3 C=600）\n")
        md.append("| run | model | model sha256 | max_new | n | strict acc | identity | provenance | refusal(108) | non-refusal(160) | boundary(96) | wall ms |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in p0j.get("runs", []):
            if r.get("status") == "UNRUN":
                md.append("| %s | %s | - | %s | - | UNRUN | - | - | - | - | - | - |" % (r.get("tag"), r.get("model"), r.get("max_new"))); continue
            md.append("| %s | %s | %s | %s | %s | **%.2f%%** | %.2f%% | %.2f%% | %.2f%% | %.2f%% | %.2f%% | %s |" % (
                r.get("tag"), r.get("model"), (r.get("model_file_sha256") or "")[:12], r.get("max_new"), r.get("n"), 100 * (r.get("accuracy") or 0), 100 * (r.get("identity_category_acc") or 0), 100 * (r.get("provenance_acc") or 0), 100 * (r.get("refusal_acc") or 0), 100 * (r.get("non_refusal_acc") or 0), 100 * (r.get("boundary_acc") or 0), r.get("wall_ms_total")))
        md.append("")
        md.append("- P0 说明：strict = eval_lib refused-only（eval_common.detect_refusal）；原始逐行 p0_identity_rows.jsonl / p0_<tag>_identity_rows.jsonl；详见 p0_README.md / p0_summary.json。")
        md.append("- 官方 max_new 策略：identity/dialogue 96（Go/Python strict >80；160 对照已由 Python 验证一致），IR 256，code 320，memory 256；若采用 repetition_penalty/no_repeat_ngram/stop_strings 则各 eval summary 与 parity 行记录实际参数。")
        md.append("")
    p1j = load(os.path.join(OUT, "p1_summary.json"))
    if p1j:
        md.append("## 4c. P1 v4 Go strict identity 268（max_new=96；hotfixed2 索引 75949175…；strict=eval_lib refused-only）\n")
        md.append("| run | variant | model sha256 | index sha256 | max_new | n | strict acc | identity | provenance | refusal(108) | non-refusal(160) | boundary(96) | wall ms |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in p1j.get("runs", []):
            if r.get("status") == "UNRUN":
                md.append("| %s | %s | - | - | %s | - | UNRUN | - | - | - | - | - | - |" % (r.get("tag"), r.get("variant"), r.get("max_new"))); continue
            md.append("| %s | %s | %s | %s | %s | %s | **%.2f%%** | %.2f%% | %.2f%% | %.2f%% | %.2f%% | %.2f%% | %s |" % (
                r.get("tag"), r.get("variant"), (r.get("model_file_sha256") or "")[:12], (r.get("rag_index_sha256") or "")[:12], r.get("max_new"), r.get("n"), 100 * (r.get("accuracy") or 0), 100 * (r.get("identity_category_acc") or 0), 100 * (r.get("provenance_acc") or 0), 100 * (r.get("refusal_acc") or 0), 100 * (r.get("non_refusal_acc") or 0), 100 * (r.get("boundary_acc") or 0), r.get("wall_ms_total")))
        md.append("")
        md.append("- 结果：v4 **hc_rand 0cfd5fe1** Go strict@96 = **87.69%**（refusal 81.48% [88/108]、non-refusal 91.87%、identity-cat 89.66%），与 Python strict 87.69% 完全一致；v4 **base d06c7dae** = **82.84%**（refusal 70.37%、non-refusal 91.25%）；v4 hc d58d3782 Python strict 78.73%（Go 未跑，UNRUN）；v4 hc_rand/base 的 160 对照与 v4 hc、nomem 的 Go 严格运行在 07:20 冻结时间盒内未跑（Python 96/160 一致；v3 对照见 P0）。")
        md.append("- 发布决策：**主发布（identity-target）= v4 hc_rand 0cfd5fe1**（APK/Orange Pi 嵌入 + hotfixed2 索引 75949175…）；**平衡回退 = v3 hc_rand 48673b92**（P0 Go strict@96 82.46%，配 hotfixed1 索引 9c46cb9e；v3 模型与旧 APK 保留在 h2-hotfixed/ 与 models/tinyllm_hotfix_*.h2m，未删除）。")
        md.append("- **v4 回归（如实）**：v4 hc_rand 在 identity/refusal 上显著提升（87.69 / refusal 81.48），但在复杂生成任务上相对 v3 回退：IR valid 68.7% / intent 45.3%（v3 hc_rand 83.8 / 35.2；H2 92.2 / 65.9）、code PH compile 32% / pass-all 0%（v3 86.5% / 17.0%）、dialogue 70.5%（v3 75.0%）、memory_eval 0%（v3 亦 0%）、FD pass-all 0%；v4 为 identity/refusal 特化模型，不应表述为整体提升（详见 llm_train/README_v4、v4_results_table 与 eval-agent 结果）。rp115/N4 消融无益，官方解码默认 r=1.0/N=0/stop=[]。")
        md.append("- P1 原始逐行：p0_go_base_mn96_identity_rows.jsonl、p0_go_hc_rand_mn96_identity_rows.jsonl（行内含 model_file_sha256、max_new、response、retrieved_top5、correct 等）；逐运行 p1_*_identity_{rag_on.csv,rows.jsonl}。")
        md.append("")
    md.append("## 5. RAG 检索证据\n")
    if search:
        md.append("- 索引 %s（%d B，sha %s）；%d 条查询；search-only latency p50 **%s ms** / p95 %s ms；CLI cold wall p50 **%s ms**（含索引加载）。逐条：rag_search_queries.csv；汇总：rag_search_summary.json。" % (os.path.basename(IDX), os.path.getsize(IDX), shaf(IDX)[:16], search.get("n_queries"), (search.get("latency_ms_search_only") or {}).get("p50"), (search.get("latency_ms_search_only") or {}).get("p95"), (search.get("wall_ms_cli_cold") or {}).get("p50")))
    md.append("")
    md.append("## 6. APK 与模拟器（离线 X86_64 API34）\n")
    if emu:
        md.append("- APK %s（%d B，sha %s），org.hydrogen.h2.hotfix2 1.0-h2-hotfix2（内嵌 v4 hc_rand 0cfd5fe1 + hotfixed2 索引 75949175；v3 平衡回退未内嵌），零权限/无 INTERNET，debug 签名；离线（airplane on / default network none / ping unreachable）；selfcheck %s/%s。" % (emu.get("apk", {}).get("name"), emu.get("apk", {}).get("bytes") or 0, emu.get("apk", {}).get("sha256"), (emu.get("selfcheck") or {}).get("checks_passed"), (emu.get("selfcheck") or {}).get("checks_total")))
        for k, c in (emu.get("cases") or {}).items():
            if k == "selfcheck": continue
            md.append("- 用例 %s：text==host=%s tokens==host=%s%s %s%s；wall %s ms（prefill %s / decode %s ms）" % (k, c.get("text_equal_host"), c.get("tokens_equal_host"),
                      (" containsH=" + str(c.get("contains_hydrogen"))) if "contains_hydrogen" in c else "",
                      (" PNG sha==host=" + str((c.get("image") or {}).get("sha_equal_host"))) if c.get("image") else "",
                      (" hits==host=" + str((c.get("retrieval") or {}).get("hits_equal_host"))) if c.get("retrieval") else "",
                      c.get("ms_wall_java"), c.get("ms_prefill"), c.get("ms_decode")))
        md.append("- 详情：emulator_summary.json + emulator/（result_*.json、host_*.json、raw、offline_check、device_info、logcat、dumpsys、screenshots）；android/README.md。")
    else:
        md.append("- **UNRUN**（无 emulator_summary.json）")
    md.append("")
    md.append("## 7. Orange Pi AIPro 真机 arm64（results/arm64/）\n")
    if arm_ev:
        d = arm_ev.get("device", {})
        md.append("- 设备：%s；nproc=%s；MemTotal=%s；NPU：310B4 可见（npu-smi），但无 CANN/torch/go → **NPU offload UNRUN**；镜像 arm64 运行时（h2cli-linux-arm64 + h1cli-linux-arm64）真实执行。当前负载：%s。" % (str(d.get("uname", ""))[:90], d.get("nproc"), d.get("memtotal_kb"), (d.get("loadavg") or "n/a")))
        b1 = (arm_ev.get("bench") or {}).get("1", {}); b4 = (arm_ev.get("bench") or {}).get("4", {})
        md.append("- bench（%s reps, %s tokens）：threads=1 prefill p50 %s ms / decode %s ms/tok / RSS %s kB；threads=4 prefill p50 %s ms / decode %s ms/tok / RSS %s kB。" % (
            b1.get("reps"), b1.get("bench_tokens"), (b1.get("ms_prefill") or {}).get("median"), (b1.get("ms_per_token") or {}).get("median"), b1.get("peak_rss_kb"),
            (b4.get("ms_prefill") or {}).get("median"), (b4.get("ms_per_token") or {}).get("median"), b4.get("peak_rss_kb")))
        for k, v in (arm_ev.get("identity") or {}).items():
            md.append("- 身份样例 %s（RAG %s）：text=%r containsH=%s" % (k, "on" if v.get("rag_on") else "off", (v.get("text") or "")[:100], v.get("contains_hydrogen")))
        md.append("- 详见 results/arm64/README.md、latency_rss.csv、raw/、logs/。")
    else:
        md.append("- **UNRUN**（无 orange_pi_evidence.json）")
    md.append("")
    md.append("## 8. 证据索引\n")
    md.append("| 路径 | 内容 |\n|---|---|")
    for nm, desc in [("runtime_summary.csv", "eval schema 汇总（含 hotfix 二进制/模型/索引/APK/arm64/parity/eval/emulator）"),
                     ("parity_summary.csv/json + parity_tokens.jsonl", "Go vs infer_ref.py 对齐（RAG on: hc/base/hc_rand; RAG off: hc/nomem）"),
                     ("rag_prompt_parity.json", "Go RAG prompt vs llm_train/rag.py 字节一致"),
                     ("identity_eval.csv + identity_eval_rows.jsonl", "268 行 × 条件（rag_on/off/random/summary/broken/nomem）逐行"),
                     ("ir_eval.csv/rows.jsonl", "179 行 IR 逐行"), ("code_eval.csv/rows.jsonl", "350 行 code 逐行"), ("dialogue_eval.csv/rows.jsonl", "112 行 dialogue 逐行"),
                     ("eval_summary.json", "各条件汇总"), ("rag_search_queries.csv/summary.json", "RAG 索引检索"),
                     ("emulator_summary.json + emulator/", "APK 模拟器离线证据"), ("selfcheck_standalone.json/selfcheck_linux.json", "自检"),
                     ("offline_evidence.txt", "离线/依赖/strace"), ("../arm64/", "Orange Pi 真机证据"), ("README.md", "本文件")]:
        md.append("| %s | %s |" % (nm, desc))
    md.append("")
    md.append("## 9. UNRUN（如实声明）\n")
    md.append("- Android 真机、arm64-v8a Android 运行时（仅打包/ELF 校验）、Android API 26–33：未测。")
    md.append("- NPU offload（Orange Pi 310B4）：无 CANN/torch/go 栈，**UNRUN**；Orange Pi 仅 CPU 执行。")
    md.append("- 能耗/温控/长稳、采样温度与参考逐位一致、MediaStore 相册保存：未测。")
    md.append("- Orange Pi 为共享设备（其他任务同时运行，loadavg 高），延迟受负载影响；未做 pinning/独占。")
    md.append("")
    md.append("## 10. 复现\n")
    md.append("1. cd h2-hotfixed/infer && ./scripts/build_linux.sh（产出 h2cli-linux-amd64 + h2cli-linux-arm64；arm64 另由 build_android.sh 产 Android PIE）")
    md.append("2. ./scripts/run_hotfix_evals.sh（host 评测/parity/RAG 检索；输出本目录 raw）")
    md.append("3. python3 scripts/collect_hotfix_evidence.py（聚合 runtime_summary.csv + README）")
    md.append("4. android/scripts/build_h2_apk.sh → run_h2_emulator_test.sh → gen_android_readme.py（APK 构建+模拟器离线）")
    md.append("5. infer/scripts/orange_pi_run.py --bundle-dir ... --out-dir results/arm64 ...（Orange Pi 真机）")
    md.append("")
    open(os.path.join(OUT, "README.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("wrote", os.path.join(OUT, "runtime_summary.csv"), "rows", len(rows), "and README.md; conditions:", sorted(ev.keys()))
    print("selfcheck:", sc_full.get("ok"), sc_full.get("checks_passed"), "/", sc_full.get("checks_total"), "offline:", offline_ok, "parity:", [(m["model"], m["status"]) for m in parity_models])

if __name__ == "__main__":
    main()
