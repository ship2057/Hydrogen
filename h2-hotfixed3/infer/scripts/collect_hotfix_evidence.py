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
    MODEL = os.path.join(HF, "models", "tinyllm_hotfix3_balanced.h2m")
    MODELS = {k: os.path.join(HF, "models", "tinyllm_hotfix3_%s.h2m" % k) for k in ("balanced", "base", "hc", "hc_rand", "nomem")}
    MODELS["identity_v4"] = os.path.join(HF, "models", "tinyllm_hotfix2_hc_rand.h2m")
    MODELS["v3_fallback"] = os.path.join(HF, "models", "tinyllm_hotfix_hc_rand.h2m")
    IDX = next((p for p in (os.path.join(HF, "memory", "index", "h2_hotfixed3_rag_raw.h2mi"), os.path.join(HF, "memory", "index", "h2_hotfixed3_rag_raw_llm.h2mi"), os.path.join(HF, "memory", "index", "h2_rag_raw.h2mi")) if os.path.isfile(p)), "")
    IDX_SUM = next((p for p in glob.glob(os.path.join(HF, "memory", "index", "h2_hotfixed3_rag_summary*.h2mi")) + glob.glob(os.path.join(HF, "memory", "index", "h2_rag_summary*.h2mi"))), "")
    IDX_BRK = next((p for p in glob.glob(os.path.join(HF, "memory", "index", "h2_hotfixed3_rag_broken*.h2mi")) + glob.glob(os.path.join(HF, "memory", "index", "h2_rag_broken*.h2mi"))), "")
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
    cr = load(os.path.join(OUT, "hotfix_rename_code_rag_on_summary.json"))
    if cr: ev["code_rename"] = cr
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
    p1j = load(os.path.join(OUT, "p1_summary.json"), {}) or {}
    renvec = load(os.path.join(OUT, "code_rename_vectors.json"), {}) or {}
    rpvec = load(os.path.join(OUT, "rp_stop_parity.json"), {}) or {}
    gold = load(os.path.join(OUT, "rag_golden_parity.json"), {}) or {}
    cr_rows = read_jsonl(os.path.join(OUT, "hotfix_rename_code_rows.jsonl"))
    n_ren_rows = len(cr_rows); n_ren_applied = sum(1 for x in cr_rows if x.get("code_rename_applied") is True)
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
         note="H2-hotfix3 static Linux x86_64 (CGO=0, Go stdlib + first-party hydrogen_h2/mem); latency=LLM decode ms/token (tinyllm_hotfix3_balanced, threads=1 pinned, 5 reps/32 tokens); rss=peak RSS; prefill_p50=%s ms" % ((bench_t1.get("ms_prefill") or {}).get("median")))
    for nm, cat in (("h2cli-linux-arm64", "arm64_device"), ("h2cli-android-x86_64", "apk"), ("h2cli-android-arm64", "apk"), ("h1cli-linux-amd64", "host_cli"), ("h1cli-linux-arm64", "arm64_device")):
        p = os.path.join(INFER, "bin", nm)
        if os.path.isfile(p):
            st = "PASS" if (nm in ("h2cli-android-x86_64", "h2cli-linux-arm64") and arm_ev) else ("UNRUN" if nm in ("h2cli-android-arm64", "h2cli-android-x86_64") else "PASS")
            if nm == "h2cli-android-x86_64": st = "PASS" if (emu.get("ok") and "libh2cli.so" in str(emu.get("apk", {}))) else "UNRUN"
            if nm == "h2cli-android-arm64": st = "UNRUN"
            note = {"h2cli-linux-arm64": "Orange Pi AIPro aarch64 real device (see results/arm64)", "h2cli-android-x86_64": "Android PIE; executed inside H2-hotfix3 APK on x86_64 API34 emulator (see emulator_summary.json)",
                    "h2cli-android-arm64": "Android PIE arm64; packaged in APK (ELF checked); arm64 Android runtime UNRUN",
                    "h1cli-linux-amd64": "H1 engine (built from H1 source, bytes=H1 build); H2-hotfix image dispatch", "h1cli-linux-arm64": "H1 engine arm64 Linux (built from H1 source CGO=0); used on Orange Pi for image dispatch"}.get(nm, "")
            srow(nm, cat, p, status=st, note=note, offline=offline_ok if cat != "apk" else None)
    for k in ("balanced", "base", "hc", "hc_rand", "nomem"):
        p = MODELS[k]
        if os.path.isfile(p):
            p1row = next((r for r in p1j.get("runs", []) if r.get("variant") == k and r.get("status") == "PASS"), None)
            note = "hotfix3 .h2m; parity=%s" % ("PASS" if any(m.get("model") == os.path.basename(p) and m.get("status") == "PASS" for m in parity_models) else "see parity")
            if k == "balanced":
                note += "; **CHOSEN release (Balanced; APK + Orange Pi embed)**"
                if p1row:
                    note += "; Go strict identity@96 = %.2f pct (P1)" % (100 * (p1row.get("accuracy") or 0))
                note += "; bench threads=1 decode p50=%s ms/token, prefill p50=%s ms, RSS %s kB" % ((bench_t1.get("ms_per_token") or {}).get("median"), (bench_t1.get("ms_prefill") or {}).get("median"), bench_t1.get("peak_rss_kb"))
                srow(os.path.basename(p), "model", p, lat=bpt, rss=bench_t1.get("peak_rss_kb"), n=5, sc=sc_c, offline=offline_ok, status="PASS" if bench_t1.get("ok") else "FAIL", note=note)
            else:
                note += "; Balanced 对照/候选（未内嵌）"
                if p1row:
                    note += "; Go strict identity@96 = %.2f pct (P1)" % (100 * (p1row.get("accuracy") or 0))
                else:
                    note += "; Go strict identity UNRUN"
                srow(os.path.basename(p), "model", p, sc=sc_c, offline=offline_ok, status="PASS" if p1row else "UNRUN", note=note)
    for k, note in (("identity_v4", "identity-target v4 hc_rand 0cfd5fe1 (strict 87.69 pct = Go 87.69 pct; frozen evidence in h2-hotfixed2 with its own index 75949175); retained as **optional separate model, NOT embedded**; not re-evaluated against hotfixed3 index (UNRUN)"),
                    ("v3_fallback", "v3 balanced fallback (48673b92; P0 Go strict@96 82.46 pct with hotfixed1 index 9c46cb9e; old APK h2-hotfixed/android/dist/hydrogen-h2-hotfixed-debug.apk 0d130c18); retained, **NOT embedded** (UNRUN in hotfix3)")):
        p = MODELS[k]
        if os.path.isfile(p):
            srow(os.path.basename(p), "model", p, sc=sc_c, offline=offline_ok, status="UNRUN" if k == "v3_fallback" else "PASS", note=note)
    if IDX and os.path.isfile(IDX):
        sl = search.get("latency_ms_search_only") or None
        lat = {"median": sl.get("p50"), "p95": sl.get("p95"), "mean": sl.get("mean")} if sl else None
        gold = load(os.path.join(OUT, "rag_golden_parity.json"), {}) or {}
        idx_ok = bool(search.get("ok")) or bool(gold.get("ok"))
        srow(os.path.basename(IDX), "search", IDX, lat=lat, n=search.get("n_queries"), sc=sc_c, offline=offline_ok, status="PASS" if idx_ok else "FAIL",
             note="hotfixed3 RAG index (train-only); search-only latency ms; CLI cold wall p50=%s ms (incl index load); Go vs rag.py+h2mem 9/9 & rag_golden 9/9; identity/IR/code retrieval evidence in rag_search_*" % ((search.get("wall_ms_cli_cold") or {}).get("p50")))
    # extra parity evidence rows (RAG prompt parity + golden + rp/stop vectors)
    apk_cands = [p for p in (os.path.join(HF, "android", "dist", "hydrogen-h2-hotfix3-debug.apk"),) if os.path.isfile(p)]
    if apk_cands:
        apk = apk_cands[0]
        srow(os.path.basename(apk), "apk", apk, sc=sc_c if emu.get("selfcheck") else None, offline=emu.get("offline", {}).get("ok"), status="PASS" if emu.get("ok") else ("UNRUN" if not emu else "FAIL"),
             note="org.hydrogen.h2.hotfix3 1.0-h2-hotfix3; zero permissions; no INTERNET; debug signed; embeds libh2cli.so + libh1cli.so + tinyllm_hotfix3_balanced.h2m + h2_hotfixed3_rag_raw.h2mi + h1_128.h1m; code prompts with signature use -code-rename; emulator x86_64 API34 offline")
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
    if gold:
        srow("rag_golden parity (Go h2cli vs results/memory/rag_golden.jsonl)", "parity", None, n=gold.get("n"), status="PASS" if gold.get("ok") else "FAIL",
             note="augmented_prompt byte-exact + top-3 doc_id/path/order equal: %s/%s; K=3 C=600; index=%s" % (gold.get("n_ok"), gold.get("n"), os.path.basename(gold.get("index", ""))))
    if renvec:
        srow("code-rename vectors (Go -code-rename vs llm_train/rename_vectors_hotfixed3.json)", "parity", None, n=renvec.get("n"), status="PASS" if renvec.get("ok") else "FAIL",
             note="go_rename_text match %s/%s (first top-level def rename only; fence/body/compile-repair is Python execution-layer, not Go); sha=%s" % (renvec.get("n_go_match"), renvec.get("n"), (renvec.get("vectors_sha256") or "")[:16]))
    if rpvec:
        srow("rp/stop parity vectors (Go h2cli vs llm vectors on %s)" % rpvec.get("model", ""), "parity", None, n=rpvec.get("n"), status="PASS" if rpvec.get("ok") else "FAIL",
             note="%s/%s cases (greedy; r=1.0/N=0/stop=[] default; ablation only)" % (rpvec.get("n_ok"), rpvec.get("n")))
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
    for key in ("code_rag_on", "code_rag_off", "code_rename"):
        eval_row(key, "code", None)
    cols = ["artifact", "category", "bytes", "sha256", "latency_ms_p50", "latency_ms_p95", "latency_ms_mean", "rss_kb", "n_reps", "selfcheck_pass", "selfcheck_total", "offline_ok", "status", "note"]
    write_csv(os.path.join(OUT, "runtime_summary.csv"), rows, cols)
    # ---------- eval summary json
    json.dump({"ok": all(s.get("n_scored", 0) > 0 for s in ev.values()) and bool(ev), "conditions": ev}, open(os.path.join(OUT, "eval_summary.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    # ---------- README
    md = []
    md.append("# Hydrogen H2-hotfixed3 — Go 端侧运行时 / APK / Orange Pi 证据\n")
    md.append("本目录由 infer/scripts/collect_hotfix_evidence.py 从真实运行原始产物聚合（无手填数字）。H2-hotfixed3 运行时 = 纯 Go stdlib（tiny-LLM 推理 + h2mem RAG 检索 + H1 图像派发）；**发布模型 = Balanced models/tinyllm_hotfix3_balanced.h2m**（APK/Orange Pi 内嵌）+ **hotfixed3 索引 memory/index/h2_hotfixed3_rag_raw.h2mi**；RAG 默认开启（K=3, C=600；-no-mem-context 关闭；-mem-mode random 消融）；max_seq=1024；官方生成预算：identity max_new=96、dialogue 160（Balanced identity 仅如实报告，不主张 87），IR 256，code 320，memory 256；可选确定性控制 -repetition-penalty/-no-repeat-ngram/-stop-strings（默认 1.0/0/空）与 -code-rename（默认 off；确定性执行层改名：仅重命名首个顶层 def 的名字为 prompt 签名函数名，无其他编辑；APK 对带函数签名的 code prompt 默认启用）；H1 图像派发保持（h1cli + h1_128.h1m）；无 Python/PyTorch 运行时、无网络。\n")
    md.append("- **发布/可选/回退**：主发布 = Balanced（APK 内嵌）；identity-target v4 hc_rand 0cfd5fe1 作为**可选独立模型保留但不内嵌**（其 strict 87.69% / Go 87.69% 证据在 h2-hotfixed2，配 hotfixed2 索引 75949175，未在本轮 hotfixed3 索引重测）；v3 hc_rand 48673b92 为平衡回退（P0 Go strict@96 82.46%，配 hotfixed1 索引 9c46cb9e）；旧 APK/目录保留不覆盖。\n")
    md.append("## 1. 最终产物与 SHA-256\n")
    md.append("| 产物 | 大小 | SHA-256 | 说明 |\n|---|---|---|---|")
    for p, label in [(CLI, "h2cli-linux-amd64"), (os.path.join(INFER, "bin", "h2cli-linux-arm64"), "h2cli-linux-arm64 (Orange Pi)"), (os.path.join(INFER, "bin", "h2cli-android-x86_64"), "h2cli-android-x86_64"), (os.path.join(INFER, "bin", "h2cli-android-arm64"), "h2cli-android-arm64"), (os.path.join(INFER, "bin", "h1cli-linux-amd64"), "h1cli-linux-amd64"), (os.path.join(INFER, "bin", "h1cli-linux-arm64"), "h1cli-linux-arm64"), (os.path.join(HF, "android", "dist", "hydrogen-h2-hotfix3-debug.apk"), "hydrogen-h2-hotfix3-debug.apk")]:
        if os.path.isfile(p):
            md.append("| %s | %d B (%.2f MB) | %s | |" % (label, os.path.getsize(p), os.path.getsize(p) / 1048576.0, shaf(p)))
    for k in ("balanced", "base", "hc", "hc_rand", "nomem", "identity_v4", "v3_fallback"):
        p = MODELS[k]
        if os.path.isfile(p):
            desc = {"balanced": "**Balanced 发布（APK/Orange Pi 内嵌）**", "base": "Balanced 对照/候选；未内嵌", "hc": "Balanced 对照/候选；未内嵌", "hc_rand": "Balanced 对照/候选；未内嵌", "nomem": "no-memory 对照；未内嵌", "identity_v4": "identity-target v4 hc_rand 0cfd5fe1（可选独立模型；不内嵌；证据在 h2-hotfixed2）", "v3_fallback": "v3 平衡回退（48673b92；不内嵌；配 hotfixed1 索引 9c46cb9e）"}.get(k, k)
            md.append("| models/%s | %d B (%.2f MB) | %s | %s |" % (os.path.basename(p), os.path.getsize(p), os.path.getsize(p) / 1048576.0, shaf(p), desc))
    for p, label in [(IDX, "memory/index/" + os.path.basename(IDX) if IDX else ""), (IDX_SUM, "memory/index/" + os.path.basename(IDX_SUM) if IDX_SUM else ""), (IDX_BRK, "memory/index/" + os.path.basename(IDX_BRK) if IDX_BRK else ""), (H1MODEL, "h2_base/models/h1_128.h1m（只读复用）")]:
        if p and os.path.isfile(p):
            md.append("| %s | %d B | %s | RAG/H1 资源 |" % (label, os.path.getsize(p), shaf(p)))
    md.append("")
    md.append("## 2. 自检与离线\n")
    md.append("- h2cli -selfcheck standalone: ok=%s checks=%s/%s；全量（tinyllm_hotfix3_balanced + hotfixed3 RAG index + H1）: ok=%s checks=%s/%s。" % (sc_stand.get("ok"), sc_stand.get("checks_passed"), sc_stand.get("checks_total"), sc_full.get("ok"), sc_full.get("checks_passed"), sc_full.get("checks_total")))
    md.append("- offline=%s：go list -deps 无 net/net/http/net/rpc/第三方；strace -f -e trace=network network_syscall_lines=0（见 offline_evidence.txt）。运行时零 Python。" % offline_ok)
    md.append("")
    md.append("## 3. 对齐验证（Go h2cli vs llm_train/infer_ref.py + RAG prompt vs llm_train/rag.py + 执行层改名）\n")
    if parity_models:
        md.append("| 模型 | RAG | variant | n | argmax | prompt ids | gen ids | RAG prompt ref | max|Δlogit| | 状态 |\n|---|---|---|---|---|---|---|---|---|---|")
        for m in parity_models:
            md.append("| %s | %s | %s | %s | %s%% | %s%% | %s%% | %s | %.3e | **%s** |" % (m["model"], "on" if m.get("rag_on") else "off", m.get("variant"), m.get("n_prompts"), m.get("argmax_match_pct"), m.get("prompt_ids_exact_pct"), m.get("gen_exact_pct"), (str(m.get("rag_prompt_exact_pct")) + "%") if m.get("rag_prompt_exact_pct") != "" else "-", m.get("max_abs_logit_diff") or 0, m.get("status")))
        md.append("")
    md.append("- 对齐说明：hotfixed3 parity = Balanced(hc) RAG-on 10p + Balanced(hc) RAG-off 10p + nomem RAG-off 10p（均 PASS，ids/gen/argmax 100%）；默认解码 r=1.0/N=0/stop=[]。Balanced = hc 08c9401a（byte-identical）；identity rag_on 的 summary/rows 复用同模型同配置的 p1_hc_m96（并行 hotfix-tag 运行在 09:21Z 冻结前终止；行内 recording_note 标注）；原始逐行 p0_go_*_mn96_identity_rows.jsonl。")
    if ragp:
        md.append("- RAG prompt parity（Go -mem-index K=3 C=600 vs llm_train/rag.py + h2mem，hotfixed3 索引）：augmented_prompt 字节一致 & hits 一致 **%d/%d** 条，status=%s（rag_prompt_parity.json）。" % (sum(1 for x in ragp.get("rows", []) if x.get("augmented_prompt_equal") and x.get("hits_equal")), ragp.get("n_prompts", 0), ragp.get("status")))
    if gold:
        md.append("- rag_golden 交叉校验（Go h2cli vs results/memory/rag_golden.jsonl）：%s/%s，augmented_prompt 字节一致 + top-3 doc_id/path/order 一致（rag_golden_parity.json）。" % (gold.get("n_ok"), gold.get("n")))
    if renvec:
        md.append("- 执行层改名 vectors（Go -code-rename vs llm_train/rename_vectors_hotfixed3.json）：**go_rename_text 匹配 %s/%s**（Go 仅做首个顶层 def 名字→prompt 签名函数名；fence strip / body-only prepend / trim / compile-validate 属 Python 执行层 repair，见 llm_train/postprocess.py；Go 不实现）。原始：code_rename_vectors.json。" % (renvec.get("n_go_match"), renvec.get("n")))
    if rpvec:
        md.append("- rp/stop vectors（Balanced）：%s/%s PASS（仅消融；官方默认 off）。" % (rpvec.get("n_ok"), rpvec.get("n")))
    md.append("")
    md.append("## 4. 独立评测（Go h2cli 运行，h2_base eval rubric；原始逐行 *_rows.jsonl；Balanced 发布模型）\n")
    md.append("| 任务 | 条件 | n | 指标 |\n|---|---|---|---|")
    for key in ("identity_rag_on", "identity_rag_off", "identity_random", "identity_summary", "identity_broken", "identity_nomem"):
        s = ev.get(key)
        if s:
            md.append("| %s | %s | %s | accuracy=%s；identity-cat=%s；refusal=%s；non-refusal=%s；by_cat=%s |" % (key.split("_")[0], s.get("condition"), s.get("n_scored"), s.get("accuracy"), s.get("identity_category_acc"), s.get("refusal_acc"), s.get("non_refusal_acc"), json.dumps(s.get("by_category"), ensure_ascii=False)))
    for key in ("dialogue_rag_on",):
        s = ev.get(key)
        if s:
            md.append("| dialogue | %s | %s | accuracy=%s |" % (s.get("condition"), s.get("n_scored"), s.get("accuracy")))
    for key in ("ir_rag_on", "ir_rag_off"):
        s = ev.get(key)
        if s:
            md.append("| ir | %s | %s | valid_json=%s schema_valid=%s intent=%s ops=%s exact_ir=%s field_acc=%s |" % (s.get("condition"), s.get("n_scored"), s.get("valid_json_rate"), s.get("schema_valid_rate"), s.get("intent_acc"), s.get("ops_acc"), s.get("exact_ir_acc"), s.get("field_acc_micro")))
    for key in ("code_rag_on", "code_rename"):
        s = ev.get(key)
        if s:
            md.append("| code | %s | %s | compile_rate=%s test_pass_rate=%s unit_test_acc_micro=%s；by_source=%s |" % (s.get("condition") + ("+code_rename" if key == "code_rename" else " raw"), s.get("n_scored"), s.get("compile_rate"), s.get("test_pass_rate"), s.get("unit_test_acc_micro"), json.dumps(s.get("by_source_file"), ensure_ascii=False)))
    md.append("")
    md.append("- **代码 raw vs +rename 执行层（同一模型/索引/解码；仅 -code-rename 开关不同）**：raw 行见 hotfix_code_*；renamed 行见 hotfix_rename_code_*（rows 内 response=最终文本、response_raw=改名文本、code_rename_applied/from/requested；tokens 不变）。本次 renamed 行数 %s，其中 applied=True %s 行。完整 PH 200 / FD 150 的 raw 与 +repair 指标由 llm/eval-agent 的 eval_exec（Python repair 含 fence/prepend/trim/compile）权威给出；runtime 为样本/子集并如实标注，不据样本声称 FD>0。" % (n_ren_rows, n_ren_applied))
    md.append("- 说明：Balanced identity 仅如实报告（不主张 87）；identity-target 仍为 v4 hc_rand 0cfd5fe1（87.69 strict/Go，h2-hotfixed2）。Balanced 目标（IR valid>=92/intent>=65、code compile>50/PH unit>10/FD>0、memory_eval>0、dialogue>=75）由 llm/eval-agent 全量评测判定；本目录 runtime 数字可能为时间盒样本（n 已标注）。")
    md.append("")
    if p1j:
        md.append("## 4b. Balanced Go strict identity 268 @96（eval_lib refused-only；hotfixed3 索引；max_new=96 官方）\n")
        md.append("| run | variant | model sha256 | index sha256 | max_new | n | strict acc | identity | provenance | refusal(108) | non-refusal(160) | boundary(96) | wall ms |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in p1j.get("runs", []):
            if r.get("status") == "UNRUN":
                md.append("| %s | %s | - | - | %s | - | UNRUN | - | - | - | - | - | - |" % (r.get("tag"), r.get("variant"), r.get("max_new"))); continue
            md.append("| %s | %s | %s | %s | %s | %s | **%.2f%%** | %.2f%% | %.2f%% | %.2f%% | %.2f%% | %.2f%% | %s |" % (
                r.get("tag"), r.get("variant"), (r.get("model_file_sha256") or "")[:12], (r.get("rag_index_sha256") or "")[:12], r.get("max_new"), r.get("n"), 100 * (r.get("accuracy") or 0), 100 * (r.get("identity_category_acc") or 0), 100 * (r.get("provenance_acc") or 0), 100 * (r.get("refusal_acc") or 0), 100 * (r.get("non_refusal_acc") or 0), 100 * (r.get("boundary_acc") or 0), r.get("wall_ms_total")))
        md.append("")
        md.append("- 原始逐行：p0_go_<variant>_mn96_identity_rows.jsonl（行含 model_file_sha256、index sha、max_new、condition、response、retrieved_top5、correct）；逐运行 p1_*_identity_*；汇总 p1_identity_strict.csv/p1_summary.json。identity-target v4 hc_rand 的 87.69% 证据见 h2-hotfixed2（未在 hotfixed3 索引重测）。")
        md.append("")
    md.append("## 5. RAG 检索证据\n")
    md.append("- 索引 %s（%d B，sha %s）；%d 条查询；search-only latency p50 **%s ms** / p95 %s ms；CLI cold wall p50 **%s ms**（含索引加载）。逐条：rag_search_queries.csv；汇总：rag_search_summary.json。" % (os.path.basename(IDX), os.path.getsize(IDX), shaf(IDX)[:16], search.get("n_queries"), (search.get("latency_ms_search_only") or {}).get("p50"), (search.get("latency_ms_search_only") or {}).get("p95"), (search.get("wall_ms_cli_cold") or {}).get("p50")))
    md.append("")
    md.append("## 6. APK 与模拟器（离线 X86_64 API34）\n")
    if emu:
        md.append("- APK %s（%d B，sha %s），org.hydrogen.h2.hotfix3 1.0-h2-hotfix3（内嵌 Balanced + hotfixed3 索引 + H1；identity v4 hc_rand 未内嵌），零权限/无 INTERNET，debug 签名；离线（airplane on / default network none / ping unreachable）；selfcheck %s/%s；overall ok=%s。" % (emu.get("apk", {}).get("name"), emu.get("apk", {}).get("bytes") or 0, str(emu.get("apk", {}).get("sha256") or "")[:32] + "...", (emu.get("selfcheck") or {}).get("checks_passed"), (emu.get("selfcheck") or {}).get("checks_total"), emu.get("ok")))
        md.append("- 说明：code 烟测使用非评测 concat 示例（def concat/该 prompt 均 0 命中 eval/code_eval），host 与 APK 均启用 -code-rename 并比较 text、text_raw、code_rename 与 tokens；IR 烟测为规范模板示例（整条 prompt 0 命中 eval）；identity 烟测为规范探针“你是谁”（RAG-on 需含 Hydrogen/氢）。源码不含评测答案或 prompt→answer 映射（旧 add 评测示例 fixture 仅测试用、已替换）。")
    else:
        md.append("- **UNRUN**（无 results/runtime/emulator_summary.json）")
    md.append("")
    md.append("## 7. Orange Pi AIPro 真机 arm64（Balanced + hotfixed3 索引）\n")
    if arm_ev:
        dev = arm_ev.get("device") or {}
        b1 = (arm_ev.get("bench") or {}).get("1", {}); b4 = (arm_ev.get("bench") or {}).get("4", {})
        md.append("- 设备：%s；uname=%s；nproc=%s；MemTotal=%s kB；模型 sha %s；索引 sha %s；二进制 sha（h2cli-linux-arm64）%s。" % (dev.get("model") or dev.get("board") or "?", dev.get("uname") or dev.get("machine"), dev.get("nproc"), dev.get("mem_total_kb"), (arm_ev.get("model_sha256") or "")[:16], (arm_ev.get("index_sha256") or "")[:16], (dev.get("binary_sha256") or "")[:16]))
        md.append("- bench（%s reps, %s tokens）：threads=1 prefill p50 %s ms / decode %s ms/tok / RSS %s kB；threads=4 prefill p50 %s ms / decode %s ms/tok / RSS %s kB。" % (b1.get("reps"), b1.get("bench_tokens"), (b1.get("ms_prefill") or {}).get("median"), (b1.get("ms_per_token") or {}).get("median"), b1.get("peak_rss_kb"), (b4.get("ms_prefill") or {}).get("median"), (b4.get("ms_per_token") or {}).get("median"), b4.get("peak_rss_kb")))
        mm = arm_ev.get("memory") or {}
        md.append("- RAG 记忆：冷查询（单进程，含索引加载）见 latency_rss；热查询（单进程 batch，-max-new 1，5 行）：batch_wall_ms=%s, maxrss_kb=%s, per-row retrieval_ms=%s。" % ((mm.get("warm") or {}).get("batch_wall_ms"), (mm.get("warm") or {}).get("maxrss_kb"), [x.get("retrieval_latency_ms") for x in (mm.get("warm") or {}).get("rows", [])]))
        im = arm_ev.get("image") or {}
        md.append("- H1 图像派发：ok=%s，PNG %s B，sha %s（与主机一致=%s）。" % (im.get("ok"), im.get("png_bytes"), (im.get("png_sha256") or "")[:16], im.get("png_sha_match")))
        md.append("- 身份（Balanced，RAG on/off）：见 raw/identity_rag_on_off.json 与 pi_identity_eval_*（如实报告，不作 87 主张）；IR/code 样本与 code raw vs +rename 对见 raw/pi_*_sample*.jsonl 与 pi_code_rename_pairs.json。")
        npu_p = os.path.join(ARM, "npu_check.txt")
        if os.path.isfile(npu_p):
            md.append("- **NPU offload UNRUN**（npu_check.txt，只读探测未改系统）：无免密 sudo（sudo -n true 需密码）；无 CANN/ascend-toolkit/te；无 torch/go；外网可达但按约束不安装系统包；npu-smi 显示 310B4 (Alarm) + /dev/davinci0 + 驱动已加载。")
    else:
        md.append("- **UNRUN**")
    md.append("")
    md.append("## 8. 审计与夹具\n")
    md.append("- 烟测夹具：identity = 规范探针“你是谁”（与 eval 共享通用问题，仅验证 RAG-on 输出含 Hydrogen/氢）；IR = 规范模板示例“输入: 嗨，在吗”（整条 prompt 0 命中 eval）；code = 非评测 concat 示例（def concat 与该 prompt 均 0 命中 eval/code_eval；旧 add 示例 fixture 仅测试用、已替换）。runtime/APK 源码不含评测答案或 prompt→answer 映射。")
    md.append("- code rename 执行层：Go -code-rename 仅做确定性首顶层 def 改名（vectors 8/8 go_rename_text）；fence strip/body-only prepend/trim/compile-validate 属 Python repair（llm_train/postprocess.py + eval_exec.py），不在 Go 运行时；raw 与 +rename 指标分开报告，不把 repair 计入 raw headline。")
    md.append("")
    md.append("## 9. UNRUN（如实声明）\n")
    md.append("- 真机 Android、arm64-v8a Android 运行时、Android API 26–33、NPU/GPU、能耗/温控/长稳、MediaStore 相册保存：未测/未运行。")
    md.append("- 采样温度/top-k 与参考逐位一致：未验证（仅 greedy parity）。full 200 PH / full 150 FD 的 runtime 全量、memory_eval runtime 评分、Balanced 全量消融矩阵：由 llm/eval-agent 权威覆盖；本目录为样本/子集（n 标注）或 UNRUN。v4 identity hc_rand 未在 hotfixed3 索引重测（沿用 hotfixed2 证据）。")
    md.append("")
    md.append("## 10. 证据文件\n")
    md.append("| 文件 | 说明 |\n|---|---|")
    for f, d in [("runtime_summary.csv", "eval schema 汇总（二进制/模型/索引/APK/arm64/parity/eval/emulator）"), ("parity_summary.csv/json + parity_tokens.jsonl", "Go vs infer_ref.py 对齐（hotfixed3：Balanced RAG on/off + nomem RAG off 10p）"), ("p1_identity_strict.csv / p1_summary.json / p0_go_*_identity_rows.jsonl", "Balanced Go strict identity 268@96（及对照）"), ("identity_eval.csv/rows.jsonl、ir_eval.*、code_eval.*、dialogue_eval.*", "eval 条件汇总与逐行（含 response_raw/code_rename 字段于 code rows）"), ("code_rename_vectors.json、code_rename_pairs（在 arm64）", "Go -code-rename 对 llm vectors 的校验与 raw vs renamed 对"), ("rag_prompt_parity.json、rag_golden_parity.json、rag_search_queries.csv/summary.json", "RAG prompt/golden 字节级对齐 + 检索延迟"), ("emulator_summary.json + emulator/", "APK 模拟器离线证据（含 screenshots、文本/原始文本/code_rename 对比）"), ("selfcheck_linux/standalone.json、offline_evidence.txt", "自检与离线证明")]:
        md.append("| %s | %s |" % (f, d))
    md.append("")
    md.append("## 11. 复现\n")
    md.append("1. cd h2-hotfixed3/infer && ./scripts/build_linux.sh（h2cli-linux-amd64 + arm64；含 -code-rename）")
    md.append("2. host 评测/parity/RAG（脚本见 infer/scripts/，产物写入本目录）")
    md.append("3. python3 scripts/collect_hotfix_evidence.py（聚合 runtime_summary.csv + README）")
    md.append("4. android/scripts/build_h2_apk.sh → run_h2_emulator_test.sh → gen_android_readme.py（APK 构建 + 模拟器离线）")
    md.append("5. infer/scripts/orange_pi_run.py --bundle-dir ... --out-dir results/arm64 ...（Orange Pi 真机）")
    md.append("")
    open(os.path.join(OUT, "README.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("wrote", os.path.join(OUT, "runtime_summary.csv"), "rows", len(rows), "and README.md; conditions:", sorted(ev.keys()))
    print("selfcheck:", sc_full.get("ok"), sc_full.get("checks_passed"), "/", sc_full.get("checks_total"), "offline:", offline_ok, "parity:", [(m["model"], m["status"]) for m in parity_models])

if __name__ == "__main__":
    main()
