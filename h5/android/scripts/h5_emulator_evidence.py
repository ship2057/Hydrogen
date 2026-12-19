#!/usr/bin/env python3
"""Aggregate H5-Chat APK evidence: APK checks, model/index provenance, emulator cases, UI tests, host parity."""
import argparse, hashlib, json, os, re, subprocess, sys, zipfile
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ANDROID_DIR = os.path.dirname(HERE)
H5_DIR = os.path.dirname(ANDROID_DIR)
TR = os.path.join(ANDROID_DIR, "test_results")
EMU_DIR = os.path.join(TR, "emulator"); PULLED = os.path.join(TR, "pulled")
SHOTS = os.path.join(TR, "screenshots"); HOST_DIR = os.path.join(TR, "host")
BT = "/home/ship-2057/android-toolchain/sdk/build-tools/34.0.0"
H3_LITE_SHA = "d6ac18cffab1b085c58d64c019fabba2dcc0a3fb22fdc8a97cad467d3dd57a6a"
H3_INDEX_SHA = "fe6ab3c113624f0deaa2d8d73001450a378f85ada2cc0bbacc9df5ec6e399418"

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def load(path, default=None):
    try:
        return json.load(open(path, encoding="utf-8"))
    except Exception:
        return default

def aapt_dump(kind, apk):
    p = subprocess.run([os.path.join(BT, "aapt"), "dump", kind, apk], capture_output=True, text=True)
    return p.stdout + p.stderr

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apk", default=os.path.join(H5_DIR, "apk", "hydrogen-h5-chat-preview.apk"))
    ap.add_argument("--model", default=os.path.join(H5_DIR, "o", "h5_o.h2m"))
    ap.add_argument("--index", default=os.path.join(ANDROID_DIR, "inputs", "h5m_baseline_h3_rag.h2mi"))
    args = ap.parse_args()
    checks = []
    def chk(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})
        print("%s  %s %s" % ("PASS" if ok else "FAIL", name, detail))
    apk_sha = sha256(args.apk); apk_size = os.path.getsize(args.apk)
    _z = zipfile.ZipFile(args.apk)
    entry_model_sha = hashlib.sha256(_z.read("assets/models/h5_o.h2m")).hexdigest()
    entry_index_sha = hashlib.sha256(_z.read("assets/memory/h5m_baseline_h3_rag.h2mi")).hexdigest()
    badging = aapt_dump("badging", args.apk)
    perms = aapt_dump("permissions", args.apk)
    pkg = re.search(r"package: name='([^']+)'", badging)
    vname = re.search(r"versionName='([^']+)'", badging)
    vcode = re.search(r"versionCode='([^']+)'", badging)
    label = re.search(r"application-label:'([^']+)'", badging)
    minsdk = re.search(r"sdkVersion:'([0-9]+)'", badging)
    tgtsdk = re.search(r"targetSdkVersion:'([0-9]+)'", badging)
    pkg = pkg.group(1) if pkg else None; vname = vname.group(1) if vname else None; vcode = vcode.group(1) if vcode else None
    label = label.group(1) if label else None; minsdk = minsdk.group(1) if minsdk else None; tgtsdk = tgtsdk.group(1) if tgtsdk else None
    has_perm = ("uses-permission" in perms)
    apk_entries = subprocess.run(["unzip", "-l", args.apk], capture_output=True, text=True).stdout
    model_sha = sha256(args.model); model_size = os.path.getsize(args.model)
    index_sha = sha256(args.index); index_size = os.path.getsize(args.index)
    pre = load(os.path.join(ANDROID_DIR, "logs", "host_preflight_selfcheck.json"), {}) or {}
    sc_host = load(os.path.join(HOST_DIR, "host_selfcheck.json"), {}) or {}
    sc_res = sc_host.get("result") or {}
    m = sc_res.get("model") or {}; mem = sc_res.get("mem") or {}
    autorun = load(os.path.join(EMU_DIR, "autorun_cases.json"), []) or []
    ui = load(os.path.join(EMU_DIR, "ui_cases.json"), {}) or {}
    dumpsys = open(os.path.join(EMU_DIR, "dumpsys_package.txt"), encoding="utf-8").read() if os.path.isfile(os.path.join(EMU_DIR, "dumpsys_package.txt")) else ""
    rt = open(os.path.join(EMU_DIR, "runtime_hashes.txt"), encoding="utf-8").read() if os.path.isfile(os.path.join(EMU_DIR, "runtime_hashes.txt")) else ""
    offline_txt = open(os.path.join(EMU_DIR, "offline_check.txt"), encoding="utf-8").read() if os.path.isfile(os.path.join(EMU_DIR, "offline_check.txt")) else ""
    device_txt = open(os.path.join(EMU_DIR, "device_info.txt"), encoding="utf-8").read() if os.path.isfile(os.path.join(EMU_DIR, "device_info.txt")) else ""

    # ---- H5-O host-side eval (H3 harness, RAG on) for honest quality context
    h5o_eval_rows = []
    eval_csv = os.path.join(H5_DIR, "o", "eval", "final", "main.csv")
    if os.path.isfile(eval_csv):
        import csv as _csv
        _want = [("identity", "accuracy", "dialogue"), ("identity", "accuracy", "dialogue_paraphrase"),
                 ("identity", "accuracy", "identity"), ("identity", "accuracy", "identity_paraphrase"), ("identity", "accuracy", "identity_perturb"),
                 ("ir", "valid_json_rate", "ir"), ("ir", "intent_acc", "ir"), ("ir", "ops_acc", "ir"), ("ir", "exact_ir_acc", "ir"),
                 ("ir", "valid_json_rate", "ir_paraphrase"), ("ir", "intent_acc", "ir_paraphrase")]
        _rows = {}
        for r in _csv.DictReader(open(eval_csv, encoding="utf-8")):
            v = r.get("variant", "")
            if v.startswith("h5_o_v2_rag|"):
                _rows[(r["track"], r["metric"], v.split("|", 1)[1])] = (r.get("value"), r.get("n"))
        for tr, me, st in _want:
            val, n = _rows.get((tr, me, st), (None, None))
            h5o_eval_rows.append({"track": tr, "metric": me, "set": st, "value": val, "n": n})

    # ---- APK / provenance checks
    chk("package is org.hydrogen.h5", pkg == "org.hydrogen.h5", pkg)
    chk("label is Hydrogen H5 Chat", label == "Hydrogen H5 Chat", label)
    chk("minSdk 26 / targetSdk 34", minsdk == "26" and tgtsdk == "34", "%s/%s" % (minsdk, tgtsdk))
    chk("ZERO permissions (no uses-permission)", not has_perm, "aapt dump permissions: %r" % perms.strip()[:120])
    chk("APK contains libh2cli.so x86_64 + arm64", "lib/x86_64/libh2cli.so" in apk_entries and "lib/arm64-v8a/libh2cli.so" in apk_entries)
    chk("APK contains H5-O model only (no H3-Lite/H1/tinyllm assets)", "assets/models/h5_o.h2m" in apk_entries and "assets/memory/h5m_baseline_h3_rag.h2mi" in apk_entries and not re.search(r"tinyllm|h3_lite|h3-lite|hotfix|h1_128|libh1cli", apk_entries))
    chk("APK entry assets/models/h5_o.h2m sha == H5/o/h5_o.h2m", entry_model_sha == model_sha, "%s vs %s" % (entry_model_sha[:16], model_sha[:16]))
    chk("model is NOT H3-Lite (sha differs)", model_sha != H3_LITE_SHA, model_sha[:16])
    chk("APK entry index sha == inputs index == H3 RAG index (fe6ab3c1...)", entry_index_sha == index_sha and index_sha == H3_INDEX_SHA, "%s / %s" % (entry_index_sha[:16], index_sha[:16]))
    chk("host preflight selfcheck ok", bool(pre.get("ok")), "%s/%s" % (pre.get("checks_passed"), pre.get("checks_total")))
    chk("emulator selfcheck ok", any(c.get("tag") == "selfcheck" and c.get("ok") for c in autorun))
    chk("emulator on-device libh2cli sha == APK lib sha", ("device_native_lib=" in rt and rt.split("device_native_lib=")[1].split()[0] == rt.split("host_apk_lib_sha256=")[1].split()[0]) if rt else False, rt.replace("\n", " ")[:160])
    chk("offline: airplane_mode_on=1", "airplane_mode_on=1" in offline_txt, offline_txt.strip().replace("\n", " | ")[:160])
    chk("offline: ping unreachable", ("unreachable" in offline_txt.lower()) or ("100% packet loss" in offline_txt), "")
    chk("device dump shows no requested/used permissions", "android.permission" not in dumpsys and "uses-permission" not in dumpsys, "")

    # ---- parity per case
    def res_of(p):
        j = load(p)
        if not j: return None, None
        return j, (j.get("result") or {})
    def hits_of(r):
        ret = r.get("retrieval") or {}
        return [h.get("doc_id") for h in (ret.get("hits") or [])]
    case_rows = []
    for c in autorun:
        tag = c["tag"]
        if tag == "selfcheck": continue
        ej, er = res_of(os.path.join(PULLED, "result_%s.json" % tag))
        hj, hr = res_of(os.path.join(HOST_DIR, "host_%s.json" % tag))
        row = {"tag": tag, "prompt": c.get("prompt"), "context": c.get("context"), "done": c.get("done"),
               "emulator": {"ok": er.get("ok") if er else None, "text": er.get("text") if er else None, "n_generated": er.get("n_generated") if er else None, "finish_reason": er.get("finish_reason") if er else None, "ms_wall_java": c.get("ms_wall_java"), "ms_total": er.get("ms_total") if er else None, "hits": hits_of(er) if er else []},
               "host": {"ok": hr.get("ok") if hr else None, "text": hr.get("text") if hr else None, "n_generated": hr.get("n_generated") if hr else None, "ms_total": hr.get("ms_total") if hr else None, "hits": hits_of(hr) if hr else []}}
        if er and hr:
            row["parity"] = {"text_equal": er.get("text") == hr.get("text"), "tokens_equal": er.get("tokens") == hr.get("tokens"),
                             "prompt_ids_equal": er.get("prompt_token_ids") == hr.get("prompt_token_ids"), "hits_equal": hits_of(er) == hits_of(hr)}
        else:
            row["parity"] = {"text_equal": False, "tokens_equal": False, "prompt_ids_equal": False, "hits_equal": False}
        case_rows.append(row)
        p = row["parity"]
        chk("case %s: emulator ok + host parity (text/tokens/hits)" % tag, bool(row["emulator"]["ok"]) and p["text_equal"] and p["tokens_equal"] and p["hits_equal"],
            "n_gen=%s finish=%s parity=%s" % (row["emulator"]["n_generated"], row["emulator"]["finish_reason"], p))
    # UI parity + evidence
    for key, tag, hostkey in (("ui_typed", "ui_typed_en", "ui_typed"), ("ui_prefill", "ui_prefill_zh", "ui_prefill")):
        u = ui.get(key, {})
        ev_path = os.path.join(PULLED, tag + ".json")
        ej, er = res_of(ev_path)
        hj, hr = res_of(os.path.join(HOST_DIR, "host_%s.json" % hostkey))
        method = (u.get("typed") or u.get("prefill") or {})
        ok_all = bool(er and er.get("ok")) and bool(hr) and er.get("text") == hr.get("text") and er.get("tokens") == hr.get("tokens") and hits_of(er) == hits_of(hr)
        chk("UI %s: EditText accepted free text + tap 发送 + parity with host" % key, bool(method) and ok_all,
            "edit_text=%r done=%s parity_text=%s" % (method.get("edit_text_before_send"), method.get("done"), bool(er and hr and er.get("text") == hr.get("text"))))
        u["_result"] = {"ok": er.get("ok") if er else None, "text": er.get("text") if er else None, "n_generated": er.get("n_generated") if er else None, "ms_wall_java": ej.get("ms_wall_java") if ej else None, "hits": hits_of(er) if er else [], "parity_with_host": bool(er and hr and er.get("text") == hr.get("text") and er.get("tokens") == hr.get("tokens"))}
        u["_host_text"] = hr.get("text") if hr else None
    ui_sc = load(os.path.join(PULLED, "result_ui_selfcheck.json"), {}) or {}
    ui_sc_res = ui_sc.get("result") or {}
    chk("UI selfcheck button works", bool(ui_sc_res.get("ok")), "%s/%s" % (ui_sc_res.get("checks_passed"), ui_sc_res.get("checks_total")))
    shots = sorted(os.listdir(SHOTS)) if os.path.isdir(SHOTS) else []
    chk("screenshots captured (home, typed, prefill, selfcheck)", all(any(s == n for s in shots) for n in ("h5_ui_home.png", "h5_ui_typed_en.png", "h5_ui_prefill_zh.png", "h5_ui_selfcheck.png")), ", ".join(shots))
    failed = [c for c in checks if not c["ok"]]
    summary = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "apk": {"path": args.apk, "sha256": apk_sha, "bytes": apk_size, "package": pkg, "versionName": vname, "versionCode": vcode, "label": label, "minSdk": minsdk, "targetSdk": tgtsdk, "permissions": [] if not has_perm else perms, "has_internet": "INTERNET" in perms, "entries_contains": [x for x in ("lib/x86_64/libh2cli.so", "lib/arm64-v8a/libh2cli.so", "assets/models/h5_o.h2m", "assets/memory/h5m_baseline_h3_rag.h2mi", "classes.dex") if x in apk_entries]},
        "h5_o_model": {"path": args.model, "sha256": model_sha, "bytes": model_size, "model_name": m.get("model_name"), "family": m.get("family"), "params": m.get("params"), "num_layers": m.get("num_layers"), "d_model": m.get("d_model"), "n_heads": m.get("n_heads"), "vocab_size": m.get("vocab_size"), "max_seq": m.get("max_seq"), "is_h3_lite": model_sha == H3_LITE_SHA},
        "h5m_baseline_index": {"path": args.index, "sha256": index_sha, "bytes": index_size, "equals_h3_rag_index": index_sha == H3_INDEX_SHA, "doc_count": (mem.get("stats") or {}).get("doc_count") if isinstance(mem, dict) else None, "label": "H5-M baseline = H3 RAG/BM25 index (not new H5-M)"},
        "runtime": {"binary": "libh2cli.so (H3 end-side Go PIE runtime, unmodified)", "x86_64_apk_sha256": rt.split("host_apk_lib_sha256=")[1].split()[0] if "host_apk_lib_sha256=" in rt else None, "device_sha256_line": rt.strip()},
        "emulator": {"avd": "tesseract_api34", "offline_check": offline_txt.strip().splitlines(), "device_info": device_txt.strip().splitlines(), "dumpsys_package": dumpsys.strip().splitlines()[:14]},
        "selfcheck": {"host": {"ok": pre.get("ok"), "passed": pre.get("checks_passed"), "total": pre.get("checks_total")}, "emulator": {"ok": ui_sc_res.get("ok"), "passed": ui_sc_res.get("checks_passed"), "total": ui_sc_res.get("checks_total"), "platform": ui_sc_res.get("platform"), "app": ui_sc_res.get("app")}},
        "h5_o_host_eval_rag_on": {"source": eval_csv if os.path.isfile(eval_csv) else None, "note": "H3 harness, RAG on K=3 C=600, greedy; host-side evaluation of the same H5-O v2 model embedded in the APK; not an APK runtime measurement", "rows": h5o_eval_rows},
        "cases": case_rows,
        "ui": ui,
        "checks": checks, "checks_passed": len(checks) - len(failed), "checks_total": len(checks), "all_passed": len(failed) == 0, "failed": [c["name"] for c in failed],
        "limitations": [
            "Preview release: H5-O is a NEW 4.94M language model trained from scratch (init_from empty; new weights; no H3/H4 weights in the model path). It shares the H3-Lite architecture class (3 layers/320d/4 heads/ffn 832/byte-BPE vocab 4096) for compatibility with the existing H3 Go runtime h2cli.",
            "H5-M baseline = H3 RAG/BM25 index (not new H5-M): the new clean-room H5-M (host-side BM25+AST over real corpora) is NOT loadable by h2mem/h2cli and is NOT in this APK.",
            "H5-R (router/translator) and H5-S (state core) are host-only in this release and are NOT integrated into this APK.",
            "The Go runtime libh2cli.so is the unmodified H3 end-side runtime (selfcheck reports app=h2cli); it executes only the H5-O model. H3-Lite, H4, H1 image assets and libh1cli.so are NOT bundled.",
            "Free chat quality is limited by a 4.94M model trained on a small identity/dialogue/chat/IR mix; answers can be repetitive, off-topic or wrong. No LLM fallback, no network, no tool use.",
            "H5-O v2 host-side H3-harness scores (RAG on): dialogue 54.46%, identity 83.58%, IR valid JSON 94.41% / intent 82.68% / exact 11.17%; these are below H3-Lite rerun on dialogue (65.18%) and identity (86.19%). See H5/o/H5_O_RESULTS.md and H5/o/eval/final/.",
            "Decode: greedy, repetition-penalty 1.0, no-repeat-ngram 0 (matches H5-O eval / H3 harness). H5-O notes that -repetition-penalty 1.15 can break loops but it is not enabled or evaluated in this APK. Chat is single-turn (no multi-turn history; H5-S is not integrated).",
            "Tested on Android 14 / API 34 x86_64 emulator (tesseract_api34, offline) only; real devices, arm64-v8a runtime and API 26-33 are UNRUN. Non-greedy sampling parity is UNRUN (greedy only).",
        ],
    }
    json.dump(summary, open(os.path.join(TR, "emulator_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    # ---- markdown
    L = []
    L.append("# Hydrogen H5 Chat (Preview) — emulator evidence")
    L.append("")
    L.append("Generated: %s" % summary["generated_at"])
    L.append("")
    L.append("## Verdict")
    L.append("")
    L.append("**%d/%d checks passed**%s" % (summary["checks_passed"], summary["checks_total"], "" if not failed else " — FAILED: " + ", ".join(c["name"] for c in failed)))
    L.append("")
    L.append("## APK")
    L.append("")
    L.append("| item | value |")
    L.append("|---|---|")
    L.append("| path | `%s` |" % args.apk)
    L.append("| sha256 | `%s` |" % apk_sha)
    L.append("| size | %d bytes (%.2f MB) |" % (apk_size, apk_size / 1048576.0))
    L.append("| package / version | %s / %s (versionCode %s) |" % (pkg, vname, vcode))
    L.append("| label | %s |" % label)
    L.append("| minSdk / targetSdk | %s / %s |" % (minsdk, tgtsdk))
    L.append("| permissions | ZERO (no uses-permission, no INTERNET) |")
    L.append("| runtime | libh2cli.so x86_64 + arm64-v8a (H3 Go PIE runtime, unmodified) |")
    L.append("| assets | `models/h5_o.h2m` (H5-O), `memory/h5m_baseline_h3_rag.h2mi` (H5-M baseline) |")
    L.append("")
    L.append("## H5-O model and H5-M baseline")
    L.append("")
    L.append("- H5-O model `%s`: sha256 `%s`, %d bytes, model_name `%s`, family `%s`, params %s, layers %s, d_model %s, heads %s, vocab %s, max_seq %s." % (args.model, model_sha, model_size, m.get("model_name"), m.get("family"), m.get("params"), m.get("num_layers"), m.get("d_model"), m.get("n_heads"), m.get("vocab_size"), m.get("max_seq")))
    L.append("- **H5-M baseline = H3 RAG/BM25 index (not new H5-M)**: `%s`, sha256 `%s` (equals H3 index `fe6ab3c1…`: %s), %d bytes." % (args.index, index_sha, index_sha == H3_INDEX_SHA, index_size))
    L.append("- H5-O is NOT H3-Lite: model sha differs from H3-Lite `d6ac18cf…`: %s." % (model_sha != H3_LITE_SHA))
    L.append("")
    L.append("## H5-O host-side quality (H3 harness, RAG on K=3/C=600, greedy)")
    L.append("")
    L.append("Source: `%s` (H5-O agent; host-side evaluation of the same model sha embedded in this APK; not an APK runtime measurement)." % eval_csv)
    L.append("")
    L.append("| track | set | metric | value | n |")
    L.append("|---|---|---|---|---|")
    for r in h5o_eval_rows:
        L.append("| %s | %s | %s | %s | %s |" % (r["track"], r["set"], r["metric"], r["value"], r["n"]))
    L.append("")
    L.append("H5-O v2 is better than v1 on dialogue/identity/false-refusal; v1 was better on IR valid/intent. Both are below H3-Lite on dialogue (54.46% vs 65.18%) and slightly below on identity (83.58% vs 86.19%). RAG-off is weak (dialogue 30.36%, identity 3.73%, IR valid 6.70%) -> the APK defaults to RAG on with the H3 index.")
    L.append("")
    L.append("## Device / offline")
    L.append("")
    L.append("```")
    L.append(device_txt.strip())
    L.append("")
    L.append(offline_txt.strip())
    L.append("```")
    L.append("")
    L.append("## Runtime selfcheck (H3 h2cli + H5-O model + baseline index)")
    L.append("")
    L.append("- host: ok=%s, %s/%s checks" % (pre.get("ok"), pre.get("checks_passed"), pre.get("checks_total")))
    L.append("- emulator (UI 自检 button): ok=%s, %s/%s checks, platform=%s, app=%s" % (ui_sc_res.get("ok"), ui_sc_res.get("checks_passed"), ui_sc_res.get("checks_total"), ui_sc_res.get("platform"), ui_sc_res.get("app")))
    L.append("")
    L.append("## Free-chat cases (autorun intent; RAG on/off)")
    L.append("")
    L.append("| tag | prompt | RAG | n_gen | finish | wall ms (Java) | parity text/tokens/hits | reply (truncated) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in case_rows:
        p = r["parity"]; e = r["emulator"]
        txt = (e.get("text") or "").replace("|", "\\|").replace("\n", " ")[:110]
        L.append("| %s | %s | %s | %s | %s | %s | %s/%s/%s | %s |" % (r["tag"], (r["prompt"] or "").replace("|", "\\|").replace("\n", " ")[:50], r["context"], e.get("n_generated"), e.get("finish_reason"), e.get("ms_wall_java"), p["text_equal"], p["tokens_equal"], p["hits_equal"], txt))
    L.append("")
    L.append("## UI free-text evidence")
    L.append("")
    for key in ("ui_typed", "ui_prefill"):
        u = ui.get(key, {})
        r = u.get("_result") or {}
        method = (u.get("typed") or u.get("prefill") or {})
        L.append("### %s" % key)
        L.append("")
        L.append("- input: %r" % u.get("prompt"))
        L.append("- method: %s" % method.get("input_method"))
        L.append("- EditText value before send: %r; done=%s" % (method.get("edit_text_before_send"), method.get("done")))
        L.append("- reply (emulator): %s" % (r.get("text") or "").replace("\n", " "))
        L.append("- host parity: %s" % r.get("parity_with_host"))
        L.append("")
    L.append("## Screenshots")
    L.append("")
    for s in shots:
        L.append("- `%s`" % os.path.join(SHOTS, s))
    L.append("")
    L.append("## Honest limits")
    L.append("")
    for x in summary["limitations"]:
        L.append("- " + x)
    L.append("")
    L.append("## Checks")
    L.append("")
    for c in checks:
        L.append("- %s `%s` %s" % ("PASS" if c["ok"] else "FAIL", c["name"], c["detail"] if not c["ok"] else ""))
    L.append("")
    open(os.path.join(TR, "EMULATOR_EVIDENCE.md"), "w", encoding="utf-8").write("\n".join(L))
    print("\nSUMMARY: %d/%d checks passed; all_passed=%s; APK sha256=%s" % (summary["checks_passed"], summary["checks_total"], summary["all_passed"], apk_sha))
    sys.exit(0 if summary["all_passed"] else 1)

if __name__ == "__main__":
    main()
