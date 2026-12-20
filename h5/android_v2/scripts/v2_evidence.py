#!/usr/bin/env python3
"""Aggregate H5-Chat v2 Preview evidence: APK checks, model provenance, emulator pipeline cases, UI tests, host parity."""
import argparse, hashlib, json, os, shutil, subprocess, sys
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ANDROID_DIR = os.path.dirname(HERE)
H5_DIR = os.path.dirname(ANDROID_DIR)
TR = os.path.join(ANDROID_DIR, "test_results")
EMU_DIR = os.path.join(TR, "emulator"); PULLED = os.path.join(TR, "pulled")
SHOTS = os.path.join(TR, "screenshots"); HOST_DIR = os.path.join(TR, "host")
DELIVER = os.path.join(H5_DIR, "apk_v2")
LOGS = os.path.join(ANDROID_DIR, "logs")

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def loadj(path, default=None):
    try: return json.load(open(path, encoding="utf-8"))
    except Exception: return default

def read(p, default=""):
    try: return open(p, encoding="utf-8").read()
    except Exception: return default

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apk", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--s-bin", required=True); ap.add_argument("--r-bin", required=True); ap.add_argument("--itos", required=True)
    a = ap.parse_args()
    cases = loadj(os.path.join(EMU_DIR, "autorun_cases.json"), [])
    ui = loadj(os.path.join(EMU_DIR, "ui_cases.json"), {})
    host = loadj(os.path.join(HOST_DIR, "host_reference.json"), {})
    by_tag = {c["tag"]: c for c in cases}
    pulled = {fn: loadj(os.path.join(PULLED, fn)) for fn in os.listdir(PULLED) if fn.endswith(".json")} if os.path.isdir(PULLED) else {}
    checks = []
    def chk(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)[:400]})
        return bool(ok)
    def pipe_of(rec):
        if not rec: return {}
        if rec.get("pipeline"): return rec["pipeline"]
        return (pulled.get("result_%s.json" % rec["tag"], {}) or {}).get("pipeline", {}) or {}
    def hostp(tag): return (host.get(tag) or {}).get("pipeline", {}) or {}
    def hosth(tag): return (host.get(tag) or {}).get("h5o", {}) or {}
    def text_of(rec):
        p = pipe_of(rec); h = p.get("h5o") or {}
        return h.get("text") or ""
    def parity(tag, rec):
        p = pipe_of(rec); hp = hostp(tag); hh = hosth(tag)
        if not p or not hp: return False, "missing pipeline/host"
        eq = (p.get("route") == hp.get("route") and p.get("state_json") == hp.get("state_json") and p.get("src_ids") == hp.get("src_ids") and p.get("route_tokens") == hp.get("route_tokens"))
        heq = ((p.get("h5o") or {}).get("text") == hh.get("text")) and ((p.get("h5o") or {}).get("n_generated") == hh.get("n_generated"))
        return (eq and heq), "route/state/tokens equal=%s h5o text equal=%s" % (eq, heq)

    apk_sha = sha(a.apk); apk_size = os.path.getsize(a.apk)
    # ---------------- static/package checks
    badging = read(os.path.join(LOGS, "aapt_badging.txt")); perms = read(os.path.join(LOGS, "aapt_permissions.txt")); xm = read(os.path.join(LOGS, "manifest_xmltree.txt")); contents = read(os.path.join(LOGS, "apk_contents.txt"))
    chk("apk package org.hydrogen.h5", "package: name='org.hydrogen.h5'" in badging)
    chk("apk versionName 0.4-preview-v2 / versionCode 2", "versionName='0.4-preview-v2'" in badging and "versionCode='2'" in badging)
    chk("apk label H5-Chat v2 Preview", "application-label:'H5-Chat v2 Preview'" in badging)
    chk("apk minSdk 26 / targetSdk 34", "sdkVersion:'26'" in badging and "targetSdkVersion:'34'" in badging)
    chk("apk zero permissions", "uses-permission" not in perms and "uses-permission" not in xm)
    chk("apk no INTERNET", "android.permission.INTERNET" not in xm)
    chk("apk bundles H5-S, H5-R, itos, H5-O", all(x in contents for x in ["assets/models/h5_s_v2.bin", "assets/models/h5_r_v2.bin", "assets/models/h5_r_itos.txt", "assets/models/h5_o.h2m"]))
    chk("apk has NO H3 RAG / H5-M index", not any(x in contents.lower() for x in ["h2mi", "h5m_baseline", "rag_raw"]))
    chk("apk has no H3-Lite/H4/H1 assets", not any(x in contents.lower() for x in ["tinyllm", "h3_lite", "h3-lite", "libh1cli", "h1_128"]))
    import zipfile
    z = zipfile.ZipFile(a.apk)
    pairs = [("assets/models/h5_o.h2m", a.model), ("assets/models/h5_s_v2.bin", a.s_bin), ("assets/models/h5_r_v2.bin", a.r_bin), ("assets/models/h5_r_itos.txt", a.itos)]
    okp = all(hashlib.sha256(z.read(arc)).hexdigest() == sha(fn) for arc, fn in pairs)
    chk("apk asset bytes == inputs", okp, {arc: sha(fn)[:16] for arc, fn in pairs})
    rt = read(os.path.join(EMU_DIR, "runtime_hashes.txt")); off = read(os.path.join(EMU_DIR, "offline_check.txt"))
    chk("emulator offline (airplane, no default network)", "airplane_mode_on=1" in off and "Network is unreachable" in off)
    chk("device libh2cli sha == APK lib sha", ("device_native_lib=" in rt and "host_apk_lib_sha256=" in rt and rt.split("device_native_lib=")[1].split()[0] == rt.split("host_apk_lib_sha256=")[1].split()[0]), rt.replace("\n", " ")[:160])
    lg = read(os.path.join(EMU_DIR, "logcat.txt"))
    chk("logcat no FATAL/AndroidRuntime crash", ("FATAL EXCEPTION" not in lg and "AndroidRuntime: FATAL" not in lg))

    # ---------------- selfcheck
    sc = by_tag.get("selfcheck", {})
    chk("emulator selfcheck ok", bool(sc.get("ok")) and sc.get("checks_passed") == sc.get("checks_total"), "%s/%s" % (sc.get("checks_passed"), sc.get("checks_total")))
    # ---------------- strawberry
    sb = by_tag.get("strawberry", {}); sbp = pipe_of(sb); sbh = sbp.get("h5o") or {}
    chk("strawberry: H5-R route count_char|strawberry|r", sbp.get("route") == "count_char|strawberry|r", sbp.get("route"))
    chk("strawberry: H5-S computes 3 (truth 3, verified)", sbp.get("h5s_count_answer") == 3 and sbp.get("h5s_count_truth") == 3, "answer=%s truth=%s" % (sbp.get("h5s_count_answer"), sbp.get("h5s_count_truth")))
    chk("strawberry: state task=count_char", sbp.get("state_task") == "count_char" and '"answer":3' in (sbp.get("state_json") or ""), sbp.get("state_json"))
    chk("strawberry: H5-O text has 3", "3" in (sbh.get("text") or ""), sbh.get("text"))
    p_ok, p_d = parity("strawberry", sb); chk("strawberry: emulator == host (route/state/H5-O text)", p_ok, p_d)
    # ---------------- count mississippi
    sbe = by_tag.get("strawberry_en", {}); sbep = pipe_of(sbe); sbeh = sbep.get("h5o") or {}
    chk("strawberry_en: H5-R count_char|strawberry|r, H5-S=3, H5-O has 3", sbep.get("route") == "count_char|strawberry|r" and sbep.get("h5s_count_answer") == 3 and "3" in (sbeh.get("text") or ""), "%s / %s / %s" % (sbep.get("route"), sbep.get("h5s_count_answer"), sbeh.get("text")))
    p_ok, p_d = parity("strawberry_en", sbe); chk("strawberry_en: emulator == host", p_ok, p_d)
    ms = by_tag.get("count_mississippi", {}); msp = pipe_of(ms); msh = msp.get("h5o") or {}
    chk("mississippi: H5-R count_char|mississippi|s, H5-S=4, H5-O has 4", msp.get("route") == "count_char|mississippi|s" and msp.get("h5s_count_answer") == 4 and "4" in (msh.get("text") or ""), "%s / %s / %s" % (msp.get("route"), msp.get("h5s_count_answer"), msh.get("text")))
    p_ok, p_d = parity("count_mississippi", ms); chk("mississippi: emulator == host", p_ok, p_d)
    # ---------------- arithmetic
    mz = by_tag.get("arith_zh_k2", {}); mzp = pipe_of(mz); mzh = mzp.get("h5o") or {}
    chk("arith 7+5 zh (in-dist '初始时 R0=7...加上 5'): H5-R route init=[0]*8 program=[set,0,7;add,0,5], H5-S r0=12, H5-O text has 12", mzp.get("route") == "register|init=0,0,0,0,0,0,0,0|program=[0,0,7;1,0,5]" and mzp.get("h5s_registers") == [12, 0, 0, 0, 0, 0, 0, 0] and "12" in (mzh.get("text") or "") and mzp.get("h5o_question") == mzp.get("prompt"), "route=%s regs=%s text=%r" % (mzp.get("route"), mzp.get("h5s_registers"), mzh.get("text")))
    p_ok, p_d = parity("arith_zh_k2", mz); chk("arith 7+5 zh: emulator == host", p_ok, p_d)
    re = by_tag.get("register_en", {}); rep = pipe_of(re); reh = rep.get("h5o") or {}
    chk("register EN K=4: H5-S registers [11,12,8,9,9,7,11,0], H5-O text has r0 = 11", rep.get("h5s_registers") == [11, 12, 8, 9, 9, 7, 11, 0] and rep.get("h5s_registers") == rep.get("h5s_truth_registers") and "11" in (reh.get("text") or ""), "regs=%s truth=%s text=%r" % (rep.get("h5s_registers"), rep.get("h5s_truth_registers"), reh.get("text")))
    p_ok, p_d = parity("register_en", re); chk("register EN K=4: emulator == host", p_ok, p_d)
    ar2 = by_tag.get("arith_r0_zh", {}); ar2p = pipe_of(ar2); ar2h = ar2p.get("h5o") or {}
    chk("arith R0=3+4: H5-S r0=7, H5-O text has 7, original question used", (ar2p.get("h5s_registers") or [None])[0] == 7 and "7" in (ar2h.get("text") or "") and ar2p.get("h5o_question") == ar2p.get("prompt"), "regs=%s text=%s Q=%r" % (ar2p.get("h5s_registers"), ar2h.get("text"), ar2p.get("h5o_question")))
    p_ok, p_d = parity("arith_r0_zh", ar2); chk("arith R0=3+4: emulator == host", p_ok, p_d)
    are = by_tag.get("arith_en", {}); arep = pipe_of(are); areh = arep.get("h5o") or {}
    chk("arith EN 7+5: H5-R register route, H5-S r0=12, H5-O text has 12", (arep.get("route") or "").startswith("register|") and (arep.get("h5s_registers") or [None])[0] == 12 and "12" in (areh.get("text") or ""), "%s / %s / %s" % (arep.get("route"), arep.get("h5s_registers"), areh.get("text")))
    p_ok, p_d = parity("arith_en", are); chk("arith EN 7+5: emulator == host", p_ok, p_d)

    # ---------------- chat cases (off-domain -> H5-O {task:chat}, no loops/identity/refusal)
    chat_tags = ["chat_hello", "chat_tired", "chat_sad", "chat_identity", "chat_joke", "chat_en"]
    for tag in chat_tags:
        c = by_tag.get(tag, {}); p = pipe_of(c); h = p.get("h5o") or {}; t = h.get("text") or ""
        okc = (p.get("state_task") == "chat" and bool(h.get("ok")) and not p.get("fallback") and p.get("guard") == "none" and len(t) > 0 and "我是氢" not in t and "无法联网" not in t)
        chk("chat %s: H5-O chat state, non-empty, no loop/identity/refusal" % tag, okc, "state=%s guard=%s fallback=%s text=%r" % (p.get("state_task"), p.get("guard"), p.get("fallback"), t[:80]))
        p_ok, p_d = parity(tag, c); chk("chat %s: emulator == host" % tag, p_ok, p_d)
    # ---------------- ablations
    h5s_off = by_tag.get("ablate_h5s_off", {}); hp = pipe_of(h5s_off); hh = (hp.get("h5o") or {})
    chk("ablation H5-S off: same route, state_zero answer != 3", hp.get("route") == "count_char|strawberry|r" and hp.get("h5s_count_answer") != 3, "route=%s answer=%s" % (hp.get("route"), hp.get("h5s_count_answer")))
    chk("ablation H5-S off: H5-O formats wrong 0 (not 3) -> H5-S causal", ("0" in (hh.get("text") or "") and "3 个字母" not in (hh.get("text") or "")), hh.get("text"))
    p_ok, p_d = parity("ablate_h5s_off", h5s_off); chk("ablation H5-S off: emulator == host", p_ok, p_d)
    ro = by_tag.get("ablate_route_off", {}); rp = pipe_of(ro); rh = rp.get("h5o") or {}
    chk("ablation H5-R off: no route -> abstain state", rp.get("route") is None and rp.get("state_task") == "abstain", "state=%s" % rp.get("state_json"))
    chk("ablation H5-R off: H5-O does not answer 3", "3" not in (rh.get("text") or ""), rh.get("text"))
    p_ok, p_d = parity("ablate_route_off", ro); chk("ablation H5-R off: emulator == host", p_ok, p_d)
    sd = by_tag.get("ablate_state_drop", {}); sp = pipe_of(sd); sh = sp.get("h5o") or {}; sdt = sh.get("text") or ""
    chk("ablation state_drop: H5-O without [STATE] fails (no correct answer, guard degenerate)", "3 个字母" not in sdt and "strawberry 里有 3" not in sdt and sp.get("guard") == "degenerate_output_detected", "guard=%s text=%r" % (sp.get("guard"), sdt[:90]))
    p_ok, p_d = parity("ablate_state_drop", sd); chk("ablation state_drop: emulator == host", p_ok, p_d)

    # ---------------- UI tests
    ui_checks = []
    if ui:
        t = ui.get("ui_typed", {}).get("typed", {}); ok_t = bool(t.get("done")) and os.path.isfile(os.path.join(SHOTS, "v2_ui_typed_en.png"))
        chk("UI real typing + tap 发送 (Hello H5)", ok_t, t)
        for key, shot in (("ui_prefill_strawberry", "v2_ui_strawberry.png"), ("ui_prefill_arith", "v2_ui_arith.png"), ("ui_prefill_chat", "v2_ui_chat_zh.png")):
            r = ui.get(key, {}).get("prefill", {}); ok_p = bool(r.get("done")) and os.path.isfile(os.path.join(SHOTS, shot))
            res = pulled.get("ui_" + key.replace("ui_prefill_", "") + ".json") if key.startswith("ui_prefill_") else None
            # files were pulled as key + '.json' (e.g. ui_prefill_strawberry.json)
            rp = loadj(os.path.join(PULLED, key + ".json")) or {}
            pp = rp.get("pipeline", {}) if rp else {}
            extra = "route=%s state=%s text=%r" % (pp.get("route"), pp.get("state_task"), ((pp.get("h5o") or {}).get("text") or "")[:60])
            chk("UI prefill+tap 发送: %s" % key, ok_p and bool(pp), extra)
        sc_ui = ui.get("ui_selfcheck", {}); ok_sc = bool(sc_ui.get("done")) and os.path.isfile(os.path.join(SHOTS, "v2_ui_selfcheck.png"))
        sres = loadj(os.path.join(PULLED, "result_ui_selfcheck.json"), {}) or {}
        ssc = sres.get("selfcheck", {}) or {}
        chk("UI selfcheck button", ok_sc and bool(ssc.get("ok")), "%s/%s" % (ssc.get("checks_passed"), ssc.get("checks_total")))
        # compare UI result texts with host reference
        for key, tag in (("ui_prefill_strawberry", "ui_prefill_strawberry"), ("ui_prefill_arith", "ui_prefill_arith"), ("ui_prefill_chat", "ui_prefill_chat")):
            rp = loadj(os.path.join(PULLED, key + ".json"), {}) or {}; pp = rp.get("pipeline", {}) or {}; hh = hosth(tag)
            heq = bool(pp) and ((pp.get("h5o") or {}).get("text") == hh.get("text")) and pp.get("state_json") == hostp(tag).get("state_json") and pp.get("route") == hostp(tag).get("route")
            chk("UI %s: emulator == host" % key, heq, "route=%s state=%s" % (pp.get("route"), pp.get("state_task")))
    passed = sum(1 for c in checks if c["ok"]); total = len(checks)
    summary = {
        "schema": "hydrogen_h5_chat_v2_evidence_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "apk": {"file": os.path.basename(a.apk), "size": apk_size, "sha256": apk_sha},
        "inputs": {"h5_o": {"sha256": sha(a.model), "bytes": os.path.getsize(a.model)}, "h5_s": {"sha256": sha(a.s_bin), "bytes": os.path.getsize(a.s_bin)}, "h5_r": {"sha256": sha(a.r_bin), "bytes": os.path.getsize(a.r_bin)}, "h5_r_itos": {"sha256": sha(a.itos), "bytes": os.path.getsize(a.itos)}},
        "checks": checks, "checks_passed": passed, "checks_total": total, "ok": passed == total,
        "emulator": {"avd": "tesseract_api34", "offline_check": off.strip().splitlines(), "device_info": read(os.path.join(EMU_DIR, "device_info.txt")).strip().splitlines(), "dumpsys_package": read(os.path.join(EMU_DIR, "dumpsys_package.txt")).strip().splitlines()[:14]},
        "autorun": [{k: r.get(k) for k in ("tag", "mode", "prompt", "ablation", "done", "waited_s", "route", "state_task", "state_json", "h5s_count_answer", "h5s_registers", "guard", "fallback", "text")} for r in cases],
        "ui": ui, "host_parity": {tag: {"pipeline": hostp(tag), "h5o_text": hosth(tag).get("text")} for tag in host if tag != "selfcheck"},
        "limitations": [
            "Tested only on Android 14 / API 34 x86_64 emulator (AVD tesseract_api34, offline); real devices, arm64-v8a runtime (packaged but UNRUN) and API 26-33 are UNRUN.",
            "H5-R/H5-S are pure-Java ports validated against PyTorch references (host); on-device results match host Java + host h2cli bit-for-bit for H5-O text and state/route.",
            "H5-M is host-side only and NOT in the APK; no H3 RAG index is bundled and H5-O runs with -no-mem-context. H3 RAG is not used as H5-M.",
            "H5-O v3 is a [STATE] formatter: without [STATE] it is intentionally out-of-distribution and produces degenerate text (state-drop ablation). Chat is H5-O's state-chat head, not a general assistant.",
            "Single-turn; no multi-turn history; CPU only; greedy decoding; no LLM fallback; not a general-purpose assistant; no power/thermal/NPU measurements.",
        ],
    }
    json.dump(summary, open(os.path.join(TR, "emulator_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    # ---------------- deliverable copies
    os.makedirs(DELIVER, exist_ok=True); os.makedirs(os.path.join(DELIVER, "screenshots"), exist_ok=True)
    for fn in os.listdir(SHOTS):
        if fn.endswith(".png"): shutil.copy2(os.path.join(SHOTS, fn), os.path.join(DELIVER, "screenshots", fn))
    json.dump(summary, open(os.path.join(DELIVER, "emulator_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    dst_apk = os.path.join(DELIVER, os.path.basename(a.apk))
    if os.path.abspath(a.apk) != os.path.abspath(dst_apk):
        shutil.copy2(a.apk, dst_apk)
    # SHA256SUMS
    lines = []
    for root, dirs, files in os.walk(DELIVER):
        for fn in sorted(files):
            if fn == "SHA256SUMS": continue
            p = os.path.join(root, fn); lines.append("%s  %s" % (sha(p), os.path.relpath(p, DELIVER)))
    open(os.path.join(DELIVER, "SHA256SUMS"), "w").write("\n".join(sorted(lines)) + "\n")
    print("EVIDENCE ok=%s %s/%s apk_sha=%s" % (passed == total, passed, total, apk_sha[:16]))
    for c in checks:
        if not c["ok"]: print("  FAIL", c["name"], "—", c["detail"][:180])
    sys.exit(0 if passed == total else 1)

if __name__ == "__main__":
    main()
