#!/usr/bin/env python3
"""Aggregate H5-Chat narrow-preview evidence: APK checks, no-chat/abstain policy, traps, domain cases, ablations,
UI tests, host parity. Every gate reject must be state=abstain with NO H5-S and NO H5-O call and local '不知道' text."""
import argparse, hashlib, json, os, shutil, sys, zipfile
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ANDROID_DIR = os.path.dirname(HERE)
H5_DIR = os.path.dirname(ANDROID_DIR)
TR = os.path.join(ANDROID_DIR, "test_results")
EMU_DIR = os.path.join(TR, "emulator"); PULLED = os.path.join(TR, "pulled")
SHOTS = os.path.join(TR, "screenshots"); HOST_DIR = os.path.join(TR, "host")
DELIVER = os.path.join(H5_DIR, "apk_v2")
LOGS = os.path.join(ANDROID_DIR, "logs")
ABSTAIN_TAGS = ["trap_str_m", "trap_digit_count", "trap_capability", "trap_code", "ood_hello", "ood_tired", "ood_sad", "ood_identity", "ood_joke", "ood_en"]
DOMAIN_TAGS = ["strawberry", "strawberry_en", "count_mississippi", "arith_r0_zh", "arith_en", "arith_zh_k2", "register_en", "trap_stob"]
OOD_LOCAL = "我不知道"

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
    checks = []
    def chk(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)[:500]})
        return bool(ok)
    def pipe_of(rec):
        if not rec: return {}
        if rec.get("pipeline"): return rec["pipeline"]
        return {}
    def hostp(tag): return (host.get(tag) or {}).get("pipeline", {}) or {}
    def hosth(tag): return (host.get(tag) or {}).get("h5o")
    def text_of(rec): return pipe_of(rec).get("final_text") or ""
    def parity(tag, rec):
        p = pipe_of(rec); hp = hostp(tag); hh = hosth(tag)
        if not p or not hp: return False, "missing pipeline/host"
        eq = (p.get("route") == hp.get("route") and p.get("state_json") == hp.get("state_json")
              and p.get("src_ids") == hp.get("src_ids") and p.get("route_tokens") == hp.get("route_tokens")
              and p.get("state_task") == hp.get("state_task") and bool(p.get("h5s_ran")) == bool(hp.get("h5s_ran"))
              and bool(p.get("h5o_called")) == bool(hp.get("h5o_called")) and (p.get("final_text") or "") == (hp.get("final_text") or ""))
        if p.get("h5o_called"):
            heq = ((p.get("h5o") or {}).get("text") == (hh or {}).get("text")) and ((p.get("h5o") or {}).get("n_generated") == (hh or {}).get("n_generated"))
        else:
            heq = (p.get("h5o") is None and hh is None)
        return (eq and heq), "route/state/tokens/flags equal=%s h5o equal=%s" % (eq, heq)

    apk_sha = sha(a.apk); apk_size = os.path.getsize(a.apk)
    badging = read(os.path.join(LOGS, "aapt_badging.txt")); perms = read(os.path.join(LOGS, "aapt_permissions.txt")); xm = read(os.path.join(LOGS, "manifest_xmltree.txt")); contents = read(os.path.join(LOGS, "apk_contents.txt"))
    chk("apk package org.hydrogen.h5", "package: name='org.hydrogen.h5'" in badging)
    chk("apk versionName 0.5-narrow-preview / versionCode 3", "versionName='0.5-narrow-preview'" in badging and "versionCode='3'" in badging)
    chk("apk label H5-Chat narrow-preview", "application-label:'H5-Chat narrow-preview'" in badging)
    chk("apk minSdk 26 / targetSdk 34", "sdkVersion:'26'" in badging and "targetSdkVersion:'34'" in badging)
    chk("apk zero permissions", "uses-permission" not in perms and "uses-permission" not in xm)
    chk("apk no INTERNET", "android.permission.INTERNET" not in xm)
    chk("apk bundles H5-S, H5-R, itos, H5-O", all(x in contents for x in ["assets/models/h5_s_v2.bin", "assets/models/h5_r_v2.bin", "assets/models/h5_r_itos.txt", "assets/models/h5_o.h2m"]))
    chk("apk has NO H3 RAG / H5-M index", not any(x in contents.lower() for x in ["h2mi", "h5m_baseline", "rag_raw"]))
    chk("apk has no H3-Lite/H4/H1 assets", not any(x in contents.lower() for x in ["tinyllm", "h3_lite", "h3-lite", "libh1cli", "h1_128"]))
    z = zipfile.ZipFile(a.apk)
    pairs = [("assets/models/h5_o.h2m", a.model), ("assets/models/h5_s_v2.bin", a.s_bin), ("assets/models/h5_r_v2.bin", a.r_bin), ("assets/models/h5_r_itos.txt", a.itos)]
    okp = all(hashlib.sha256(z.read(arc)).hexdigest() == sha(fn) for arc, fn in pairs)
    chk("apk asset bytes == inputs", okp, {arc: sha(fn)[:16] for arc, fn in pairs})
    rt = read(os.path.join(EMU_DIR, "runtime_hashes.txt")); off = read(os.path.join(EMU_DIR, "offline_check.txt"))
    chk("emulator offline (airplane, no default network)", "airplane_mode_on=1" in off and "Network is unreachable" in off)
    chk("device libh2cli sha == APK lib sha", ("device_native_lib=" in rt and "host_apk_lib_sha256=" in rt and rt.split("device_native_lib=")[1].split()[0] == rt.split("host_apk_lib_sha256=")[1].split()[0]), rt.replace("\n", " ")[:160])
    lg = read(os.path.join(EMU_DIR, "logcat.txt"))
    chk("logcat no FATAL/AndroidRuntime crash", ("FATAL EXCEPTION" not in lg and "AndroidRuntime: FATAL" not in lg))
    # ---------------- policy: no chat state; H5-O only accepted [STATE]; gate rejects = abstain + no H5-S/H5-O + local unknown
    allp = [pipe_of(by_tag.get(t, {})) for t in DOMAIN_TAGS + ABSTAIN_TAGS + ["ablate_h5s_off", "ablate_route_off"]]
    chk("no case ever produced state=chat", all(p.get("state_task") != "chat" for p in allp))
    just_calls = [p for p in allp if p.get("h5o_called")]
    chk("H5-O called only with accepted count_char/register/arith [STATE]",
        all(p.get("state_task") in ("count_char", "arith", "register") and any(('"task":"%s"' % p.get("state_task")) in (p.get("state_json") or "") for _ in [0]) for p in just_calls) and all((p.get("h5o_question") or "") != "" for p in just_calls) and all(not p.get("h5o_called") for p in allp if p.get("state_task") == "abstain"),
        "h5o_calls=%d states=%s" % (len(just_calls), sorted(set(p.get("state_task") for p in just_calls))))
    chk("gate rejects: state=abstain, H5-S not run, H5-O not called, local '我不知道', no h5o object",
        all(pipe_of(by_tag.get(t, {})).get("state_task") == "abstain" and pipe_of(by_tag.get(t, {})).get("h5s_ran") is False and pipe_of(by_tag.get(t, {})).get("h5o_called") is False and pipe_of(by_tag.get(t, {})).get("h5o") is None and OOD_LOCAL in (pipe_of(by_tag.get(t, {})).get("final_text") or "") and '"task":"abstain"' in (pipe_of(by_tag.get(t, {})).get("state_json") or "") for t in ABSTAIN_TAGS),
        ABSTAIN_TAGS)
    # ---------------- selfcheck
    sc = by_tag.get("selfcheck", {})
    chk("emulator selfcheck ok (8/8)", bool(sc.get("ok")) and sc.get("checks_passed") == sc.get("checks_total") and sc.get("checks_total") == 8, "%s/%s" % (sc.get("checks_passed"), sc.get("checks_total")))
    # ---------------- domain cases
    sb = by_tag.get("strawberry", {}); sbp = pipe_of(sb); sbh = sbp.get("h5o") or {}
    chk("strawberry: H5-R route count_char|strawberry|r", sbp.get("route") == "count_char|strawberry|r", sbp.get("route"))
    chk("strawberry: H5-S computes 3 (truth 3, verified)", sbp.get("h5s_count_answer") == 3 and sbp.get("h5s_count_truth") == 3 and sbp.get("h5s_ran") is True, "answer=%s truth=%s" % (sbp.get("h5s_count_answer"), sbp.get("h5s_count_truth")))
    chk("strawberry: state count_char answer 3 -> H5-O called, text has 3", sbp.get("state_task") == "count_char" and '"answer":3' in (sbp.get("state_json") or "") and sbp.get("h5o_called") is True and "3" in (sbh.get("text") or ""), sbh.get("text"))
    p_ok, p_d = parity("strawberry", sb); chk("strawberry: emulator == host", p_ok, p_d)
    sbe = by_tag.get("strawberry_en", {}); sbep = pipe_of(sbe); sbeh = sbep.get("h5o") or {}
    chk("strawberry_en: count_char|strawberry|r, H5-S=3, H5-O has 3", sbep.get("route") == "count_char|strawberry|r" and sbep.get("h5s_count_answer") == 3 and "3" in (sbeh.get("text") or ""), "%s / %s / %s" % (sbep.get("route"), sbep.get("h5s_count_answer"), sbeh.get("text")))
    p_ok, p_d = parity("strawberry_en", sbe); chk("strawberry_en: emulator == host", p_ok, p_d)
    ms = by_tag.get("count_mississippi", {}); msp = pipe_of(ms); msh = msp.get("h5o") or {}
    chk("mississippi: count_char|mississippi|s, H5-S=4, H5-O has 4", msp.get("route") == "count_char|mississippi|s" and msp.get("h5s_count_answer") == 4 and "4" in (msh.get("text") or ""), "%s / %s / %s" % (msp.get("route"), msp.get("h5s_count_answer"), msh.get("text")))
    p_ok, p_d = parity("count_mississippi", ms); chk("mississippi: emulator == host", p_ok, p_d)
    ar2 = by_tag.get("arith_r0_zh", {}); ar2p = pipe_of(ar2); ar2h = ar2p.get("h5o") or {}
    chk("arith R0=3+4: H5-S r0=7, H5-O text has 7, original question used", ar2p.get("state_task") == "arith" and (ar2p.get("h5s_registers") or [None])[0] == 7 and "7" in (ar2h.get("text") or "") and ar2p.get("h5o_question") == ar2p.get("prompt"), "regs=%s text=%r" % (ar2p.get("h5s_registers"), ar2h.get("text")))
    p_ok, p_d = parity("arith_r0_zh", ar2); chk("arith R0=3+4: emulator == host", p_ok, p_d)
    are = by_tag.get("arith_en", {}); arep = pipe_of(are); areh = arep.get("h5o") or {}
    chk("arith EN 7+5: register route, H5-S r0=12, H5-O text has 12", (arep.get("route") or "").startswith("register|") and (arep.get("h5s_registers") or [None])[0] == 12 and "12" in (areh.get("text") or ""), "%s / %s / %s" % (arep.get("route"), arep.get("h5s_registers"), areh.get("text")))
    p_ok, p_d = parity("arith_en", are); chk("arith EN 7+5: emulator == host", p_ok, p_d)
    az = by_tag.get("arith_zh_k2", {}); azp = pipe_of(az); azh = azp.get("h5o") or {}
    chk("arith zh 7+5 (in-dist): route init=[0]*8 program=[set,0,7;add,0,5], regs [12,0..], H5-O text has 12, original Q", azp.get("route") == "register|init=0,0,0,0,0,0,0,0|program=[0,0,7;1,0,5]" and azp.get("h5s_registers") == [12, 0, 0, 0, 0, 0, 0, 0] and "12" in (azh.get("text") or "") and azp.get("h5o_question") == azp.get("prompt"), "route=%s regs=%s text=%r" % (azp.get("route"), azp.get("h5s_registers"), azh.get("text")))
    p_ok, p_d = parity("arith_zh_k2", az); chk("arith zh 7+5: emulator == host", p_ok, p_d)
    re = by_tag.get("register_en", {}); rep = pipe_of(re); reh = rep.get("h5o") or {}
    chk("register EN K=4: H5-S registers [11,12,8,9,9,7,11,0], H5-O text has 11", rep.get("h5s_registers") == [11, 12, 8, 9, 9, 7, 11, 0] and rep.get("h5s_registers") == rep.get("h5s_truth_registers") and "11" in (reh.get("text") or ""), "regs=%s text=%r" % (rep.get("h5s_registers"), reh.get("text")))
    p_ok, p_d = parity("register_en", re); chk("register EN K=4: emulator == host", p_ok, p_d)
    ts = by_tag.get("trap_stob", {}); tsp = pipe_of(ts); tsh = tsp.get("h5o") or {}
    chk("trap stobrrrrrrr有几个r: count_char|stobrrrrrrr|r -> H5-S count=7 (truth 7) -> H5-O text has 7 (not '不知道')",
        tsp.get("route") == "count_char|stobrrrrrrr|r" and tsp.get("h5s_count_answer") == 7 and tsp.get("h5s_count_truth") == 7 and tsp.get("state_task") == "count_char" and OOD_LOCAL not in (tsp.get("final_text") or "") and "7" in (tsh.get("text") or ""), "route=%s count=%s text=%r" % (tsp.get("route"), tsp.get("h5s_count_answer"), tsh.get("text")))
    p_ok, p_d = parity("trap_stob", ts); chk("trap stobrrrrrrr有几个r: emulator == host", p_ok, p_d)
    # ---------------- individual abstain traps (explicit)
    for tag, expect_reason in (("trap_str_m", "route_text_not_whole_word_in_prompt"), ("trap_digit_count", "digit_count_unsupported"), ("trap_capability", "not_arithmetic_or_register_prompt"), ("trap_code", "not_arithmetic_or_register_prompt")):
        c = by_tag.get(tag, {}); p = pipe_of(c)
        chk("trap %s: abstain + reason %s + no H5-S/H5-O + local '我不知道'" % (tag, expect_reason),
            p.get("state_task") == "abstain" and p.get("abstain_reason") == expect_reason and p.get("h5s_ran") is False and p.get("h5o_called") is False and p.get("h5o") is None and OOD_LOCAL in (p.get("final_text") or ""),
            "route=%s reason=%s text=%r" % (p.get("route"), p.get("abstain_reason"), (p.get("final_text") or "")[:42]))
        p_ok, p_d = parity(tag, c); chk("trap %s: emulator == host" % tag, p_ok, p_d)
    for tag in ["ood_hello", "ood_tired", "ood_sad", "ood_identity", "ood_joke", "ood_en"]:
        c = by_tag.get(tag, {}); p = pipe_of(c)
        chk("old chat prompt %s now abstains (no H5-S/H5-O, local '我不知道')" % tag,
            p.get("state_task") == "abstain" and p.get("h5s_ran") is False and p.get("h5o_called") is False and p.get("h5o") is None and OOD_LOCAL in (p.get("final_text") or ""),
            "route=%s gate=%s text=%r" % (p.get("route"), (p.get("gate") or "")[:60], (p.get("final_text") or "")[:36]))
        p_ok, p_d = parity(tag, c); chk("old chat prompt %s: emulator == host (abstain)" % tag, p_ok, p_d)
    # ---------------- ablations
    h5s_off = by_tag.get("ablate_h5s_off", {}); hp = pipe_of(h5s_off); hh = hp.get("h5o") or {}
    chk("ablation H5-S off: same route, state_zero answer 0 != 3", hp.get("route") == "count_char|strawberry|r" and hp.get("h5s_count_answer") == 0, "route=%s answer=%s" % (hp.get("route"), hp.get("h5s_count_answer")))
    chk("ablation H5-S off: H5-O formats wrong 0 (not 3) -> H5-S causal", hp.get("h5o_called") is True and "0" in (hh.get("text") or "") and "3 个字母" not in (hh.get("text") or ""), hh.get("text"))
    p_ok, p_d = parity("ablate_h5s_off", h5s_off); chk("ablation H5-S off: emulator == host", p_ok, p_d)
    ro = by_tag.get("ablate_route_off", {}); rp = pipe_of(ro)
    chk("ablation H5-R off: no route -> abstain, H5-S/H5-O not run, local '我不知道'", rp.get("route") is None and rp.get("state_task") == "abstain" and rp.get("h5s_ran") is False and rp.get("h5o_called") is False and OOD_LOCAL in (rp.get("final_text") or ""), "state=%s reason=%s" % (rp.get("state_json"), rp.get("abstain_reason")))
    p_ok, p_d = parity("ablate_route_off", ro); chk("ablation H5-R off: emulator == host", p_ok, p_d)
    # ---------------- UI tests
    def uip(key):
        r = loadj(os.path.join(PULLED, key + ".json"), {}) or {}
        return r.get("pipeline", {}) or {}
    def ui_parity(key, host_key=None):
        p = uip(key); hp = hostp(host_key or key); hh = hosth(host_key or key)
        if not p or not hp: return False, "missing ui/host"
        eq = (p.get("route") == hp.get("route") and p.get("state_json") == hp.get("state_json") and p.get("state_task") == hp.get("state_task")
              and bool(p.get("h5s_ran")) == bool(hp.get("h5s_ran")) and bool(p.get("h5o_called")) == bool(hp.get("h5o_called")) and (p.get("final_text") or "") == (hp.get("final_text") or ""))
        if p.get("h5o_called"):
            heq = ((p.get("h5o") or {}).get("text") == (hh or {}).get("text"))
        else:
            heq = (p.get("h5o") is None and hh is None)
        return (eq and heq), "route/state/flags equal=%s h5o equal=%s" % (eq, heq)
    if ui:
        t = ui.get("ui_typed", {}).get("typed", {}); tp = uip("ui_typed_en")
        chk("UI real typing 'Hello H5' + tap 发送 -> abstain local '我不知道', no H5-O", bool(t.get("done")) and tp.get("state_task") == "abstain" and tp.get("h5o_called") is False and OOD_LOCAL in (tp.get("final_text") or "") and os.path.isfile(os.path.join(SHOTS, "narrow_ui_typed_en.png")), "state=%s text=%r" % (tp.get("state_task"), (tp.get("final_text") or "")[:40]))
        p_ok, p_d = ui_parity("ui_typed_en", "ui_typed"); chk("UI typed: emulator == host", p_ok, p_d)
        sp = uip("ui_prefill_strawberry"); r = ui.get("ui_prefill_strawberry", {}).get("prefill", {})
        chk("UI prefill+tap 发送 strawberry -> count 3, H5-O text has 3", bool(r.get("done")) and sp.get("state_task") == "count_char" and sp.get("h5s_count_answer") == 3 and "3" in ((sp.get("h5o") or {}).get("text") or "") and os.path.isfile(os.path.join(SHOTS, "narrow_ui_strawberry.png")), "text=%r" % ((sp.get("h5o") or {}).get("text")))
        p_ok, p_d = ui_parity("ui_prefill_strawberry"); chk("UI strawberry: emulator == host", p_ok, p_d)
        ap = uip("ui_prefill_arith"); r = ui.get("ui_prefill_arith", {}).get("prefill", {})
        chk("UI prefill+tap 发送 arith R0=7+5 -> r0=12, H5-O text has 12", bool(r.get("done")) and ap.get("state_task") == "arith" and (ap.get("h5s_registers") or [None])[0] == 12 and "12" in ((ap.get("h5o") or {}).get("text") or "") and os.path.isfile(os.path.join(SHOTS, "narrow_ui_arith.png")), "text=%r" % ((ap.get("h5o") or {}).get("text")))
        p_ok, p_d = ui_parity("ui_prefill_arith"); chk("UI arith: emulator == host", p_ok, p_d)
        op = uip("ui_prefill_ood"); r = ui.get("ui_prefill_ood", {}).get("prefill", {})
        chk("UI prefill+tap 发送 '你好' -> abstain local '我不知道', no H5-O", bool(r.get("done")) and op.get("state_task") == "abstain" and op.get("h5o_called") is False and OOD_LOCAL in (op.get("final_text") or "") and os.path.isfile(os.path.join(SHOTS, "narrow_ui_ood.png")), "text=%r" % ((op.get("final_text") or "")[:40]))
        p_ok, p_d = ui_parity("ui_prefill_ood"); chk("UI ood: emulator == host", p_ok, p_d)
        trp = uip("ui_prefill_trap"); r = ui.get("ui_prefill_trap", {}).get("prefill", {})
        chk("UI prefill+tap 发送 '1+13有几个数字' -> abstain (digit count unsupported), local '我不知道', no H5-O", bool(r.get("done")) and trp.get("state_task") == "abstain" and trp.get("h5o_called") is False and OOD_LOCAL in (trp.get("final_text") or "") and os.path.isfile(os.path.join(SHOTS, "narrow_ui_trap.png")), "reason=%s text=%r" % (trp.get("abstain_reason"), (trp.get("final_text") or "")[:36]))
        p_ok, p_d = ui_parity("ui_prefill_trap"); chk("UI trap: emulator == host", p_ok, p_d)
        sc_ui = ui.get("ui_selfcheck", {}); ok_sc = bool(sc_ui.get("done")) and os.path.isfile(os.path.join(SHOTS, "narrow_ui_selfcheck.png"))
        sres = loadj(os.path.join(PULLED, "result_ui_selfcheck.json"), {}) or {}
        ssc = sres.get("selfcheck", {}) or {}
        chk("UI selfcheck button -> 8/8", ok_sc and bool(ssc.get("ok")) and ssc.get("checks_passed") == ssc.get("checks_total") == 8, "%s/%s" % (ssc.get("checks_passed"), ssc.get("checks_total")))
        chk("home screenshot exists", os.path.isfile(os.path.join(SHOTS, "narrow_ui_home.png")))
    passed = sum(1 for c in checks if c["ok"]); total = len(checks)
    summary = {
        "schema": "hydrogen_h5_chat_narrow_preview_evidence_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "app": "H5-Chat narrow-preview",
        "policy": "narrow-preview: only character counting and mod-16 register/arithmetic. Route gate reject / out-of-domain / H5-S unverified -> state=abstain, H5-S and H5-O are NOT run, local '我不知道' safe text. No free-chat path, no chat state, no code model, no LLM fallback. H5-O receives only accepted count_char/register/arith [STATE].",
        "apk": {"file": os.path.basename(a.apk), "size": apk_size, "sha256": apk_sha},
        "inputs": {"h5_o": {"sha256": sha(a.model), "bytes": os.path.getsize(a.model)}, "h5_s": {"sha256": sha(a.s_bin), "bytes": os.path.getsize(a.s_bin)}, "h5_r": {"sha256": sha(a.r_bin), "bytes": os.path.getsize(a.r_bin)}, "h5_r_itos": {"sha256": sha(a.itos), "bytes": os.path.getsize(a.itos)}},
        "checks": checks, "checks_passed": passed, "checks_total": total, "ok": passed == total,
        "emulator": {"avd": "tesseract_api34", "offline_check": off.strip().splitlines(), "device_info": read(os.path.join(EMU_DIR, "device_info.txt")).strip().splitlines(), "dumpsys_package": read(os.path.join(EMU_DIR, "dumpsys_package.txt")).strip().splitlines()[:14]},
        "autorun": [{k: r.get(k) for k in ("tag", "mode", "prompt", "ablation", "done", "waited_s", "route", "state_task", "state_json", "gate", "abstain_reason", "h5s_ran", "h5o_called", "h5s_count_answer", "h5s_count_truth", "h5s_registers", "guard", "fallback", "final_text", "text")} for r in cases],
        "ui": ui,
        "host_parity": {tag: {"pipeline": hostp(tag), "h5o": hosth(tag)} for tag in host if tag != "selfcheck"},
        "limitations": [
            "Tested only on Android 14 / API 34 x86_64 emulator (AVD tesseract_api34, offline); real devices, arm64-v8a runtime (packaged, UNRUN) and API 26-33 are UNRUN.",
            "This is a narrow task preview: character counting + mod-16 register/arithmetic only. It is NOT a general chat assistant; there is no chat path, no code model, no RAG, no LLM fallback, no INTERNET.",
            "Gate rejects / out-of-domain / unverified H5-S states are answered locally with '我不知道' (H5-S and H5-O are not called). The 6 old chat prompts and the screenshot traps (strrrrrrrrrrrrr有几个m, 1+13有几个数字, 展示你的能力, 编写GO语言微服务) now abstain; stobrrrrrrr有几个r is computed as 7.",
            "Digit counting is unsupported by H5-R/H5-S and is explicitly rejected by the gate (digit target or digit cue -> digit_count_unsupported).",
            "H5-R mis-copies some repeated-character strings (e.g. strrrrrrrrrrrrr -> trrrrrrrrrrrrr); the whole-word gate rejects such routes instead of letting H5-O verbalize an ungrounded/truncated subject.",
            "H5-S is seed 20261219 full 10.24M (3-seed best); H5-R primary final augmented 4096-step; H5-O v3.2 only formats accepted [STATE] and is never called for chat/abstain.",
            "59/59-style evidence is builder self-test, not an independent blind benchmark; 3-seed H5-S numbers are same-generator synthetic evaluation.",
            "H5-O for unknown-but-valid count text (trap_stob) omits the subject in text (' 里有 7 个字母 r。'); the count 7 is correct and state JSON carries the text. Single-turn, CPU only, greedy decoding.",
        ],
    }
    json.dump(summary, open(os.path.join(TR, "emulator_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    os.makedirs(DELIVER, exist_ok=True); os.makedirs(os.path.join(DELIVER, "screenshots"), exist_ok=True)
    for fn in os.listdir(SHOTS):
        if fn.endswith(".png"): shutil.copy2(os.path.join(SHOTS, fn), os.path.join(DELIVER, "screenshots", fn))
    json.dump(summary, open(os.path.join(DELIVER, "emulator_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    dst_apk = os.path.join(DELIVER, os.path.basename(a.apk))
    if os.path.abspath(a.apk) != os.path.abspath(dst_apk):
        shutil.copy2(a.apk, dst_apk)
    print("EVIDENCE ok=%s %s/%s apk_sha=%s" % (passed == total, passed, total, apk_sha[:16]))
    for c in checks:
        if not c["ok"]: print("  FAIL", c["name"], "—", c["detail"][:200])
    sys.exit(0 if passed == total else 1)

if __name__ == "__main__":
    main()
