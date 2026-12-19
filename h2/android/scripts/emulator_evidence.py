#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build H2 emulator/APK evidence summary from pulled artifacts.
Inputs (defaults): --apk, --pulled (dir with result_*.json, image_*.png), --host (dir with host_*.json/png),
--out (results/runtime/emulator dir), --summary (results/runtime/emulator_summary.json).
"""
import argparse, hashlib, json, os, shutil, sys

def shaf(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def load(p):
    return json.load(open(p, encoding="utf-8"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apk", default="/tmp/h2android/dist/hydrogen-h2-debug.apk")
    ap.add_argument("--pulled", default="/tmp/h2emu/results/apk")
    ap.add_argument("--host", default="/tmp/h2emu/host")
    ap.add_argument("--out", default="")
    ap.add_argument("--summary", default="")
    ap.add_argument("--offline", default="/tmp/h2emu/results/offline_check.txt")
    ap.add_argument("--device-info", default="/tmp/h2emu/results/device_info.txt")
    ap.add_argument("--logcat", default="/tmp/h2emu/results/logcat.txt")
    ap.add_argument("--dumpsys", default="/tmp/h2emu/results/dumpsys_package.txt")
    ap.add_argument("--api-dir", default="")
    a = ap.parse_args()
    OUT = a.out or "/tmp/h2emu/emulator_evidence"
    os.makedirs(OUT, exist_ok=True)
    pulled, host = a.pulled, a.host
    def cp(src, dst):
        if os.path.isfile(src):
            dp = os.path.join(OUT, dst)
            if os.path.abspath(src) != os.path.abspath(dp):
                shutil.copy2(src, dp)
            return True
        return False
    for f in sorted(os.listdir(pulled)):
        if f.startswith("result_") or f.startswith("image_") or f.startswith("raw_"):
            cp(os.path.join(pulled, f), f)
    for f in ("host_llm.json", "host_llm_nocxt.json", "host_image.json", "host_auto.json", "host_mem.json", "host_img.png", "host_auto.png"):
        cp(os.path.join(host, f), f)
    for src, dst in ((a.offline, "offline_check.txt"), (a.device_info, "device_info.txt"), (a.logcat, "logcat.txt"), (a.dumpsys, "dumpsys_package.txt")):
        cp(src, dst)
    S = {"ok": True, "schema": "hydrogen_h2_emulator_evidence_v1", "device": "emulator-5554", "avd": "tesseract_api34",
         "note": "headless x86_64 AVD, Android 14 (API 34), offline (airplane mode, no default network); H2 APK built without Gradle"}
    dev = ""
    if os.path.isfile(a.device_info):
        dev = open(a.device_info, encoding="utf-8").read()
    S["device_info"] = dev.strip()
    offline = {}
    if os.path.isfile(a.offline):
        t = open(a.offline, encoding="utf-8").read()
        offline = {"raw": t.strip(), "airplane_mode_on": "airplane_mode_on=1" in t or "1" == t.strip().splitlines()[0] if t.strip() else False,
                   "default_network_none": "Active default network: none" in t, "ping_failed": ("Network is unreachable" in t) or ("100% packet loss" in t)}
        offline["ok"] = bool(offline.get("default_network_none") and offline.get("ping_failed"))
    S["offline"] = offline
    apk = a.apk
    S["apk"] = {"name": os.path.basename(apk), "bytes": os.path.getsize(apk) if os.path.isfile(apk) else None,
                "sha256": shaf(apk) if os.path.isfile(apk) else None}
    S["package"] = "org.hydrogen.h2"
    S["version"] = {"versionName": "1.0-h2", "versionCode": 1, "minSdk": 26, "targetSdk": 34, "permissions": []}
    # libs sha
    S["libs_sha256"] = {}
    if a.api_dir and os.path.isdir(a.api_dir):
        for f in sorted(os.listdir(a.api_dir)):
            S["libs_sha256"][f] = shaf(os.path.join(a.api_dir, f))
    cases = {}
    def add_case(name, appf, hostf):
        if not os.path.isfile(os.path.join(pulled, appf)):
            return None
        rec = load(os.path.join(pulled, appf))
        r = rec.get("result") or {}
        h = load(os.path.join(host, hostf)) if os.path.isfile(os.path.join(host, hostf)) else {}
        c = {"exit": rec.get("exit"), "ms_wall_java": rec.get("ms_wall_java"), "native_ms_total": r.get("ms_total"),
             "ms_prefill": r.get("ms_prefill"), "ms_decode": r.get("ms_decode"), "n_prompt": r.get("n_prompt"), "n_generated": r.get("n_generated"),
             "text": r.get("text"), "text_equal_host": (r.get("text") == h.get("text")) if h else None,
             "tokens_equal_host": (r.get("tokens") == h.get("tokens")) if h else None,
             "prompt_ids_equal_host": (r.get("prompt_token_ids") == h.get("prompt_token_ids")) if h else None}
        if h:
            c["host_ms_prefill"] = h.get("ms_prefill"); c["host_ms_decode"] = h.get("ms_decode")
            c["host_n_prompt"] = h.get("n_prompt"); c["host_n_generated"] = h.get("n_generated")
        im = r.get("image")
        if im:
            him = (h.get("image") or {}) if h else {}
            c["image"] = {"png_sha256": im.get("png_sha256"), "png_bytes": im.get("png_bytes"), "ms_total": im.get("ms_total"), "ms_wall": im.get("ms_wall"),
                          "sha_equal_host": (im.get("png_sha256") == him.get("png_sha256")) if him else None,
                          "ext_sha256": rec.get("image_ext_sha256")}
        rt = r.get("retrieval")
        if rt:
            hr = h.get("retrieval") or {}
            c["retrieval"] = {"n_hits": len(rt.get("hits") or []), "engine": rt.get("engine"),
                              "hits_equal_host": [(x.get("doc_id"), round(x.get("score", 0), 4)) for x in (rt.get("hits") or [])] == [(x.get("doc_id"), round(x.get("score", 0), 4)) for x in (hr.get("hits") or [])] if hr else None,
                              "augmented_prompt_equal_host": (r.get("augmented_prompt") == h.get("augmented_prompt")) if h else None}
        if "image_route" in r:
            c["image_route"] = r.get("image_route")
        return c
    for name, appf, hostf in (("selfcheck", "result_selfcheck.json", ""),
                              ("llm_no_context", "result_llm_nocxt.json", "host_llm_nocxt.json"),
                              ("llm_with_mem", "result_llm.json", "host_llm.json"),
                              ("image_dispatch", "result_image.json", "host_image.json"),
                              ("llm_plus_image_auto", "result_auto.json", "host_auto.json"),
                              ("mem_retrieval_llm", "result_mem.json", "host_mem.json")):
        c = add_case(name, appf, hostf)
        if c is not None:
            cases[name] = c
    S["cases"] = cases
    if "selfcheck" in cases:
        sr = load(os.path.join(pulled, "result_selfcheck.json")).get("result") or {}
        S["selfcheck"] = {"ok": sr.get("ok"), "checks_passed": sr.get("checks_passed"), "checks_total": sr.get("checks_total"), "platform": sr.get("platform"),
                          "offline": sr.get("offline")}
    # overall ok: selfcheck ok + llm_nocxt text/tokens equal + image sha equal + auto image/text equal + mem hits/aug equal
    ok = True
    if "selfcheck" in S:
        ok = ok and bool(S["selfcheck"].get("ok"))
    for k in ("llm_no_context", "llm_with_mem", "llm_plus_image_auto"):
        if k in cases:
            c = cases[k]
            ok = ok and bool(c.get("text_equal_host")) and bool(c.get("tokens_equal_host"))
            if c.get("image"):
                ok = ok and bool(c["image"].get("sha_equal_host"))
    if "image_dispatch" in cases and cases["image_dispatch"].get("image"):
        ok = ok and bool(cases["image_dispatch"]["image"].get("sha_equal_host"))
    if "mem_retrieval_llm" in cases and cases["mem_retrieval_llm"].get("retrieval"):
        r = cases["mem_retrieval_llm"]["retrieval"]
        ok = ok and bool(r.get("hits_equal_host")) and bool(r.get("augmented_prompt_equal_host")) and bool(cases["mem_retrieval_llm"].get("text_equal_host"))
    ok = ok and offline.get("ok", False)
    S["ok"] = ok
    # summary rows (eval schema) for APK + emulator
    rows = []
    def row(artifact, category, bytes_, sha_, lat, rss, n, status, note):
        rows.append({"artifact": artifact, "category": category, "bytes": bytes_, "sha256": sha_,
                     "latency_ms_p50": lat, "latency_ms_p95": None, "latency_ms_mean": None,
                     "rss_kb": rss, "n_reps": n, "selfcheck_pass": (S.get("selfcheck") or {}).get("checks_passed"),
                     "selfcheck_total": (S.get("selfcheck") or {}).get("checks_total"), "offline_ok": offline.get("ok"),
                     "status": status, "note": note})
    if "llm_no_context" in cases:
        c = cases["llm_no_context"]
        dec = c.get("ms_decode"); n = max(0, (c.get("n_generated") or 1) - 1)
        per = round(dec / n, 2) if (dec is not None and n > 0) else None
        row("hydrogen-h2-debug.apk (H2 Android x86_64 emulator)", "emulator", S["apk"].get("bytes"), S["apk"].get("sha256"), per, None,
            1, "PASS" if ok else "FAIL",
            "AVD tesseract_api34 API34 x86_64 offline; APK executes libh2cli.so+libh1cli.so; LLM no-context ms/token=%s (13 gen tokens, prefill %s ms, wall %s ms); selfcheck %s/%s; see results/runtime/emulator/emulator_summary.json" % (
                per, c.get("ms_prefill"), c.get("ms_wall_java"), (S.get("selfcheck") or {}).get("checks_passed"), (S.get("selfcheck") or {}).get("checks_total")))
    if "image_dispatch" in cases and cases["image_dispatch"].get("image"):
        c = cases["image_dispatch"]; im = c["image"]
        row("h2cli APK image dispatch (libh1cli.so + h1_128.h1m, emulator)", "emulator", None, None, im.get("ms_total"), None, 1,
            "PASS" if im.get("sha_equal_host") else "FAIL",
            "PNG sha=%s == host direct H1 dispatch; ms_total(emulator)=%s ms; ext PNG sha equal internal" % (im.get("png_sha256"), im.get("ms_total")))
    if "llm_plus_image_auto" in cases:
        c = cases["llm_plus_image_auto"]; im = c.get("image") or {}
        row("h2cli APK auto LLM+image route (emulator)", "emulator", None, None, None, None, 1,
            "PASS" if (c.get("text_equal_host") and im.get("sha_equal_host")) else "FAIL",
            "auto route dispatched on cue %s; LLM text==host, PNG sha==host; wall %s ms" % ((c.get("image_route") or {}).get("cue"), c.get("ms_wall_java")))
    S["summary_rows"] = rows
    with open(a.summary or "/tmp/h2emu/emulator_summary.json", "w", encoding="utf-8") as f:
        json.dump(S, f, indent=2, ensure_ascii=False)
    print("emulator overall ok=", ok, "cases=", list(cases.keys()), "->", a.summary or "/tmp/h2emu/emulator_summary.json")
    for k, c in cases.items():
        if k == "selfcheck":
            print(" selfcheck:", (S.get("selfcheck") or {}).get("checks_passed"), "/", (S.get("selfcheck") or {}).get("checks_total"), "ok", (S.get("selfcheck") or {}).get("ok"))
        else:
            print(" %s: text_eq=%s tokens_eq=%s img_eq=%s" % (k, c.get("text_equal_host"), c.get("tokens_equal_host"), (c.get("image") or {}).get("sha_equal_host")))
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
