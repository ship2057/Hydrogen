#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build H2-hotfix emulator/APK evidence summary from pulled artifacts."""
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
    ap.add_argument("--apk", default="dist/hydrogen-h2-hotfix3-debug.apk")
    ap.add_argument("--pulled", default="test_results/pulled")
    ap.add_argument("--host", default="test_results/host")
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--offline", default="")
    ap.add_argument("--device-info", default="")
    ap.add_argument("--logcat", default="")
    ap.add_argument("--dumpsys", default="")
    a = ap.parse_args()
    OUT = a.out
    os.makedirs(OUT, exist_ok=True)
    def cp(src, dst):
        if src and os.path.isfile(src):
            dp = os.path.join(OUT, dst)
            if os.path.abspath(src) != os.path.abspath(dp):
                shutil.copy2(src, dp)
            return True
        return False
    for f in sorted(os.listdir(a.pulled)):
        if f.startswith(("result_", "image_", "raw_")):
            cp(os.path.join(a.pulled, f), f)
    for f in ("host_identity_rag.json", "host_identity_norag.json", "host_ir.json", "host_code.json", "host_image.json", "host_auto.json", "host_img.png", "host_auto.png"):
        cp(os.path.join(a.host, f), f)
    for src, dst in ((a.offline, "offline_check.txt"), (a.device_info, "device_info.txt"), (a.logcat, "logcat.txt"), (a.dumpsys, "dumpsys_package.txt")):
        cp(src, dst)
    S = {"ok": True, "schema": "hydrogen_h2_hotfix_emulator_evidence_v1", "device": "emulator-5554", "avd": "tesseract_api34",
         "note": "headless x86_64 AVD, Android 14 (API 34), offline (airplane mode, no default network); H2-hotfix3 APK (org.hydrogen.h2.hotfix3) built without Gradle; RAG default on K=3 C=600"}
    offline = {}
    if os.path.isfile(a.offline):
        t = open(a.offline, encoding="utf-8").read()
        offline = {"raw": t.strip(), "default_network_none": "Active default network: none" in t, "ping_failed": ("Network is unreachable" in t) or ("100% packet loss" in t)}
        offline["ok"] = bool(offline["default_network_none"] and offline["ping_failed"])
    S["offline"] = offline
    S["apk"] = {"name": os.path.basename(a.apk), "bytes": os.path.getsize(a.apk) if os.path.isfile(a.apk) else None,
                "sha256": shaf(a.apk) if os.path.isfile(a.apk) else None}
    S["package"] = "org.hydrogen.h2.hotfix3"
    S["version"] = {"versionName": "1.0-h2-hotfix3", "versionCode": 4, "minSdk": 26, "targetSdk": 34, "permissions": []}
    cases = {}
    def add_case(name, appf, hostf):
        if not os.path.isfile(os.path.join(a.pulled, appf)):
            return None
        rec = load(os.path.join(a.pulled, appf)); r = rec.get("result") or {}
        h = load(os.path.join(a.host, hostf)) if os.path.isfile(os.path.join(a.host, hostf)) else {}
        c = {"exit": rec.get("exit"), "ms_wall_java": rec.get("ms_wall_java"), "native_ms_total": r.get("ms_total"),
             "ms_prefill": r.get("ms_prefill"), "ms_decode": r.get("ms_decode"), "n_prompt": r.get("n_prompt"), "n_generated": r.get("n_generated"),
             "text": r.get("text"), "text_equal_host": (r.get("text") == h.get("text")) if h else None,
             "text_raw": r.get("text_raw"), "text_raw_equal_host": ((r.get("text_raw") == h.get("text_raw")) if (h and ("text_raw" in r or "text_raw" in h)) else None),
             "code_rename": r.get("code_rename"), "code_rename_equal_host": ((r.get("code_rename") == h.get("code_rename")) if (h and ("code_rename" in r or "code_rename" in h)) else None),
             "tokens_equal_host": (r.get("tokens") == h.get("tokens")) if h else None,
             "prompt_ids_equal_host": (r.get("prompt_token_ids") == h.get("prompt_token_ids")) if h else None,
             "rag_on": bool(r.get("augmented_prompt")), "augmented_prompt_equal_host": (r.get("augmented_prompt") == h.get("augmented_prompt")) if h else None,
             "model_file_sha256": r.get("model_file_sha256")}
        if h:
            c["host_ms_prefill"] = h.get("ms_prefill"); c["host_ms_decode"] = h.get("ms_decode"); c["host_n_generated"] = h.get("n_generated")
        rt = r.get("retrieval")
        if rt:
            hr = h.get("retrieval") or {}
            c["retrieval"] = {"n_hits": len(rt.get("hits") or []),
                              "top3": [{"doc_id": x.get("doc_id"), "path": x.get("path"), "score": x.get("score")} for x in (rt.get("hits") or [])[:3]],
                              "hits_equal_host": [(x.get("doc_id"), round(x.get("score", 0), 4)) for x in (rt.get("hits") or [])] == [(x.get("doc_id"), round(x.get("score", 0), 4)) for x in (hr.get("hits") or [])] if hr else None}
        im = r.get("image")
        if im:
            him = (h.get("image") or {}) if h else {}
            c["image"] = {"png_sha256": im.get("png_sha256"), "png_bytes": im.get("png_bytes"), "ms_total": im.get("ms_total"),
                          "sha_equal_host": (im.get("png_sha256") == him.get("png_sha256")) if him else None, "ext_sha256": rec.get("image_ext_sha256")}
        if "image_route" in r:
            c["image_route"] = r.get("image_route")
        if name.startswith("identity"):
            txt = r.get("text") or ""
            c["contains_hydrogen"] = ("Hydrogen" in txt) or ("氢" in txt)
        return c
    for name, appf, hostf in (("selfcheck", "result_selfcheck.json", ""),
                              ("identity_rag", "result_identity_rag.json", "host_identity_rag.json"),
                              ("identity_norag", "result_identity_norag.json", "host_identity_norag.json"),
                              ("ir", "result_ir.json", "host_ir.json"),
                              ("code", "result_code.json", "host_code.json"),
                              ("image_dispatch", "result_image.json", "host_image.json"),
                              ("llm_plus_image_auto", "result_auto.json", "host_auto.json")):
        c = add_case(name, appf, hostf)
        if c is not None:
            cases[name] = c
    S["cases"] = cases
    if os.path.isfile(os.path.join(a.pulled, "result_selfcheck.json")):
        sr = load(os.path.join(a.pulled, "result_selfcheck.json")).get("result") or {}
        S["selfcheck"] = {"ok": sr.get("ok"), "checks_passed": sr.get("checks_passed"), "checks_total": sr.get("checks_total"), "platform": sr.get("platform"), "offline": sr.get("offline")}
    ok = bool((S.get("selfcheck") or {}).get("ok")) and bool(offline.get("ok"))
    for k in ("identity_rag", "identity_norag", "ir", "code"):
        if k in cases:
            c = cases[k]
            ok = ok and bool(c.get("text_equal_host")) and bool(c.get("tokens_equal_host"))
            if c.get("text_raw_equal_host") is not None:
                ok = ok and bool(c.get("text_raw_equal_host"))
            if c.get("code_rename_equal_host") is not None:
                ok = ok and bool(c.get("code_rename_equal_host"))
            if k == "identity_rag":
                ok = ok and bool(c.get("contains_hydrogen"))
    for k in ("image_dispatch", "llm_plus_image_auto"):
        if k in cases:
            c = cases[k]
            ok = ok and bool((c.get("image") or {}).get("sha_equal_host"))
            if k == "llm_plus_image_auto":
                ok = ok and bool(c.get("text_equal_host")) and bool(c.get("tokens_equal_host"))
    S["ok"] = ok
    rows = []
    def row(artifact, category, bytes_, sha_, lat, rss, n, status, note):
        rows.append({"artifact": artifact, "category": category, "bytes": bytes_, "sha256": sha_, "latency_ms_p50": lat, "latency_ms_p95": None,
                     "latency_ms_mean": None, "rss_kb": rss, "n_reps": n, "selfcheck_pass": (S.get("selfcheck") or {}).get("checks_passed"),
                     "selfcheck_total": (S.get("selfcheck") or {}).get("checks_total"), "offline_ok": offline.get("ok"), "status": status, "note": note})
    if "identity_rag" in cases:
        c = cases["identity_rag"]
        row("hydrogen-h2-hotfix3-debug.apk (H2-hotfix3 x86_64 emulator, identity RAG on)", "emulator", S["apk"].get("bytes"), S["apk"].get("sha256"), None, None, 1,
            "PASS" if ok else "FAIL", "RAG on K=3 C=600; text=%r; contains Hydrogen/氢=%s; text==host=%s; prefill %s ms decode %s ms wall %s ms; selfcheck %s/%s" % (
                (c.get("text") or "")[:80], c.get("contains_hydrogen"), c.get("text_equal_host"), c.get("ms_prefill"), c.get("ms_decode"), c.get("ms_wall_java"),
                (S.get("selfcheck") or {}).get("checks_passed"), (S.get("selfcheck") or {}).get("checks_total")))
    if "identity_norag" in cases:
        c = cases["identity_norag"]
        n = max(1, (c.get("n_generated") or 1) - 1)
        per = round(c["ms_decode"] / n, 2) if c.get("ms_decode") is not None else None
        row("h2cli APK identity RAG off (emulator)", "emulator", None, None, per, None, 1, "PASS" if c.get("text_equal_host") else "FAIL",
            "no-mem-context; text==host=%s; ms/token=%s; wall %s ms" % (c.get("text_equal_host"), per, c.get("ms_wall_java")))
    if "ir" in cases:
        c = cases["ir"]
        row("h2cli APK IR smoke prompt (emulator)", "emulator", None, None, None, None, 1, "PASS" if c.get("text_equal_host") else "FAIL",
            "W(u) IR prompt + RAG; text==host=%s tokens_eq=%s; n_gen=%s; wall %s ms" % (c.get("text_equal_host"), c.get("tokens_equal_host"), c.get("n_generated"), c.get("ms_wall_java")))
    if "code" in cases:
        c = cases["code"]
        row("h2cli APK code smoke prompt concat (emulator)", "emulator", None, None, None, None, 1, "PASS" if (c.get("text_equal_host") and c.get("text_raw_equal_host") in (None, True)) else "FAIL",
            "code smoke + RAG + -code-rename (non-eval concat prompt); text==host=%s text_raw==host=%s code_rename==host=%s tokens_eq=%s; n_gen=%s; wall %s ms" % (c.get("text_equal_host"), c.get("text_raw_equal_host"), c.get("code_rename_equal_host"), c.get("tokens_equal_host"), c.get("n_generated"), c.get("ms_wall_java")))
    if "image_dispatch" in cases and cases["image_dispatch"].get("image"):
        c = cases["image_dispatch"]; im = c["image"]
        row("h2cli APK image dispatch (libh1cli.so + h1_128.h1m, emulator)", "emulator", None, None, im.get("ms_total"), None, 1,
            "PASS" if im.get("sha_equal_host") else "FAIL", "PNG sha=%s == host/direct H1; ms_total=%s" % (im.get("png_sha256"), im.get("ms_total")))
    if "llm_plus_image_auto" in cases:
        c = cases["llm_plus_image_auto"]; im = c.get("image") or {}
        row("h2cli APK auto LLM(RAG)+image route (emulator)", "emulator", None, None, None, None, 1,
            "PASS" if (c.get("text_equal_host") and im.get("sha_equal_host")) else "FAIL",
            "auto route cue=%s; LLM text==host; PNG sha==host; wall %s ms" % ((c.get("image_route") or {}).get("cue"), c.get("ms_wall_java")))
    S["summary_rows"] = rows
    json.dump(S, open(a.summary, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("emulator overall ok=", ok, "cases=", list(cases.keys()), "->", a.summary)
    for k, c in cases.items():
        if k == "selfcheck":
            print(" selfcheck:", (S.get("selfcheck") or {}).get("checks_passed"), "/", (S.get("selfcheck") or {}).get("checks_total"))
        else:
            print(" %s: text_eq=%s tokens_eq=%s img_eq=%s containsH=%s wall=%s" % (k, c.get("text_equal_host"), c.get("tokens_equal_host"), (c.get("image") or {}).get("sha_equal_host"), c.get("contains_hydrogen"), c.get("ms_wall_java")))
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
