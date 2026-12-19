#!/usr/bin/env python3
"""Independent static + evidence audit of Hydrogen H1 Android APK (read-only; extracts to verify/out/apk_extract)."""
import hashlib, json, os, re, shutil, subprocess, sys, zipfile
from pathlib import Path

ROOT = Path("/home/ship-2057/dsh-space/tai/hydrogen_h1")
REPO = ROOT.parent
OUT = ROOT / "verify/out"
AND = ROOT / "android"
BT = Path("/home/ship-2057/android-toolchain/sdk/build-tools/34.0.0")
JDK = Path("/home/ship-2057/android-toolchain/jdk17")
SDK = Path("/home/ship-2057/android-toolchain/sdk")
ENV = dict(os.environ)
ENV["JAVA_HOME"] = str(JDK); ENV["PATH"] = f"{JDK}/bin:{BT}:{SDK}/platform-tools:" + ENV.get("PATH", "")
ENV["LC_ALL"] = "C"; ENV["LANG"] = "C"

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, env=ENV, **kw)

def main():
    res = {"issues": [], "warnings": [], "checks": {}}
    apks = sorted((AND / "dist").glob("*.apk")) if (AND / "dist").exists() else []
    if not apks:
        print("NO APK YET"); return 2
    apk = apks[0]
    for a in apks:
        if a.name == "hydrogen-h1-debug.apk": apk = a
    res["apk"] = {"path": str(apk), "name": apk.name, "bytes": apk.stat().st_size, "sha256": sha256(apk), "mtime": apk.stat().st_mtime}
    ex = OUT / "apk_extract"
    if ex.exists(): shutil.rmtree(ex)
    ex.mkdir(parents=True)
    with zipfile.ZipFile(apk) as z:
        names = z.namelist()
        z.extractall(ex)
    res["zip_entries"] = names
    res["zip_has_assets"] = sorted(n for n in names if n.startswith("assets/"))
    res["zip_has_libs"] = sorted(n for n in names if n.startswith("lib/"))
    # aapt badging
    r = run([str(BT / "aapt"), "dump", "badging", str(apk)])
    b = r.stdout
    res["aapt_badging_head"] = "\n".join(b.splitlines()[:12])
    def grab(pat):
        m = re.search(pat, b)
        return m.group(1) if m else None
    res["package"] = grab(r"package: name='([^']+)'")
    res["versionCode"] = grab(r"versionCode='([^']+)'")
    res["versionName"] = grab(r"versionName='([^']+)'")
    res["sdkVersion"] = grab(r"sdkVersion:'([^']+)'")
    res["targetSdkVersion"] = grab(r"targetSdkVersion:'([^']+)'")
    res["label"] = grab(r"application-label:'([^']+)'")
    res["uses_permission_in_badging"] = re.findall(r"uses-permission: name='([^']+)'", b)
    res["uses_permission_sdk23"] = re.findall(r"uses-permission-sdk-23: name='([^']+)'", b)
    if res["uses_permission_in_badging"] or res["uses_permission_sdk23"]:
        res["issues"].append(f"permissions declared: {res['uses_permission_in_badging']} {res['uses_permission_sdk23']}")
    if res["package"] != "org.hydrogen.h1": res["issues"].append(f"package {res['package']}")
    # aapt permissions
    r = run([str(BT / "aapt"), "dump", "permissions", str(apk)])
    res["aapt_permissions"] = r.stdout.strip()
    if "uses-permission" in r.stdout or "permission." in r.stdout:
        res["issues"].append("aapt dump permissions not empty: " + r.stdout[:300])
    # xmltree
    r = run([str(BT / "aapt"), "dump", "xmltree", str(apk), "AndroidManifest.xml"])
    xt = r.stdout
    res["manifest_xmltree"] = xt
    res["manifest_has_uses_permission"] = ("uses-permission" in xt)
    res["manifest_has_internet"] = ("INTERNET" in xt or "android.permission" in xt)
    if res["manifest_has_uses_permission"] or res["manifest_has_internet"]:
        res["issues"].append("manifest xmltree mentions permission/INTERNET")
    for pat in ("extractNativeLibs", "debuggable", "package", "versionName"):
        res[f"xmltree_{pat}"] = (pat in xt)
    # apksigner
    r = run([str(BT / "apksigner"), "verify", "--verbose", "--print-certs", str(apk)])
    res["apksigner"] = {"rc": r.returncode, "stdout": r.stdout, "stderr": r.stderr}
    if r.returncode != 0: res["issues"].append("apksigner verify failed")
    certs = re.findall(r"Signer #1 certificate SHA-256 digest: ([0-9a-f]+)", r.stdout)
    res["signer_sha256"] = certs
    res["apksigner_schemes"] = {k: bool(re.search(r"Verified using " + k + r" scheme \(.*?\): true", r.stdout)) for k in ("v1", "v2", "v3")}
    res["signer_dn"] = (re.search(r"Signer #1 certificate DN: (.+)", r.stdout) or [None, None])[1]
    if not (res["apksigner_schemes"]["v2"] or res["apksigner_schemes"]["v3"]): res["warnings"].append("no v2/v3 signature")
    # cert vs keystore
    ks = AND / "keys/debug.keystore"
    if ks.exists():
        r = run([str(JDK / "bin/keytool"), "-list", "-v", "-keystore", str(ks), "-storepass", "android"])
        res["keystore_sha256"] = re.findall(r"SHA256: ([0-9A-F:]+)", r.stdout)
        res["keystore_dn"] = re.findall(r"Owner: (.+)", r.stdout)[:2]
        res["keystore_rc"] = r.returncode
        ks_cert = [x.replace(":", "").lower() for x in res["keystore_sha256"]]
        if certs and ks_cert and certs[0] not in ks_cert:
            res["warnings"].append(f"APK signer {certs[0]} not matching keystore certs {ks_cert}")
        if "CN=Hydrogen H1 Debug" not in (res["keystore_dn"][0] if res["keystore_dn"] else "") and "Debug" not in " ".join(res["keystore_dn"]):
            res["warnings"].append(f"debug keystore DN: {res['keystore_dn']}")
    # assets vs models
    assets = {}
    for n in names:
        if n.startswith("assets/"):
            p = ex / n
            assets[n] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    res["assets"] = assets
    res["asset_model_match"] = {}
    for n, info in assets.items():
        base = os.path.basename(n)
        cands = [ROOT / "infer_go/models" / base, AND / "app/assets" / n[len("assets/"):]]
        found = None
        for c in cands:
            if c.exists():
                found = {"path": str(c), "sha256": sha256(c), "bytes": c.stat().st_size}
                break
        res["asset_model_match"][base] = {"apk_sha": info["sha256"], "apk_bytes": info["bytes"], "repo": found,
                                          "match": bool(found and found["sha256"] == info["sha256"])}
        if not found or not res["asset_model_match"][base]["match"]:
            res["issues"].append(f"asset {base} not byte-identical to repo model")
    # manifest.json consistency
    mf = None
    for n in names:
        if n.endswith("assets/models/manifest.json") or n == "assets/models/manifest.json":
            mf = json.loads((ex / n).read_text())
    res["apk_assets_manifest"] = mf
    if mf:
        for m in mf.get("models", []):
            base = m.get("file")
            a = res["asset_model_match"].get(base)
            if not a or a["apk_sha"] != m.get("file_sha256") or a["apk_bytes"] != m.get("bytes"):
                res["issues"].append(f"assets manifest entry {base} mismatch: {m.get('file_sha256')} vs {a and a['apk_sha']}")
            # compare to infer_go models hash
            for model_file in (ROOT / "infer_go/models").glob("*.h1m"):
                if model_file.name == base and sha256(model_file) != m.get("file_sha256"):
                    res["issues"].append(f"infer_go/models/{base} != apk assets manifest sha")
    # libs
    libs = {}
    for n in names:
        if n.startswith("lib/"):
            p = ex / n
            libs[n] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    res["libs"] = libs
    res["lib_matches"] = {}
    for n, info in libs.items():
        arch = n.split("/")[1]
        cands = []
        base = os.path.basename(n)
        for d in (ROOT / "infer_go/bin", ROOT / "infer_go", AND / "app/jniLibs", AND / "build/native", AND / "build/apk/apkroot/lib"):
            if not d.exists(): continue
            for pat in (f"*android*{arch}*", f"*{arch}*", f"*android*{arch.split('-')[0]}*", f"*{arch.split('-')[0]}*", base, f"*{arch}*/{base}"):
                for c in d.glob(pat):
                    if c.is_file(): cands.append(c)
                for c in d.glob(f"*/{base}"):
                    if c.is_file(): cands.append(c)
        uniq = {}
        for c in cands: uniq[str(c)] = sha256(c)
        match = [k for k, v in uniq.items() if v == info["sha256"]]
        res["lib_matches"][n] = {"sha256": info["sha256"], "bytes": info["bytes"], "candidates": uniq, "matches": match}
        if not match: res["warnings"].append(f"no byte-identical host/CLI build found for {n}")
    # readelf
    res["readelf"] = {}
    for n in libs:
        p = ex / n
        r = run(["readelf", "-h", "-l", "-d", str(p)])
        txt = r.stdout
        res["readelf"][n] = {
            "elf_type": (re.search(r"Type:\s+(\S+)", txt) or [None, None])[1],
            "machine": (re.search(r"Machine:\s+(.+)", txt) or [None, None])[1],
            "interpreter": (re.findall(r"Requesting program interpreter: ([^\]]+)", txt) or [None])[0],
            "needed": re.findall(r"NEEDED.*?\[(.*?)\]", txt),
            "pie": "DYN" in txt,
            "has_glibc": ("libc.so.6" in txt),
            "path": n,
        }
        key = n.split("/")[1]
        if key == "x86_64":
            if res["readelf"][n]["machine"] and "X86-64" not in res["readelf"][n]["machine"]: res["issues"].append(f"{n} machine {res['readelf'][n]['machine']}")
        if key == "arm64-v8a":
            if res["readelf"][n]["machine"] and "AArch64" not in res["readelf"][n]["machine"]: res["issues"].append(f"{n} machine {res['readelf'][n]['machine']}")
        if res["readelf"][n]["has_glibc"]: res["issues"].append(f"{n} links glibc")
    # strings for network-ish tokens in dex/libs
    net_hits = {}
    targets = [ex / "classes.dex"] + [ex / n for n in libs]
    pats = [b"http://", b"https://", b"INTERNET", b"HttpURLConnection", b"java.net.", b"okhttp", b"Net/http", b"net/http", b"ConnectivityManager"]
    for p in targets:
        if not p.exists(): continue
        data = p.read_bytes()
        net_hits[p.name] = {pat.decode(): data.count(pat) for pat in pats if data.count(pat)}
    res["net_string_hits"] = net_hits
    # dex classes for network APIs
    dexdump = shutil.which("dexdump") or str(BT / "dexdump")
    if os.path.exists(dexdump):
        r = run([dexdump, "-d", str(ex / "classes.dex")])
        refs = set(re.findall(r"L([A-Za-z0-9_/$]+);", r.stdout)) if r.stdout else set()
        net_refs = sorted(x for x in refs if re.search(r"java/net|javax/net|okhttp|HttpURLConnection|URLConnection|ConnectivityManager|Socket|InetAddress|android/net/(wifi|Network|Connectivity)|android/net/nsd", x, re.I))
        res["dex_net_refs"] = net_refs; res["dex_has_network_api"] = bool(net_refs)
        if net_refs: res["issues"].append(f"dex references network APIs: {net_refs[:10]}")
    else:
        res["observations"] = res.get("observations", []) + ["dexdump unavailable; dex method-ref scan UNRUN"]
    gomod = ROOT / "infer_go/go.mod"
    if gomod.exists():
        r = subprocess.run(["go", "list", "-deps", "./cmd/h1cli"], cwd=str(ROOT / "infer_go"), capture_output=True, text=True, env=ENV)
        deps = [x for x in r.stdout.splitlines() if x.strip()]
        netdeps = [x for x in deps if x == "net" or x.startswith("net/")]
        res["go_deps"] = {"rc": r.returncode, "n": len(deps), "net_deps": netdeps}
        if netdeps: res["issues"].append(f"Go CLI imports net packages: {netdeps}")
    # zipalign
    r = run([str(BT / "zipalign"), "-c", "-v", "4", str(apk)])
    res["zipalign_ok"] = (r.returncode == 0)
    if r.returncode != 0: res["issues"].append("zipalign check failed")
    # old APKs untouched (from pre snapshot)
    res["old_apks"] = []
    for pat in ("tesseract_img/text_cond/android/dist/*.apk", "tesseract_img/text_cond/android_alias/dist/*.apk", "tesseract_img/android/dist/*.apk"):
        for p in sorted(REPO.glob(pat)):
            res["old_apks"].append({"path": str(p), "sha256": sha256(p), "bytes": p.stat().st_size})
    # evidence
    ev = {"logs": sorted(p.name for p in (AND / "logs").glob("*")) if (AND / "logs").exists() else [],
          "test_results": sorted(p.name for p in (AND / "test_results").glob("*")) if (AND / "test_results").exists() else [],
          "screenshots": sorted(p.name for p in (AND / "screenshots").glob("*")) if (AND / "screenshots").exists() else []}
    res["evidence_files"] = ev
    res["screenshot_info"] = []
    for p in sorted((AND / "screenshots").glob("*.png")):
        try:
            from PIL import Image
            im = Image.open(p)
            res["screenshot_info"].append({"name": p.name, "bytes": p.stat().st_size, "sha256": sha256(p), "size": im.size, "mode": im.mode})
        except Exception as e:
            res["issues"].append(f"bad screenshot {p.name}: {e}")
    # old screenshots hashes to detect reuse
    old_sh = set()
    for p in (REPO / "tesseract_img").glob("**/screenshots*/*.png"):
        try: old_sh.add(sha256(p))
        except Exception: pass
    res["screenshots_reused_from_old"] = [s["name"] for s in res["screenshot_info"] if s["sha256"] in old_sh]
    # summary.json
    for cand in [AND / "test_results/summary.json", AND / "test_results/latest/summary.json"]:
        if cand.exists():
            res["emulator_summary"] = json.loads(cand.read_text())
    # logs grep
    for cand in [AND / "logs/emulator_test_final.log", AND / "logs/final_verification.txt"]:
        if cand.exists():
            txt = cand.read_text(errors="replace")
            res.setdefault("evidence_logs", {})[cand.name] = {"bytes": len(txt), "tail": txt[-1500:],
                "pass_lines": re.findall(r"PASS[=: ]+\\d+", txt)[:5], "fail_lines": re.findall(r"FAIL[=: ]+\\d+", txt)[:5]}
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "apk_audit.json", "w") as f: json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("apk", "package", "versionCode", "versionName", "sdkVersion", "targetSdkVersion", "label",
                                           "uses_permission_in_badging", "uses_permission_sdk23", "aapt_permissions", "manifest_has_uses_permission",
                                           "manifest_has_internet", "signer_sha256", "apksigner_schemes", "zipalign_ok", "assets", "libs",
                                           "lib_matches", "readelf", "net_string_hits", "screenshot_info", "screenshots_reused_from_old", "issues", "warnings")},
                     indent=1, ensure_ascii=False))
    return 0 if not res["issues"] else 1

if __name__ == "__main__":
    sys.exit(main())
