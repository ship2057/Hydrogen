#!/usr/bin/env python3
"""H2-hotfixed verifier: audit runtime/APK/arm64 evidence vs actual artifacts (hashes, zero-perm,
embedded assets, parity/bench/identity rows, Orange Pi logs); independent host checks; prerequisites for
my own Orange Pi replication."""
import argparse, csv, hashlib, json, os, re, subprocess, sys, time
from pathlib import Path
ROOT = Path("/ship-ai/Hydrogen/h2-hotfixed3"); OUT = ROOT / "verify/out"; OUT.mkdir(parents=True, exist_ok=True)
def sha(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""): h.update(b)
    return h.hexdigest()
def jl(p):
    out = []
    try:
        for l in open(p, encoding="utf-8", errors="replace"):
            l = l.strip()
            if l:
                try: out.append(json.loads(l))
                except Exception: pass
    except Exception: pass
    return out
def run(cmd, timeout=60, cwd=None):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd); return {"rc": r.returncode, "out": r.stdout[-4000:], "err": r.stderr[-1500:]}
    except Exception as e: return {"rc": None, "out": "", "err": str(e)}
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT / "runtime_arm64_verify_hf3.json"))
    args = ap.parse_args()
    res = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "issues": [], "warnings": [], "observations": []}
    # ---------- binaries ----------
    bins = {}
    for p in sorted((ROOT / "infer/bin").glob("*")) if (ROOT / "infer/bin").is_dir() else []:
        if p.is_file():
            f = run(["file", str(p)])
            bins[str(p.relative_to(ROOT))] = {"bytes": p.stat().st_size, "sha256": sha(p), "file": f["out"].strip()[:200]}
    res["binaries"] = bins
    # go deps / source
    deps = run(["go", "list", "-deps", "./..."], cwd=str(ROOT / "infer"))
    net = [l for l in deps["out"].splitlines() if l == "net" or l.startswith("net/")]
    res["infer_go_deps"] = {"rc": deps["rc"], "n": len(deps["out"].splitlines()), "net_deps": net, "err": deps["err"][-200:]}
    if net: res["issues"].append(f"infer go deps include net: {net}")
    src_net = []
    for p in (ROOT / "infer").rglob("*.go"):
        if "h2_base" in str(p): continue
        t = p.read_text(errors="ignore")
        if re.search(r'^\s*(?:import\s+)?"net(?:/[a-z0-9_]+)?"\s*$|^\s*"net(?:/[a-z0-9_]+)?"\s*$|net\.(?:Dial|Listen|Get|Post)\b', t, re.M): src_net.append(str(p.relative_to(ROOT)))
    res["infer_source_net_imports"] = src_net
    if src_net: res["issues"].append(f"infer Go source imports net: {src_net}")
    # models + index
    models = {}
    for n in ("tinyllm_hotfix3_base.h2m", "tinyllm_hotfix3_hc.h2m", "tinyllm_hotfix3_hc_rand.h2m", "tinyllm_hotfix3_nomem.h2m", "tinyllm_hotfix2_hc_rand.h2m"):
        p = ROOT / "models" / n
        if p.exists(): models[n] = {"bytes": p.stat().st_size, "sha256": sha(p)}
    res["models"] = models
    idxs = {}
    for p in sorted((ROOT / "memory/index").glob("*.h2mi")):
        idxs[p.name] = {"bytes": p.stat().st_size, "sha256": sha(p)}
    res["indexes"] = idxs
    # ---------- APK ----------
    apk = {}
    apks = sorted((ROOT / "android/dist").glob("*hotfix3*.apk")) or sorted((ROOT / "android/dist").glob("*.apk")) if (ROOT / "android/dist").is_dir() else []
    if apks:
        p = apks[0]; apk = {"name": p.name, "bytes": p.stat().st_size, "sha256": sha(p)}
        logs = ROOT / "android/logs"
        for fn in ("aapt_permissions.txt", "aapt_badging.txt", "apksigner_verify.txt", "zipalign_verify.txt", "apk_contents.txt", "manifest_xmltree.txt"):
            lp = logs / fn
            if lp.exists(): apk[fn] = lp.read_text(errors="replace")[:6000]
        perms = apk.get("aapt_permissions.txt", "")
        apk["permissions_lines"] = [l for l in perms.splitlines() if l.strip()]
        apk["zero_permissions"] = all(l.startswith("package:") for l in apk["permissions_lines"]) and "uses-permission" not in apk.get("manifest_xmltree.txt", "")
        if not apk["zero_permissions"]: res["issues"].append(f"APK permissions not zero: {apk['permissions_lines'][:4]}")
        if "INTERNET" in apk.get("manifest_xmltree.txt", "") or "INTERNET" in perms: res["issues"].append("APK manifest mentions INTERNET")
        # embedded assets
        cont = apk.get("apk_contents.txt", "")
        emb = {}
        for m in re.finditer(r"^\s*(\d+)\s+\S+\s+\S+\s+(assets/\S+)", cont, re.M):
            emb[m.group(2)] = int(m.group(1))
        apk["embedded_assets"] = emb
        # compare embedded sizes to expected shipped files
        exp = {}
        for _p in sorted((ROOT/"models").glob("tinyllm_hotfix*.h2m")): exp["assets/models/"+_p.name]=_p
        exp["assets/models/h1_128.h1m"]=ROOT/"h2_base/models/h1_128.h1m"
        for _p in sorted((ROOT/"memory/index").glob("h2_hotfixed3_rag_*.h2mi")): exp["assets/memory/"+_p.name]=_p
        apk["asset_size_checks"] = {k: {"apk": emb.get(k), "disk": (v.stat().st_size if v.exists() else None)} for k, v in exp.items() if emb.get(k) is not None or v.exists()}
        for k, v in apk["asset_size_checks"].items():
            if v["apk"] is not None and v["disk"] is not None and v["apk"] != v["disk"]: res["issues"].append(f"APK embedded {k} size {v['apk']} != disk {v['disk']}")
        # apksigner / zipalign
        apk["signature_ok"] = "Verifies" in apk.get("apksigner_verify.txt", "")
        apk["zipalign_ok"] = "Verification succesful" in apk.get("zipalign_verify.txt", "") or "Verification successful" in apk.get("zipalign_verify.txt", "")
        if not apk["signature_ok"]: res["issues"].append("APK apksigner verify not OK")
        if apk.get("apk_contents.txt") is None: res["warnings"].append("apk_contents.txt missing")
        # embedded hashes via unzip -p
        emb_sha = {}
        for k in list(apk.get("embedded_assets", {}).keys()):
            if k.startswith(("assets/models/", "assets/memory/", "lib/")):
                rr = run(["unzip", "-p", str(p), k], timeout=60)
                try:
                    h = hashlib.sha256(rr["out"].encode("latin1", "ignore")).hexdigest() if False else None
                except Exception: h = None
        # use unzip to temp files for sha (binary safe)
        import zipfile
        emb_sha = {}
        try:
            zf = zipfile.ZipFile(p)
            for zi in zf.infolist():
                if zi.filename.startswith(("assets/models/", "assets/memory/", "lib/")):
                    data = zf.read(zi.filename)
                    emb_sha[zi.filename] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        except Exception as e:
            res["warnings"].append(f"zip read failed: {e}")
        apk["embedded_hashes"] = emb_sha
        # check embedded h2m/rag/h1 against disk
        disk_map = {}
        for _p in sorted((ROOT/"models").glob("tinyllm_hotfix*.h2m")): disk_map["assets/models/"+_p.name]=_p
        disk_map["assets/models/h1_128.h1m"]=ROOT/"h2_base/models/h1_128.h1m"
        for _p in sorted((ROOT/"memory/index").glob("h2_hotfixed3_rag_*.h2mi")): disk_map["assets/memory/"+_p.name]=_p
        apk["embedded_vs_disk"] = {}
        for k, pth in disk_map.items():
            if k in emb_sha and pth.exists():
                ok = emb_sha[k]["sha256"] == sha(pth); apk["embedded_vs_disk"][k] = {"ok": ok, "apk_sha": emb_sha[k]["sha256"][:16], "disk_sha": sha(pth)[:16]}
                if not ok: res["issues"].append(f"APK embedded {k} hash != disk")
    res["apk"] = apk
    # ---------- emulator ----------
    em = ROOT / "results/runtime/emulator_summary.json"
    if em.exists():
        d = json.load(open(em))
        res["emulator"] = {"apk": d.get("apk"), "version": d.get("version"), "offline": d.get("offline"), "selfcheck": {k: (d.get("selfcheck") or {}).get(k) for k in ("ok", "checks_passed", "checks_total", "platform")},
                           "cases": {k: {kk: v.get(kk) for kk in ("exit", "text_equal_host", "tokens_equal_host", "prompt_ids_equal_host")} for k, v in (d.get("cases") or {}).items()},
                           "image_equal": {k: (v.get("image") or {}).get("sha_equal_host") for k, v in (d.get("cases") or {}).items() if isinstance(v.get("image"), dict)}}
        if apk and d.get("apk", {}).get("sha256") != apk.get("sha256"): res["issues"].append(f"emulator_summary APK sha {d.get('apk',{}).get('sha256','')[:16]} != actual {apk.get('sha256','')[:16]}")
        sc = res["emulator"]["selfcheck"]
        if sc.get("ok") is not True: res["issues"].append(f"emulator selfcheck not ok: {sc}")
        for k, v in res["emulator"]["cases"].items():
            if v.get("exit") != 0: res["issues"].append(f"emulator case {k} exit {v.get('exit')}")
            for kk in ("text_equal_host", "tokens_equal_host", "prompt_ids_equal_host"):
                if v.get(kk) is not True: res["warnings"].append(f"emulator case {k} {kk}={v.get(kk)}")
        for k, v in res["emulator"]["image_equal"].items():
            if v is not True: res["warnings"].append(f"emulator case {k} image sha_equal_host={v}")
        if not (d.get("offline") or {}).get("ok"): res["issues"].append("emulator offline evidence not ok")
    else: res["warnings"].append("emulator_summary.json missing")
    # ---------- results/runtime ----------
    rrt = ROOT / "results/runtime"
    rt = {}
    for p in sorted(rrt.rglob("*")) if rrt.is_dir() else []:
        if p.is_file() and p.stat().st_size < 5 * 1024 * 1024: rt[str(p.relative_to(ROOT))] = {"bytes": p.stat().st_size, "sha256": sha(p)}
    res["results_runtime_files"] = rt
    # parity summary
    ps = rrt / "parity_summary.csv"
    if ps.exists():
        prows = list(csv.DictReader(open(ps)))
        res["parity"] = [{k: r.get(k) for k in ("model", "variant", "file_sha256", "argmax_match_pct", "prompt_ids_exact_pct", "gen_exact_pct", "max_abs_logit_diff", "status")} for r in prows]
        for r in prows:
            if r.get("status") != "PASS": res["issues"].append(f"parity row not PASS: {r.get('model')} {r.get('status')}")
            msha = models.get(r.get("model", ""), {}).get("sha256")
            if msha and r.get("file_sha256") and r["file_sha256"] != msha: res["issues"].append(f"parity model sha mismatch {r.get('model')}")
    # runtime summary rows: model/bin/APK sha match
    rs = rrt / "runtime_summary.csv"
    if rs.exists():
        rows = list(csv.DictReader(open(rs)))
        res["runtime_summary_rows"] = len(rows)
        chk = []
        for r in rows:
            sh = (r.get("sha256") or "").strip(); art = (r.get("artifact") or "").strip()
            match = None
            if sh and len(sh) >= 16:
                for cand in list(models.values()) + list(idxs.values()) + list(bins.values()):
                    if cand.get("sha256") == sh: match = True
                if apk and sh == apk.get("sha256"): match = True
                if match is None:
                    # maybe h1cli or h1 model or apk archive; report unmatched for inspection
                    chk.append({"artifact": art, "sha256": sh[:16], "matched_known_current": False, "status": r.get("status")})
        res["runtime_summary_sha_unmatched"] = chk
        for c in chk:
            if c["artifact"].startswith(("h2cli", "tinyllm", "h2_hotfix", "hydrogen-h2")) and c["status"] == "PASS":
                res["issues"].append(f"runtime_summary {c['artifact']} sha {c['sha256']} not matching current artifact")
        res["runtime_summary_status"] = {r.get("artifact"): r.get("status") for r in rows}
    else: res["warnings"].append("results/runtime/runtime_summary.csv missing")
    # ---------- results/arm64 ----------
    ra = ROOT / "results/arm64"
    arm = {"files": {}, "device": None, "rows": None, "notes": []}
    if ra.is_dir():
        for p in sorted(ra.rglob("*")):
            if p.is_file() and p.stat().st_size < 20 * 1024 * 1024:
                arm["files"][str(p.relative_to(ROOT))] = {"bytes": p.stat().st_size, "sha256": sha(p)}
        for fn in ("device_info.json", "device_info.txt", "README.md"):
            fp = ra / fn
            if fp.exists(): arm[fn] = fp.read_text(errors="replace")[:4000]
        for csvn in ("runtime_summary.csv", "arm64_summary.csv", "latency_rss.csv", "latency.csv"):
            fp = ra / csvn
            if fp.exists():
                rr = list(csv.DictReader(open(fp)))
                arm["rows"] = arm.get("rows") or {}
                arm["rows"][csvn] = {"n": len(rr), "sample": rr[:3]}
        arm["deviceinfo"] = run(["ls", "-la", str(ra)])["out"][:1500]
        # if runtime_summary has binary sha, compare with infer/bin/h2cli-linux-arm64
        arm_sha = bins.get("infer/bin/h2cli-linux-arm64", {}).get("sha256")
        arm["arm64_binary_sha"] = arm_sha
        # look for that sha in arm64 files/rows text
        found = None
        for fn, v in arm["files"].items():
            if fn.endswith((".json", ".txt", ".log", ".md", ".csv")):
                try:
                    t = (ROOT / fn).read_text(errors="ignore")
                    if arm_sha and arm_sha in t: found = fn; break
                except Exception: pass
        arm["arm64_binary_sha_referenced_in"] = found
        if arm_sha and found is None: res["warnings"].append("infer/bin/h2cli-linux-arm64 sha not referenced in results/arm64 text files (may be built later)")
        # aarch64/device checks in text
        txt = " ".join((arm.get(k) or "") for k in ("device_info.json", "device_info.txt", "README.md"))
        arm["mentions_aarch64"] = ("aarch64" in txt.lower() or "arm64" in txt.lower())
        arm["mentions_orangepi"] = ("orangepi" in txt.lower() or "orange pi" in txt.lower())
        if not arm["mentions_aarch64"]: res["warnings"].append("results/arm64 does not mention aarch64/arm64")
    else:
        res["warnings"].append("results/arm64 missing (arm64 evidence not yet produced)")
    res["arm64"] = arm
    # ---------- my independent host checks ----------
    ind = {}
    cli = ROOT / "infer/bin/h2cli-linux-amd64"
    if cli.exists():
        r = run([str(cli), "-selfcheck", "-json"]); ind["selfcheck"] = {"rc": r["rc"], "out": r["out"][:600]}
    res["independent_host_checks"] = ind
    json.dump(res, open(args.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("checked_utc", "binaries", "infer_go_deps", "infer_source_net_imports", "models", "indexes", "apk", "emulator", "parity", "runtime_summary_rows", "runtime_summary_sha_unmatched", "arm64", "issues", "warnings", "observations", "independent_host_checks") if k in res}, indent=1, ensure_ascii=False)[:7000])
if __name__ == "__main__":
    main()
