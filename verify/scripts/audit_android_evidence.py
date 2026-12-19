#!/usr/bin/env python3
"""Independent audit of Android emulator evidence: regenerate device PNGs with frozen host CLI,
compare hashes/debug JSON, verify claims/screenshots/logs/permissions/network evidence."""
import argparse, csv, hashlib, json, os, re, shutil, subprocess, sys
from pathlib import Path
from PIL import Image

ROOT = Path("/home/ship-2057/dsh-space/tai/hydrogen_h1")
AND = ROOT / "android"
OUT = ROOT / "verify/out"
CLI = ROOT / "infer_go/bin/h1cli-linux-amd64"
MODELS = ROOT / "infer_go/models"
BT = Path("/home/ship-2057/android-toolchain/sdk/build-tools/34.0.0")
JDK = Path("/home/ship-2057/android-toolchain/jdk17")
SDK = Path("/home/ship-2057/android-toolchain/sdk")
ENV = dict(os.environ); ENV["JAVA_HOME"] = str(JDK); ENV["PATH"] = f"{JDK}/bin:{BT}:{SDK}/platform-tools:" + ENV.get("PATH", "")

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def jload(p, default=None):
    try: return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception: return default

def main():
    res = {"issues": [], "observations": [], "runs": {}, "errors_runs": {}, "bench": {}, "screenshots": [], "logs": {}}
    TR = AND / "test_results"; LOGS = AND / "logs"; SHOTS = AND / "screenshots"
    work = OUT / "android_evidence_work"
    if work.exists(): shutil.rmtree(work)
    work.mkdir(parents=True)
    # final model hashes
    model_sha = {}
    for sz in (128, 256):
        mp = MODELS / f"h1_{sz}.h1m"
        if mp.exists():
            b = mp.read_bytes(); model_sha[sz] = {"file": hashlib.sha256(b).hexdigest(), "content": hashlib.sha256(b[:-32]).hexdigest(), "bytes": len(b)}
    res["frozen_models"] = model_sha
    # run dirs
    if TR.is_dir():
        for d in sorted(TR.iterdir()):
            if not d.is_dir(): continue
            name = d.name
            lr = jload(d / "last_run.json"); hr = jload(d / "host_ref.json")
            png = d / "png.png"
            if name.startswith("run_"):
                if lr is None:
                    res["observations"].append(f"{name}: no last_run.json"); continue
                if not lr.get("ok"):
                    ok = (not png.exists()) and bool(lr.get("error")) and isinstance(hr, dict) and hr.get("ok") is False
                    res["errors_runs"][name] = {"ok": ok, "prompt": lr.get("prompt"), "error": (lr.get("error") or "")[:120], "png_written": png.exists(),
                                                "host_ref_ok": (hr or {}).get("ok") if isinstance(hr, dict) else None}
                    if not ok: res["issues"].append(f"error run {name} inconsistent: {res['errors_runs'][name]}")
                    continue
                prompt = lr.get("prompt"); size = lr.get("size")
                rec = {"prompt": prompt, "size": size, "debug": lr.get("debug"), "device_png_sha": sha(png) if png.exists() else None,
                       "last_run_png_sha": lr.get("png_sha256"), "png_bytes": png.stat().st_size if png.exists() else None,
                       "last_run_png_bytes": lr.get("png_bytes"), "model_sha": lr.get("model_sha256")}
                if not png.exists():
                    res["issues"].append(f"{name}: missing png.png"); continue
                try:
                    im = Image.open(png); rec["dims"] = im.size; rec["mode"] = im.mode
                except Exception as e:
                    res["issues"].append(f"{name}: bad png {e}"); continue
                # host regen with frozen CLI + frozen model (plain & debug)
                mp = MODELS / f"h1_{size}.h1m"
                op = work / f"{name}_host.png"; opd = work / f"{name}_host_debug.png"
                r = subprocess.run([str(CLI), "-model", str(mp), "-prompt", prompt, "-out", str(op), "-json"], cwd=str(work), capture_output=True, text=True)
                rd = subprocess.run([str(CLI), "-model", str(mp), "-prompt", prompt, "-out", str(opd), "-json", "-debug"], cwd=str(work), capture_output=True, text=True)
                rec["host_regen_sha"] = sha(op) if op.exists() else None
                rec["host_debug_sha"] = sha(opd) if opd.exists() else None
                rec["device_eq_host_plain"] = (rec["device_png_sha"] == rec["host_regen_sha"])
                rec["device_eq_host_debug"] = (rec["device_png_sha"] == rec["host_debug_sha"])
                rec["saved_eq_last_run_sha"] = (rec["device_png_sha"] == rec["last_run_png_sha"])
                rec["frozen_model_match"] = (lr.get("model_sha256") == model_sha.get(size, {}).get("content"))
                hp = d / "host_ref.png"; hdp = d / "host_ref_debug.png"
                rec["saved_host_ref_sha"] = sha(hp) if hp.exists() else None
                rec["saved_host_ref_matches_device"] = (rec["saved_host_ref_sha"] == rec["device_png_sha"])
                rec["saved_host_ref_matches_regen"] = (rec["saved_host_ref_sha"] == rec["host_regen_sha"])
                if lr.get("debug"):
                    try:
                        dd = json.loads(rd.stdout.strip())
                        dj = d / "last_run.json"
                        # compare key debug fields between device last_run (if debug fields present) and host debug regen
                        # device last_run may store debug payload separately; check available keys
                        keys = [k for k in ("tokens", "retrieval", "pairing", "layout", "routing", "canvas_sha256") if k in lr]
                        if keys:
                            rec["debug_keys_in_last_run"] = keys
                            rec["debug_fields_match"] = all(lr.get(k) == dd.get(k) for k in keys)
                        else:
                            # look for debug json in run dir
                            for cand in ("last_run_debug.json", "debug.json", "result.json"):
                                if (d / cand).exists():
                                    djd = jload(d / cand, {})
                                    kk = [k for k in ("tokens", "retrieval", "pairing", "layout", "routing", "canvas_sha256") if k in djd]
                                    rec["debug_file"] = cand; rec["debug_keys"] = kk
                                    rec["debug_fields_match"] = bool(kk) and all(djd.get(k) == dd.get(k) for k in kk)
                    except Exception as e:
                        rec["debug_compare_error"] = str(e)
                res["runs"][name] = rec
                if not rec["device_eq_host_plain"]: res["issues"].append(f"{name}: device PNG != frozen host CLI regen")
                if not rec["saved_eq_last_run_sha"]: res["issues"].append(f"{name}: device PNG sha != last_run.png_sha256")
                if not rec["frozen_model_match"]: res["issues"].append(f"{name}: last_run model_sha256 != frozen model content sha")
                if not rec["saved_host_ref_matches_regen"]: res["issues"].append(f"{name}: saved host_ref.png != frozen host regen")
                if rec.get("debug_fields_match") is False: res["issues"].append(f"{name}: device debug fields != host debug regen")
            elif name.startswith("bench") or "bench" in name:
                bj = None
                for cand in ("bench.json", "last_run.json", "result.json"):
                    if (d / cand).exists(): bj = jload(d / cand); break
                if bj:
                    res["bench"][name] = {"ok": bj.get("ok"), "size": bj.get("size"), "reps": bj.get("reps"), "warmup": bj.get("warmup"),
                                          "gen_ms": bj.get("gen_ms"), "peak_rss_kb": bj.get("peak_rss_kb"), "files": sorted(p.name for p in d.iterdir())}
    # CLI_CROSSCHECK.tsv
    cc = TR / "CLI_CROSSCHECK.tsv"
    if cc.exists():
        rows = list(csv.DictReader(open(cc), delimiter="\t"))
        res["cli_crosscheck"] = {"n": len(rows), "rows": rows[:20], "all_match": all(str(r.get("match", "")).lower() in ("true", "1", "yes", "ok") or r.get("device_sha256") == r.get("host_sha256") for r in rows)}
        if not res["cli_crosscheck"]["all_match"]: res["issues"].append("CLI_CROSSCHECK has non-matching rows")
    # summary / checks
    for fn in ("summary.json", "checks.json"):
        for cand in (TR / fn, LOGS / ("emulator_" + fn)):
            if cand.exists():
                d = jload(cand, {})
                if fn == "summary.json":
                    res["summary"] = {k: (v if not isinstance(v, (dict, list)) else (list(v.keys()) if isinstance(v, dict) else len(v))) for k, v in d.items()}
                    res["summary_checks"] = {k: v for k, v in d.items() if k in ("checks", "counts", "pass", "fail", "unrun")}
                    for kk in ("counts", "checks"):
                        if isinstance(d.get(kk), dict):
                            res["summary_" + kk] = d.get(kk)
                else:
                    checks = d.get("checks") if isinstance(d, dict) else d
                    if isinstance(d, dict) and "passed" in d and "failed" in d:
                        res["checks_summary"] = {"passed": d.get("passed"), "failed": d.get("failed"), "unrun": d.get("unrun"), "total": d.get("total"), "failed_names": d.get("failed_names")}
                    if isinstance(checks, list):
                        res["checks_summary"] = {"n": len(checks), "pass": sum(1 for c in checks if c.get("pass") or c.get("ok") or c.get("status") == "PASS"),
                                                  "fail": sum(1 for c in checks if c.get("status") == "FAIL" or c.get("ok") is False),
                                                  "unrun": sum(1 for c in checks if c.get("status") == "UNRUN")}
    # logs
    for p in sorted(LOGS.glob("*")):
        if p.is_file() and p.suffix in (".txt", ".log", ".json") and p.stat().st_size < 3_000_000:
            txt = p.read_text(errors="replace")
            entry = {"bytes": p.stat().st_size, "sha256": sha(p)}
            if "emulator_test_final" in p.name or "verify_evidence" in p.name:
                entry["pass_lines"] = len(re.findall(r"\bPASS\b", txt)); entry["fail_lines"] = len(re.findall(r"\bFAIL\b", txt)); entry["unrun_lines"] = len(re.findall(r"\bUNRUN\b", txt))
                entry["result_lines"] = [l for l in txt.splitlines() if "RESULT" in l or "PASS=" in l][-5:]
            if "network" in p.name or "airplane" in p.name:
                entry["has_airplane_on"] = ("airplane_mode_on 1" in txt) or ("AIRPLANE_MODE" in txt) or ("airplane" in txt.lower())
                entry["has_wifi_disabled"] = ("wifi disable" in txt) or ("Wi-Fi is disabled" in txt) or ("wifi" in txt.lower() and "disabled" in txt.lower())
                entry["tail"] = txt[-500:]
            if "permission" in p.name:
                entry["has_android_permission"] = "android.permission" in txt
                entry["tail"] = txt[-400:]
            res["logs"][p.name] = entry
    # screenshots
    if SHOTS.is_dir():
        old = set()
        for p in (ROOT.parent / "tesseract_img").glob("**/screenshots*/*.png"):
            try: old.add(sha(p))
            except Exception: pass
        for p in sorted(SHOTS.glob("*.png")):
            try:
                im = Image.open(p)
                res["screenshots"].append({"name": p.name, "bytes": p.stat().st_size, "sha256": sha(p), "dims": im.size, "reused_from_old": sha(p) in old})
            except Exception as e:
                res["issues"].append(f"bad screenshot {p.name}: {e}")
        if any(s["reused_from_old"] for s in res["screenshots"]): res["issues"].append("screenshots reused from old deliverables")
    # static summary claimed counts
    ss = LOGS / "static_checks_summary.txt"
    if ss.exists():
        t = ss.read_text(errors="replace")
        res["static_claims"] = {"pass": len(re.findall(r"\bPASS\b", t)), "fail": len(re.findall(r"\bFAIL\b", t)), "unrun": len(re.findall(r"\bUNRUN\b", t)), "tail": t[-600:]}
    # build_info hashes vs current artifacts
    bi = jload(LOGS / "build_info.json")
    if bi:
        res["build_info"] = {k: bi[k] for k in bi if k in ("apk", "apk_sha256", "assets", "native", "cert", "model_hash_check", "assets_source")} or {k: bi[k] for k in list(bi)[:12]}
    json.dump(res, open(OUT / "android_evidence_audit.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("issues", "observations", "runs", "errors_runs", "bench", "cli_crosscheck", "summary", "summary_counts", "checks_summary", "static_claims", "screenshots") if k in res}, indent=1, ensure_ascii=False)[:7000])

if __name__ == "__main__":
    main()
