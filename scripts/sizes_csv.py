#!/usr/bin/env python3
"""Collect artifact sizes / hashes for Hydrogen H1 (models, runtime binaries, APK)."""
import csv, hashlib, json, os, struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
rows = []

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def model_info(p):
    b = p.read_bytes()
    ml = struct.unpack("<I", b[8:12])[0]
    man = json.loads(b[64:64+ml])
    return man.get("num_params"), man.get("config", {}).get("variant"), man.get("config", {}).get("res")

def add(kind, name, p, params=None, variant=None, res=None, note=""):
    if not Path(p).exists():
        return
    p = Path(p)
    if params is None and p.suffix == ".h1m":
        try:
            params, variant, res = model_info(p)
        except Exception:
            pass
    rows.append({"kind": kind, "name": name, "path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size,
                 "sha256": sha(p), "params": params or "", "variant": variant or "", "res": res or "", "note": note})

# main models
for m in ["h1_128.h1m", "h1_256.h1m", "manifest.json"]:
    add("model", m, ROOT / "infer_go" / "models" / m)
for m in sorted((ROOT / "infer_go" / "models" / "variants").glob("*.h1m")):
    add("model_variant", m.name, m)
# runtime binaries
for b in ["h1cli-linux-amd64", "h1cli-android-x86_64", "h1cli-android-arm64"]:
    add("runtime", b, ROOT / "infer_go" / "bin" / b)
# APK
for apk in sorted((ROOT / "android" / "dist").glob("*.apk")):
    add("apk", apk.name, apk)
# model assets inside APK (if unzip available, approximate by app assets)
for m in ["h1_128.h1m", "h1_256.h1m", "manifest.json"]:
    add("apk_asset", m, ROOT / "android" / "app" / "assets" / "models" / m)

out = ROOT / "results" / "sizes.csv"
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["kind", "name", "path", "bytes", "sha256", "params", "variant", "res", "note"])
    w.writeheader(); w.writerows(rows)

# derived summary
main_model = next((r for r in rows if r["name"] == "h1_128.h1m"), None)
rt = next((r for r in rows if r["name"] == "h1cli-linux-amd64"), None)
apk = next((r for r in rows if r["kind"] == "apk"), None)
summary = {
    "h1_128_model_bytes": main_model["bytes"] if main_model else None,
    "linux_runtime_bytes": rt["bytes"] if rt else None,
    "runtime_over_model_ratio": round(rt["bytes"] / main_model["bytes"], 3) if main_model and rt else None,
    "apk_bytes": apk["bytes"] if apk else None,
    "rows": len(rows),
}
(ROOT / "results" / "sizes_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
print(json.dumps(summary))
