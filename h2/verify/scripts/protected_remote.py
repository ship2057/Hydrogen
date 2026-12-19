#!/usr/bin/env python3
"""Verify remote protected dirs against pre-snapshots: h1_ref, teacher model, shared, llama.cpp git."""
import hashlib, json, os, subprocess, sys, time
from pathlib import Path
H2 = Path("/ship-ai/Hydrogen/h2"); SNAP = H2 / "verify/snapshots"; OUT = H2 / "verify/out"
def sha(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""): h.update(b)
    return h.hexdigest()
def load_tsv(p):
    rows = {}
    with open(p, encoding="utf-8") as f:
        head = f.readline().rstrip("\n").split("\t")
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != len(head): continue
            d = dict(zip(head, parts)); rows[d["path"]] = d
    return rows
def check_dir(root, tsv, hash_all=True, hash_max=8 * 1024 * 1024, name=""):
    root = Path(root); pre = load_tsv(tsv); cur = set(); issues = []; changed = 0; added = 0; removed = 0; size_changed = 0; mtime_changed = 0; n = 0
    for dp, dns, fns in os.walk(root):
        dns.sort(); fns.sort()
        for fn in fns:
            p = Path(dp) / fn; rel = str(p.relative_to(root)); cur.add(rel); n += 1
            try: st = p.lstat()
            except FileNotFoundError: continue
            if rel not in pre:
                added += 1
                if len(issues) < 20: issues.append(f"{name}: added {rel}")
                continue
            r = pre[rel]
            if r["kind"] == "symlink":
                tgt = "->" + os.readlink(p)
                if tgt != r["sha256"]: changed += 1; issues.append(f"{name}: symlink changed {rel}") if len(issues) < 20 else None
                continue
            if st.st_size != int(r["size"]):
                size_changed += 1; changed += 1
                if len(issues) < 20: issues.append(f"{name}: size changed {rel} {r['size']}->{st.st_size}")
            if int(st.st_mtime) != int(r["mtime"]): mtime_changed += 1
            do_hash = hash_all or st.st_size <= hash_max
            if do_hash and r["sha256"]:
                if sha(p) != r["sha256"]:
                    changed += 1
                    if len(issues) < 20: issues.append(f"{name}: hash changed {rel}")
    for rel in pre:
        if rel not in cur:
            removed += 1
            if len(issues) < 20: issues.append(f"{name}: removed {rel}")
    return {"name": name, "root": str(root), "n_now": n, "n_pre": len(pre), "changed": changed, "added": added, "removed": removed,
            "size_changed": size_changed, "mtime_changed": mtime_changed, "issues_count": len(issues), "issues_sample": issues[:20]}
res = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "checks": {}, "issues": []}
res["checks"]["h1_ref"] = check_dir("/ship-ai/Hydrogen/h2/h1_ref", SNAP / "h1_ref_pre.tsv", hash_all=True, name="h1_ref")
res["checks"]["teacher_model"] = check_dir("/ship-ai/Hydrogen/model", SNAP / "teacher_model_pre.tsv", hash_all=False, hash_max=64 * 1024 * 1024, name="teacher_model")
res["checks"]["shared"] = check_dir("/ship-ai/rongqing/shared", SNAP / "shared_ref_pre.tsv", hash_all=False, hash_max=8 * 1024 * 1024, name="shared")
# large teacher shard hashes from independent verification
try:
    mh = json.load(open(OUT / "model_sha.json")); res["teacher_model_sha"] = {k: v["sha256"] for k, v in mh.items()}
except Exception as e: res["teacher_model_sha"] = {"error": str(e)}
# llama.cpp git
git = {}
for r in ("/ship-ai/Hydrogen/llama.cpp",):
    try:
        git["head"] = subprocess.check_output(["git", "-C", r, "rev-parse", "HEAD"], text=True).strip()
        git["status"] = subprocess.check_output(["git", "-C", r, "status", "--short"], text=True).strip()
    except Exception as e: git["error"] = str(e)
pre_git = json.load(open(SNAP / "llama_cpp_git_pre.json"))["/ship-ai/Hydrogen/llama.cpp"]
git["head_matches_pre"] = git.get("head") == pre_git.get("head")
git["status_clean"] = git.get("status") == ""
if not git["head_matches_pre"]: res["issues"].append("llama.cpp HEAD changed")
if not git["status_clean"]: res["issues"].append("llama.cpp git status not clean: " + git.get("status", "")[:200])
res["checks"]["llama_cpp_git"] = git
for k, c in res["checks"].items():
    if isinstance(c, dict) and (c.get("changed") or c.get("added") or c.get("removed")):
        res["issues"].append(f"{k}: changed={c.get('changed')} added={c.get('added')} removed={c.get('removed')}")
json.dump(res, open(OUT / "protected_remote.json", "w"), indent=1, ensure_ascii=False)
for k, c in res["checks"].items():
    if k == "llama_cpp_git": print(k, c); continue
    print(k, {kk: c[kk] for kk in ("n_now", "n_pre", "changed", "added", "removed", "mtime_changed")})
print("issues:", res["issues"])
