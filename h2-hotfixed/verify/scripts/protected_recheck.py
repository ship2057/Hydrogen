#!/usr/bin/env python3
"""H2-hotfixed verifier: compare protected remote dirs against pre-snapshots."""
import hashlib, json, os, subprocess, time
from pathlib import Path
H = Path("/ship-ai/Hydrogen"); S = H / "h2-hotfixed/verify/snapshots"; OUT = H / "h2-hotfixed/verify/out"
def sha(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""): h.update(b)
    return h.hexdigest()
def load(name):
    d = {}
    for l in open(S / (name + ".tsv"), encoding="utf-8", errors="replace"):
        h, sz, mt, kind, path = l.rstrip("\n").split("\t", 4)
        d[path] = (h, int(sz), int(mt), kind)
    return d
def cur_tree(root, do_sha=True):
    root = Path(root); d = {}
    for dp, dns, fns in os.walk(root):
        dns.sort(); fns.sort()
        for fn in fns:
            p = Path(dp) / fn
            try: st = p.lstat()
            except FileNotFoundError: continue
            if p.is_symlink(): d[str(p)] = ("->" + os.readlink(p), st.st_size, int(st.st_mtime), "L")
            elif do_sha: d[str(p)] = (sha(p), st.st_size, int(st.st_mtime), "F")
            else: d[str(p)] = ("", st.st_size, int(st.st_mtime), "F")
    return d
def cmp(name, root, do_sha=True, check_mtime=False):
    pre = load(name); cur = cur_tree(root, do_sha)
    added = sorted(set(cur) - set(pre)); removed = sorted(set(pre) - set(cur))
    changed = []; mchanged = []
    for p in set(cur) & set(pre):
        a, b = pre[p], cur[p]
        if a[0] != b[0] or a[1] != b[1]: changed.append(p)
        elif check_mtime and a[2] != b[2]: mchanged.append(p)
    return {"name": name, "n_pre": len(pre), "n_now": len(cur), "changed": len(changed), "added": len(added), "removed": len(removed), "mtime_changed": len(mchanged),
            "changed_sample": changed[:8], "added_sample": added[:8], "removed_sample": removed[:8], "mtime_sample": mchanged[:5]}
def main():
    res = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "issues": [], "targets": {}}
    res["targets"]["h2_old"] = cmp("h2_pre", H / "h2", True)
    res["targets"]["h2_base"] = cmp("h2_base_pre", H / "h2-hotfixed/h2_base", True)
    res["targets"]["teacher_model"] = cmp("teacher_model_pre", H / "model", True)
    # shared metadata-only
    cur = {}; root = Path("/ship-ai/rongqing/shared")
    for dp, dns, fns in os.walk(root):
        dns.sort(); fns.sort()
        for fn in fns:
            p = Path(dp) / fn
            try: st = p.lstat()
            except FileNotFoundError: continue
            cur[str(p)] = ("->" + os.readlink(p) if p.is_symlink() else "", st.st_size, int(st.st_mtime), "L" if p.is_symlink() else "F")
    pre = load("shared_meta_pre"); added = set(cur) - set(pre); removed = set(pre) - set(cur)
    changed = [p for p in set(cur) & set(pre) if cur[p][:3] != pre[p][:3]]
    res["targets"]["shared"] = {"name": "shared_meta_pre", "n_pre": len(pre), "n_now": len(cur), "changed_or_mtime": len(changed), "added": len(added), "removed": len(removed), "changed_sample": changed[:8], "added_sample": sorted(added)[:8], "removed_sample": sorted(removed)[:8], "method": "metadata (size+mtime+type)"}
    # llama.cpp
    def run(a):
        r = subprocess.run(a, capture_output=True, text=True, cwd=str(H / "llama.cpp")); return r.stdout.strip()
    head = run(["git", "rev-parse", "HEAD"]); status = run(["git", "status", "--porcelain"])
    res["targets"]["llama_cpp"] = {"head": head, "status_clean": status == "", "head_matches_pre": head == "e922afc6eaafefa3aafe1ef5a806643171b46841", "status_sample": status[:200]}
    # teacher server
    try:
        r = subprocess.run(["curl", "-s", "-m", "5", "http://127.0.0.1:8080/health"], capture_output=True, text=True, timeout=8); health = r.stdout.strip()
    except Exception as e: health = "ERR:" + str(e)
    res["targets"]["teacher_server"] = {"health": health}
    for k, v in res["targets"].items():
        if k in ("h2_old", "h2_base", "teacher_model"):
            if v["changed"] or v["added"] or v["removed"]: res["issues"].append(f"{k} changed: chg={v['changed']} add={v['added']} rem={v['removed']} {v['changed_sample'][:3]}")
        elif k == "shared":
            if v["changed_or_mtime"] or v["added"] or v["removed"]: res["issues"].append(f"shared modified: chg={v['changed_or_mtime']} add={v['added']} rem={v['removed']} {v['changed_sample'][:3]}")
        elif k == "llama_cpp":
            if not v["status_clean"] or not v["head_matches_pre"]: res["issues"].append(f"llama.cpp modified: {v}")
        elif k == "teacher_server":
            if health != '{"status":"ok"}': res["issues"].append(f"teacher server health: {health}")
    json.dump(res, open(OUT / "protected_recheck.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False)[:5000])
if __name__ == "__main__":
    main()
