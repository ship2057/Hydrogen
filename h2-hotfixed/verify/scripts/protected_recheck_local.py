#!/usr/bin/env python3
"""H2-hotfixed verifier: compare local protected dirs against pre-snapshots (excludes h2-hotfixed work dir)."""
import hashlib, json, os, time
from pathlib import Path
BASE = Path("/home/ship-2057/项目-未知/Hydrogen"); S = BASE / "h2-hotfixed/verify/snapshots"; OUT = BASE / "h2-hotfixed/verify/out"; OUT.mkdir(parents=True, exist_ok=True)
def sha(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""): h.update(b)
    return h.hexdigest()
def load(name):
    d = {}
    for l in open(S / (name + ".tsv"), encoding="utf-8", errors="replace"):
        h, sz, mt, kind, path = l.rstrip("\n").split("\t", 4); d[path] = (h, int(sz), int(mt), kind)
    return d
def cur_tree(root, do_sha=True, exclude_hotfixed=False):
    root = Path(root); d = {}
    for dp, dns, fns in os.walk(root):
        if exclude_hotfixed and "h2-hotfixed" in Path(dp).parts: dns[:] = []; continue
        dns.sort(); fns.sort()
        for fn in fns:
            p = Path(dp) / fn
            try: st = p.lstat()
            except FileNotFoundError: continue
            if p.is_symlink(): d[str(p)] = ("->" + os.readlink(p), st.st_size, int(st.st_mtime), "L")
            else: d[str(p)] = (sha(p) if do_sha else "", st.st_size, int(st.st_mtime), "F")
    return d
def cmp(name, root, do_sha=True, exclude_hotfixed=False):
    pre = load(name); cur = cur_tree(root, do_sha, exclude_hotfixed)
    added = sorted(set(cur) - set(pre)); removed = sorted(set(pre) - set(cur))
    changed = [p for p in set(cur) & set(pre) if cur[p][0] != pre[p][0] or cur[p][1] != pre[p][1]]
    return {"name": name, "n_pre": len(pre), "n_now": len(cur), "changed": len(changed), "added": len(added), "removed": len(removed), "changed_sample": changed[:8], "added_sample": added[:8], "removed_sample": removed[:8]}
def main():
    res = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "issues": [], "targets": {}}
    res["targets"]["local_hydrogen_h1"] = cmp("local_hydrogen_h1_pre", Path("/home/ship-2057/dsh-space/tai/hydrogen_h1"))
    res["targets"]["local_tesseract_img"] = cmp("local_tesseract_img_pre", Path("/home/ship-2057/dsh-space/tai/tesseract_img"))
    res["targets"]["local_hydrogen_h2"] = cmp("local_hydrogen_h2_pre", Path("/home/ship-2057/dsh-space/tai/hydrogen_h2"))
    res["targets"]["local_repo_excl_hotfixed"] = cmp("local_repo_pre", BASE, exclude_hotfixed=True)
    for k, v in res["targets"].items():
        if v["changed"] or v["removed"]:
            res["issues"].append(f"{k} changed/removed: changed={v['changed']} removed={v['removed']} {v['changed_sample'][:5]} {v['removed_sample'][:3]}")
        elif v["added"]:
            res["issues"].append(f"{k}: added files: {v['added']} {v['added_sample'][:5]}")
    json.dump(res, open(OUT / "protected_recheck_local.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False)[:5000])
if __name__ == "__main__":
    main()
