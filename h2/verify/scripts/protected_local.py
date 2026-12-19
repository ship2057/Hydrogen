#!/usr/bin/env python3
"""Verify local protected dirs (tesseract_img, hydrogen_h1) against pre-snapshot."""
import hashlib, json, os, time
from pathlib import Path
ROOT = Path("/home/ship-2057/dsh-space/tai"); TSV = Path("/tmp/local_pre.tsv"); META = Path("/tmp/local_pre.meta.json")
OUT = ROOT / "hydrogen_h2/verify/out"; OUT.mkdir(parents=True, exist_ok=True)
def sha(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""): h.update(b)
    return h.hexdigest()
pre = {}
with open(TSV, encoding="utf-8") as f:
    head = f.readline().rstrip("\n").split("\t")
    for line in f:
        d = dict(zip(head, line.rstrip("\n").split("\t")))
        if "top" in d: pre[d["path"]] = d
cur = set(); issues = []; changed = added = removed = 0; n = 0
for name in ("tesseract_img", "hydrogen_h1"):
    root = ROOT / name
    for dp, dns, fns in os.walk(root):
        dns.sort(); fns.sort()
        for fn in fns:
            p = Path(dp) / fn; rel = str(p.relative_to(ROOT)); cur.add(rel); n += 1
            try: st = p.lstat()
            except FileNotFoundError: continue
            if rel not in pre:
                added += 1
                if len(issues) < 20: issues.append(f"added {rel}")
                continue
            r = pre[rel]
            if r["kind"] == "symlink":
                if "->" + os.readlink(p) != r["sha256"]: changed += 1; issues.append(f"symlink changed {rel}")
                continue
            if st.st_size != int(r["size"]):
                changed += 1; issues.append(f"size changed {rel}") if len(issues) < 20 else None
            elif sha(p) != r["sha256"]:
                changed += 1; issues.append(f"hash changed {rel}") if len(issues) < 20 else None
for rel in pre:
    if rel not in cur:
        removed += 1
        if len(issues) < 20: issues.append(f"removed {rel}")
res = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n_now": n, "n_pre": len(pre), "changed": changed, "added": added, "removed": removed,
       "issues_count": len(issues), "issues_sample": issues[:20], "scope": ["tesseract_img", "hydrogen_h1"]}
json.dump(res, open(OUT / "protected_local.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1))
