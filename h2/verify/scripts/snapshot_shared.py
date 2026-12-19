#!/usr/bin/env python3
"""Snapshot /ship-ai/rongqing/shared metadata (read-only reference; 232GB: metadata only + hash small source files)."""
import hashlib, json, os, time
from pathlib import Path
ROOT = Path("/ship-ai/rongqing/shared"); OUT = Path("/ship-ai/Hydrogen/h2/verify/snapshots"); OUT.mkdir(parents=True, exist_ok=True)
def sha(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""): h.update(b)
    return h.hexdigest()
t0 = time.time(); rows = []
for dp, dns, fns in os.walk(ROOT):
    dns.sort(); fns.sort()
    for fn in fns:
        p = Path(dp) / fn; rel = str(p.relative_to(ROOT))
        try: st = p.lstat()
        except FileNotFoundError: continue
        if p.is_symlink(): rows.append((rel, "symlink", 0, int(st.st_mtime), "->" + os.readlink(p))); continue
        h = sha(p) if st.st_size <= 8 * 1024 * 1024 else ""
        rows.append((rel, "file", st.st_size, int(st.st_mtime), h))
rows.sort()
with open(OUT / "shared_ref_pre.tsv", "w") as f:
    f.write("path\tkind\tsize\tmtime\tsha256\n")
    for r in rows: f.write("\t".join(map(str, r)) + "\n")
meta = {"root": str(ROOT), "n_entries": len(rows), "total_bytes": sum(r[2] for r in rows if r[1] == "file"), "hashed_max_bytes": 8 * 1024 * 1024,
        "note": "files >8MB metadata(size+mtime) only; hashing 232GB (205GB models) not performed", "snapshot_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sha256sum_of_tsv": sha(OUT / "shared_ref_pre.tsv"), "elapsed_s": round(time.time() - t0, 2)}
(OUT / "shared_ref_pre.meta.json").write_text(json.dumps(meta, indent=1)); print(json.dumps(meta, indent=1))
