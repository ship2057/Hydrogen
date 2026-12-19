#!/usr/bin/env python3
"""Snapshot H2 protected dirs (read-only): h2/h1_ref, teacher model dir, llama.cpp git state.
Writes TSV+meta under h2/verify/snapshots/. Never modifies protected dirs."""
import hashlib, json, os, subprocess, sys, time
from pathlib import Path
H2 = Path("/ship-ai/Hydrogen/h2")
OUT = H2 / "verify/snapshots"
OUT.mkdir(parents=True, exist_ok=True)
def sha(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""): h.update(b)
    return h.hexdigest()
def snap_dir(root, name, hash_max_bytes=None):
    root = Path(root); rows = []; t0 = time.time()
    for dp, dns, fns in os.walk(root):
        dns.sort(); fns.sort()
        for fn in fns:
            p = Path(dp) / fn
            try:
                st = p.lstat()
            except FileNotFoundError:
                continue
            rel = str(p.relative_to(root))
            if p.is_symlink():
                rows.append((rel, "symlink", 0, int(st.st_mtime), "->" + os.readlink(p))); continue
            h = ""
            if hash_max_bytes is None or st.st_size <= hash_max_bytes:
                h = sha(p)
            rows.append((rel, "file", st.st_size, int(st.st_mtime), h))
    rows.sort()
    with open(OUT / (name + ".tsv"), "w", encoding="utf-8") as f:
        f.write("path\tkind\tsize\tmtime\tsha256\n")
        for r in rows: f.write("\t".join(map(str, r)) + "\n")
    meta = {"root": str(root), "name": name, "n_entries": len(rows), "total_bytes": sum(r[2] for r in rows if r[1] == "file"),
            "hashed": (hash_max_bytes is None or hash_max_bytes >= max([r[2] for r in rows if r[1] == "file"] or [0])),
            "snapshot_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "sha256sum_of_tsv": sha(OUT / (name + ".tsv")), "elapsed_s": round(time.time() - t0, 2)}
    (OUT / (name + ".meta.json")).write_text(json.dumps(meta, indent=1))
    print(name, meta); return meta
mode = sys.argv[1] if len(sys.argv) > 1 else "all"
if mode in ("all", "h1_ref"):
    snap_dir(H2 / "h1_ref", "h1_ref_pre")
if mode in ("all", "model"):
    # teacher weights: metadata for large GGUF files; full hash only files <= 64MB
    snap_dir("/ship-ai/Hydrogen/model", "teacher_model_pre", hash_max_bytes=64 * 1024 * 1024)
if mode in ("all", "git"):
    info = {}
    for r in ("/ship-ai/Hydrogen/llama.cpp",):
        try:
            info[r] = {
                "head": subprocess.check_output(["git", "-C", r, "rev-parse", "HEAD"], text=True).strip(),
                "describe": subprocess.check_output(["git", "-C", r, "describe", "--always", "--dirty"], text=True).strip(),
                "status_short": subprocess.check_output(["git", "-C", r, "status", "--short"], text=True).strip()[:2000],
                "remote": subprocess.check_output(["git", "-C", r, "remote", "-v"], text=True).strip()[:500],
            }
        except Exception as e:
            info[r] = {"error": str(e)}
    (OUT / "llama_cpp_git_pre.json").write_text(json.dumps(info, indent=1)); print(json.dumps(info, indent=1)[:800])
