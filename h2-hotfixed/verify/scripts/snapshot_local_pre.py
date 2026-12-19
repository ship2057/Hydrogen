#!/usr/bin/env python3
"""H2-hotfixed verifier: local pre-snapshot of protected local state (read-only)."""
import concurrent.futures as cf, hashlib, json, os, time
from pathlib import Path
BASE = Path("/home/ship-2057/项目-未知/Hydrogen"); OUT = BASE / "h2-hotfixed/verify/snapshots"; OUT.mkdir(parents=True, exist_ok=True)
TAI = Path("/home/ship-2057/dsh-space/tai")
def sha(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""): h.update(b)
    return h.hexdigest()
def hash_tree(root, name, workers=8):
    root = Path(root); rows = []
    for dp, dns, fns in os.walk(root):
        dns.sort(); fns.sort()
        for fn in fns:
            p = Path(dp) / fn
            try: st = p.lstat()
            except FileNotFoundError: continue
            rows.append((str(p), st.st_size, int(st.st_mtime), "L" if p.is_symlink() else "F"))
    def work(r):
        p, sz, mt, kind = r
        if kind == "L":
            try: return (p, sz, mt, "L", "->" + os.readlink(p))
            except Exception: return (p, sz, mt, "L", "")
        try: return (p, sz, mt, "F", sha(p))
        except Exception as e: return (p, sz, mt, "F", "ERR:" + str(e))
    res = []
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(work, rows): res.append(r)
    with open(OUT / (name + ".tsv"), "w", encoding="utf-8") as f:
        for p, sz, mt, kind, h in res: f.write(f"{h}\t{sz}\t{mt}\t{kind}\t{p}\n")
    meta = {"name": name, "root": str(root), "n": len(res), "bytes": sum(x[1] for x in res if x[3] == "F"), "n_files": sum(1 for x in res if x[3] == "F"),
            "snapshot_file": name + ".tsv", "snapshot_sha256": sha(OUT / (name + ".tsv")), "snapshot_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "method": "full sha256"}
    json.dump(meta, open(OUT / (name + ".meta.json"), "w"), indent=1)
    print(name, meta, flush=True)
def main():
    t0 = time.time()
    targets = [("local_hydrogen_h1_pre", TAI / "hydrogen_h1"), ("local_tesseract_img_pre", TAI / "tesseract_img"), ("local_hydrogen_h2_pre", TAI / "hydrogen_h2")]
    # H1/H2 repo checkout (exclude new h2-hotfixed work dir itself; include backup)
    tgt = [(n, p) for n, p in targets if p.exists()]
    for n, p in tgt: hash_tree(p, n)
    # repo checkout: snapshot all except h2-hotfixed (new work) — implement separate walk
    root = BASE
    rows = []
    for dp, dns, fns in os.walk(root):
        if "h2-hotfixed" in Path(dp).parts: dns[:] = []; continue
        dns.sort(); fns.sort()
        for fn in fns:
            p = Path(dp) / fn
            try: st = p.lstat()
            except FileNotFoundError: continue
            rows.append((str(p), st.st_size, int(st.st_mtime), "L" if p.is_symlink() else "F"))
    def work(r):
        p, sz, mt, kind = r
        if kind == "L":
            try: return (p, sz, mt, "L", "->" + os.readlink(p))
            except Exception: return (p, sz, mt, "L", "")
        try: return (p, sz, mt, "F", sha(p))
        except Exception as e: return (p, sz, mt, "F", "ERR:" + str(e))
    res = []
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for r in ex.map(work, rows): res.append(r)
    with open(OUT / "local_repo_pre.tsv", "w", encoding="utf-8") as f:
        for p, sz, mt, kind, h in res: f.write(f"{h}\t{sz}\t{mt}\t{kind}\t{p}\n")
    meta = {"name": "local_repo_pre", "root": str(root), "n": len(res), "bytes": sum(x[1] for x in res if x[3] == "F"), "n_files": sum(1 for x in res if x[3] == "F"),
            "snapshot_sha256": sha(OUT / "local_repo_pre.tsv"), "snapshot_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "method": "full sha256 (excludes h2-hotfixed work dir)", "note": "includes Hydrogen_backup_1797648663, Hydrogen repo (H1/H2 docs, h2 snapshot, infer_go, train_export, memory, verify), hydrogen_h1, hydrogen_h2"}
    json.dump(meta, open(OUT / "local_repo_pre.meta.json", "w"), indent=1)
    allm = {f.name: json.load(open(f)) for f in sorted(OUT.glob("*.meta.json"))}
    json.dump({"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "elapsed_s": round(time.time() - t0, 1), "snapshots": {k: {kk: v[kk] for kk in ("n", "bytes", "n_files", "snapshot_sha256", "method")} for k, v in allm.items()}}, open(OUT / "local_pre_summary.json", "w"), indent=1)
    print("DONE", json.dumps(json.load(open(OUT / "local_pre_summary.json")), indent=1), flush=True)
if __name__ == "__main__":
    main()
