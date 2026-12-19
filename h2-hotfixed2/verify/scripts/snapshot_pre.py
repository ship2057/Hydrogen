#!/usr/bin/env python3
"""H2-hotfixed verifier: pre-snapshot of protected state (remote). Read-only except verify/ outputs."""
import concurrent.futures as cf, hashlib, json, os, subprocess, time
from pathlib import Path
H = Path("/ship-ai/Hydrogen"); OUT = H / "h2-hotfixed/verify/snapshots"; OUT.mkdir(parents=True, exist_ok=True)
def sha(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""): h.update(b)
    return h.hexdigest()
def walk(root, follow=False):
    root = Path(root); rows = []
    for dp, dns, fns in os.walk(root, followlinks=follow):
        dns.sort(); fns.sort()
        for fn in fns:
            p = Path(dp) / fn
            try: st = p.lstat()
            except FileNotFoundError: continue
            rows.append((str(p), st.st_size, int(st.st_mtime), "L" if p.is_symlink() else "F"))
    return rows
def hash_tree(root, name, outdir=OUT, workers=8, do_sha=True):
    rows = walk(root)
    res = []
    def work(r):
        p, sz, mt, kind = r
        if kind == "L":
            try: return (p, sz, mt, "L", "->" + os.readlink(p))
            except Exception: return (p, sz, mt, "L", "")
        if do_sha and sz <= 64 * 1024 * 1024 * 1024:
            try: return (p, sz, mt, "F", sha(p))
            except Exception as e: return (p, sz, mt, "F", "ERR:" + str(e))
        return (p, sz, mt, "F", "")
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(work, rows): res.append(r)
    with open(outdir / (name + ".tsv"), "w", encoding="utf-8") as f:
        for p, sz, mt, kind, h in res: f.write(f"{h}\t{sz}\t{mt}\t{kind}\t{p}\n")
    meta = {"name": name, "root": str(root), "n": len(res), "bytes": sum(x[1] for x in res if x[3] == "F"),
            "n_files": sum(1 for x in res if x[3] == "F"), "n_links": sum(1 for x in res if x[3] == "L"),
            "snapshot_file": name + ".tsv", "snapshot_sha256": sha(outdir / (name + ".tsv")), "method": "full sha256" if do_sha else "metadata-only",
            "snapshot_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump(meta, open(outdir / (name + ".meta.json"), "w"), indent=1)
    print(name, meta, flush=True)
def run(cmd, timeout=60):
    try: r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout); return {"rc": r.returncode, "out": r.stdout[-3000:], "err": r.stderr[-1000:]}
    except Exception as e: return {"rc": None, "out": "", "err": str(e)}
def main():
    t0 = time.time()
    out = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": os.uname().nodename, "root": str(H)}
    # 1. old H2 (baseline; must not change)
    hash_tree(H / "h2", "h2_pre")
    # 2. h2_base read-only baseline copy
    hash_tree(H / "h2-hotfixed/h2_base", "h2_base_pre")
    # 3. teacher model (full sha incl 24GB shards)
    hash_tree(H / "model", "teacher_model_pre", workers=6)
    # 4. llama.cpp git + binaries
    git = {}
    for k, args in (("head", ["git", "rev-parse", "HEAD"]), ("status", ["git", "status", "--porcelain"]), ("describe", ["git", "describe", "--tags", "--always"]), ("remote", ["git", "remote", "-v"])):
        git[k] = run(["git", "-C", str(H / "llama.cpp")] + args)
    git["bin"] = {n: {"exists": (H / "llama.cpp/build-rocm/bin" / n).exists(), "sha256": sha(H / "llama.cpp/build-rocm/bin" / n) if (H / "llama.cpp/build-rocm/bin" / n).exists() else None, "bytes": (H / "llama.cpp/build-rocm/bin" / n).stat().st_size if (H / "llama.cpp/build-rocm/bin" / n).exists() else None} for n in ("llama-server", "llama-bench", "llama-cli")}
    git["license_sha256"] = sha(H / "llama.cpp/LICENSE") if (H / "llama.cpp/LICENSE").exists() else None
    json.dump(git, open(OUT / "llama_cpp_git_pre.json", "w"), indent=1)
    # 5. shared metadata-only
    hash_tree(Path("/ship-ai/rongqing/shared"), "shared_meta_pre", workers=4, do_sha=False)
    # 6. teacher server state
    srv = {"health": run(["curl", "-s", "-m", "5", "http://127.0.0.1:8080/health"]), "models": run(["curl", "-s", "-m", "5", "http://127.0.0.1:8080/v1/models"])}
    ps = run(["ps", "-eo", "pid,lstart,etime,args"])
    srv["llama_server_procs"] = [l for l in ps.get("out", "").splitlines() if "llama-server" in l][:5]
    json.dump(srv, open(OUT / "teacher_server_pre.json", "w"), indent=1)
    # 7. H2 baseline key hashes
    keys = {}
    for p in (H / "h2/MANIFEST.json", H / "h2/README.md", H / "h2/DESIGN_H2.md", H / "h2/LICENSE", H / "h2/verify/REPORT.md", H / "h2/verify/out/final_hashes.txt",
              H / "h2-hotfixed/h2_base/MANIFEST.json", H / "h2-hotfixed/h2_base/README.md", H / "h2-hotfixed/h2_base/DESIGN_H2.md", H / "h2-hotfixed/h2_base/verify/REPORT.md"):
        if p.exists(): keys[str(p)] = {"bytes": p.stat().st_size, "sha256": sha(p)}
    json.dump(keys, open(OUT / "h2_keys_pre.json", "w"), indent=1)
    out["elapsed_s"] = round(time.time() - t0, 1)
    res = {f.name: json.load(open(f)) for f in sorted(OUT.glob("*.meta.json"))}
    json.dump({"checked_utc": out["checked_utc"], "elapsed_s": out["elapsed_s"], "snapshots": {k: {kk: v[kk] for kk in ("n", "bytes", "n_files", "n_links", "snapshot_sha256", "method")} for k, v in res.items()},
               "llama_head": git["head"].get("out", "").strip(), "llama_status_clean": git["status"].get("out", "").strip() == "", "teacher_health": srv["health"].get("out", "").strip()[:80]},
              open(OUT / "pre_summary.json", "w"), indent=1)
    print("DONE", json.dumps(json.load(open(OUT / "pre_summary.json")), indent=1), flush=True)
if __name__ == "__main__":
    main()
