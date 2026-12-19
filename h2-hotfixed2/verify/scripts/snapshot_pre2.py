#!/usr/bin/env python3
"""H2-hotfixed2 verifier: pre-snapshot h2-hotfixed2 baseline, frozen h2-hotfixed baseline, protected dirs,
Orange Pi state, and GitHub release state (actual API responses, no fabrication)."""
import hashlib, json, os, subprocess, time
H = "/ship-ai/Hydrogen"; D = H + "/h2-hotfixed2"; S = D + "/verify/snapshots"; os.makedirs(S, exist_ok=True)
def sha(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""): h.update(b)
    return h.hexdigest()
def tree(root, excl=()):
    root = root.rstrip("/"); rows = []; n = 0; tot = 0
    for dp, dns, fns in os.walk(root):
        dns.sort(); fns.sort()
        if any((dp + "/").startswith(e) for e in excl): dns[:] = []; continue
        for fn in fns:
            p = dp + "/" + fn
            try: st = os.lstat(p)
            except FileNotFoundError: continue
            if os.path.islink(p): rows.append(("L", st.st_size, int(st.st_mtime), p, "->" + os.readlink(p)))
            else:
                h = sha(p); rows.append(("F", st.st_size, int(st.st_mtime), p, h)); n += 1; tot += st.st_size
    return rows, n, tot
def write_tsv(name, rows):
    with open(S + "/" + name, "w", encoding="utf-8") as f:
        for kind, sz, mt, p, h in rows: f.write("%s\t%d\t%d\t%s\t%s\n" % (h, sz, mt, kind, p))
def tree_sha(rows):
    h = hashlib.sha256()
    for kind, sz, mt, p, x in rows: h.update((p + "\t" + x + "\n").encode())
    return h.hexdigest()
res = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "warnings": [], "observations": []}
# 1) h2-hotfixed2 baseline (exclude verify own scope writes; snapshot verify separately as-is)
rows, n, tot = tree(D, excl=(D + "/verify/",))
write_tsv("h2hf2_pre.tsv", rows); res["h2hf2_pre"] = {"n_files": n, "bytes": tot, "tree_sha256": tree_sha(rows)}
vrows, vn, vt = tree(D + "/verify")
write_tsv("h2hf2_verify_pre.tsv", vrows); res["h2hf2_verify_pre"] = {"n_files": vn, "bytes": vt, "tree_sha256": tree_sha(vrows)}
# 2) frozen h2-hotfixed baseline (exclude verify/ which is verifier-owned; snapshot it too)
rows, n, tot = tree(H + "/h2-hotfixed", excl=(H + "/h2-hotfixed/verify/",))
write_tsv("h2hf1_pre.tsv", rows); res["h2hf1_pre"] = {"n_files": n, "bytes": tot, "tree_sha256": tree_sha(rows)}
vrows, vn, vt = tree(H + "/h2-hotfixed/verify")
write_tsv("h2hf1_verify_pre.tsv", vrows); res["h2hf1_verify_pre"] = {"n_files": vn, "bytes": vt, "tree_sha256": tree_sha(vrows)}
# 3) old H2 current (full sha) for post-check vs round-1 pre snapshot + current baseline
rows, n, tot = tree(H + "/h2")
write_tsv("h2_now.tsv", rows); res["h2_now"] = {"n_files": n, "bytes": tot, "tree_sha256": tree_sha(rows)}
# 4) teacher model + llama.cpp + shared metadata
rows, n, tot = tree(H + "/model"); write_tsv("teacher_model_now.tsv", rows); res["teacher_model_now"] = {"n_files": n, "bytes": tot, "tree_sha256": tree_sha(rows)}
def run(a, cwd=None, t=60):
    try:
        r = subprocess.run(a, capture_output=True, text=True, cwd=cwd, timeout=t); return r.stdout.strip(), r.stderr.strip()[:200], r.returncode
    except Exception as e: return "", str(e)[:200], None
so, se, rc = run(["git", "rev-parse", "HEAD"], H + "/llama.cpp"); st, _, _ = run(["git", "status", "--porcelain"], H + "/llama.cpp")
res["llama_cpp"] = {"head": so, "status_clean": st == "", "rc": rc}
sh = {}
root = "/ship-ai/rongqing/shared"
for dp, dns, fns in os.walk(root):
    dns.sort(); fns.sort()
    for fn in fns:
        p = dp + "/" + fn
        try: s2 = os.lstat(p)
        except FileNotFoundError: continue
        sh[p] = ("->" + os.readlink(p) if os.path.islink(p) else "", s2.st_size, int(s2.st_mtime))
with open(S + "/shared_meta_now.tsv", "w") as f:
    for p, v in sorted(sh.items()): f.write("%s\t%d\t%d\t%s\n" % (v[0], v[1], v[2], p))
res["shared_now"] = {"n": len(sh)}
# 5) local publish git repo state (read-only)
repo = "/home/ship-2057/项目-未知/Hydrogen/Hydrogen"
g = {}
for k, a in (("head", ["rev-parse", "HEAD"]), ("main", ["rev-parse", "main"]), ("tag_obj", ["rev-parse", "v0.2.1-h2-hotfixed"]), ("tag_commit", ["rev-parse", "v0.2.1-h2-hotfixed^{commit}"]), ("log", ["log", "--oneline", "-6"]), ("tags", ["tag", "-l"]), ("remotes", ["remote", "-v"]), ("status", ["status", "--porcelain"]), ("lsremote", ["ls-remote", "origin"]), ("branch", ["branch", "-vv"])):
    so, se, rc = run(["git"] + a, repo, 30); g[k] = {"out": so, "err": se, "rc": rc}
# GitHub API actual state (unauthenticated; no token present)
for name, url in (("releases", "https://api.github.com/repos/ship2057/Hydrogen/releases"), ("release_by_tag", "https://api.github.com/repos/ship2057/Hydrogen/releases/tags/v0.2.1-h2-hotfixed"), ("repo", "https://api.github.com/repos/ship2057/Hydrogen"), ("tags", "https://api.github.com/repos/ship2057/Hydrogen/tags?per_page=20")):
    so, se, rc = run(["curl", "-sS", "-m", "20", "-w", "\nHTTP_CODE:%{http_code}", url], None, 30)
    code = ""; body = so
    if "\nHTTP_CODE:" in so: body, code = so.rsplit("\nHTTP_CODE:", 1)
    try: parsed = json.loads(body)
    except Exception: parsed = None
    g["api_" + name] = {"http_code": code, "rc": rc, "err": se, "body_head": body[:600], "parsed_kind": type(parsed).__name__, "parsed": (parsed if name in ("repo",) or (isinstance(parsed, list) and len(parsed) < 6) or isinstance(parsed, dict) else None)}
g["env"] = {"GH_TOKEN_present": bool(os.environ.get("GH_TOKEN")), "GITHUB_TOKEN_present": bool(os.environ.get("GITHUB_TOKEN")), "gh_binary": bool(subprocess.run(["which", "gh"], capture_output=True).returncode == 0)}
res["git_github"] = g
json.dump(res, open(S + "/pre_summary.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False)[:7000])
