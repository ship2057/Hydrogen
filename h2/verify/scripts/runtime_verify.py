#!/usr/bin/env python3
"""Independent H2 runtime/offline/size/latency audit (remote; stdlib + subprocess)."""
import hashlib, json, os, re, shutil, subprocess, tempfile, time
from pathlib import Path
H2 = Path("/ship-ai/Hydrogen/h2"); OUT = H2 / "verify/out"; OUT.mkdir(parents=True, exist_ok=True)
RT = H2 / "runtime"; CLI = RT / "bin/h2cli-linux-amd64"; H1CLI = RT / "bin/h1cli-linux-amd64"; MEMBIN = H2 / "memory/bin/h2mem-linux-amd64"
H1M = H2 / "h1_ref/h1_128.h1m"; IDX = H2 / "memory/index/h2_index_raw.h2mi"
def sha(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""): h.update(b)
    return h.hexdigest()
def run(cmd, timeout=180, env=None, cwd=None):
    e = dict(os.environ); e.update(env or {})
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=e, cwd=cwd or "/tmp")
        return {"rc": r.returncode, "out": r.stdout, "err": r.stderr[-800:]}
    except Exception as ex: return {"rc": None, "out": "", "err": f"{type(ex).__name__}: {ex}"}
res = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "issues": [], "observations": []}
# binaries
res["binaries"] = {}
for p in [CLI, H1CLI, MEMBIN, RT / "bin/h2cli-android-x86_64", RT / "bin/h2cli-android-arm64"] + sorted((H2 / "models").glob("*.h2m")) + sorted((H2 / "models/hypercube").glob("*.pt")):
    if p.exists():
        st = p.stat(); res["binaries"][str(p.relative_to(H2))] = {"bytes": st.st_size, "sha256": sha(p)}
res["files"] = {name: (run(["file", str(H2 / name)])["out"] if (H2 / name).exists() else "") for name in ("runtime/bin/h2cli-linux-amd64", "memory/bin/h2mem-linux-amd64", "runtime/bin/h2cli-android-x86_64", "runtime/bin/h2cli-android-arm64")}
res["h1cli_matches_H1_frozen"] = (res["binaries"].get("runtime/bin/h1cli-linux-amd64", {}).get("sha256") == "50b4a2b22486ddf7fec397a015f19d178d8c59f821d6aaac7c7582c553248d74")
# go deps
deps = run(["go", "list", "-deps", "./..."], cwd=str(RT))
net = [l for l in deps["out"].splitlines() if l == "net" or l.startswith("net/")]
res["go_deps_runtime"] = {"rc": deps["rc"], "n": len(deps["out"].splitlines()), "net_deps": net, "err": deps["err"][-200:]}
if net: res["issues"].append(f"runtime go deps include net: {net}")
# selfchecks
res["selfcheck"] = {}
res["selfcheck"]["standalone"] = run([str(CLI), "-selfcheck", "-json"])
models = sorted((H2 / "models").glob("tinyllm_*.h2m"))
if models:
    m = models[-1]
    res["selfcheck"]["llm_" + m.name] = run([str(CLI), "-llm-model", str(m), "-selfcheck", "-json"])
    res["selfcheck"]["llm_model_used"] = m.name
if IDX.exists():
    res["selfcheck"]["mem"] = run([str(CLI), "-mem-index", str(IDX), "-selfcheck", "-json"])
if H1M.exists():
    res["selfcheck"]["image_h1_ref"] = run([str(CLI), "-image-model", str(H1M), "-selfcheck", "-json"])
for k, v in list(res["selfcheck"].items()):
    if isinstance(v, dict):
        try:
            o = json.loads(v["out"].strip().splitlines()[-1]); res["selfcheck"][k + "_parsed"] = {"ok": o.get("ok"), "checks_passed": o.get("checks_passed"), "checks_total": o.get("checks_total"), "offline": o.get("offline"), "version": o.get("version")}
            if o.get("ok") is not True: res["issues"].append(f"selfcheck {k} not ok: {v['out'][:200]}")
        except Exception as ex: res["issues"].append(f"selfcheck {k} non-JSON: {v['out'][:150]}")
# strace: LLM + mem + image generation
res["strace"] = {}
if models:
    m = models[-1]
    with tempfile.TemporaryDirectory(prefix="h2trace_") as td:
        cases = {"llm": [str(CLI), "-llm-model", str(m), "-prompt", "你好", "-max-new", "8", "-json", "-out", os.path.join(td, "x.png")] if False else None,
                 "mem": [str(CLI), "-mem-index", str(IDX), "-query", "Which file contains the Go function Exporter2ScheduleSnapshot?", "-topk", "5", "-json"],
                 "image": [str(CLI), "-image-model", str(H1M), "-prompt", "红色圆形", "-out", os.path.join(td, "img.png"), "-json"]}
        for name, cmd in cases.items():
            if cmd is None: continue
            out = os.path.join(td, name + ".out")
            cmd2 = cmd + ["-dump", out] if "-dump" not in cmd else cmd
            tr = run(["strace", "-f", "-e", "trace=%file,%network", "-o", os.path.join(td, name + ".trace"), str(CLI)] + cmd2[1:], timeout=120)
            trpath = os.path.join(td, name + ".trace")
            txt = open(trpath, errors="replace").read() if os.path.exists(trpath) else ""
            opens = re.findall(r'openat\(AT_FDCWD, "([^"]+)"', txt)
            netlines = [l for l in txt.splitlines() if re.search(r"socket\(|connect\(|bind\(|listen\(|sendto\(|recvfrom\(", l)]
            res["strace"][name] = {"rc": tr["rc"], "n_lines": len(txt.splitlines()), "n_net_syscalls": len(netlines), "net_sample": netlines[:3],
                                   "opened_files": sorted(set(p for p in opens if not p.startswith(("/proc", "/sys", "/dev", "/etc"))))[:20]}
            if netlines: res["issues"].append(f"strace {name}: network syscalls {netlines[:2]}")
# LLM bench (GOMAXPROCS=1 and auto) using current exported model
res["bench"] = {}
if models:
    m = models[-1]
    for label, env, prefix in (("gmp1", {"GOMAXPROCS": "1"}, ["taskset", "-c", "0"]), ("auto", {}, [])):
        r = run(prefix + [str(CLI), "-bench", "-llm-model", str(m), "-prompt", "你好，你是谁？", "-reps", "10", "-warmup", "2", "-json"], timeout=180, env=env)
        try: o = json.loads(r["out"].strip().splitlines()[-1])
        except Exception: o = {"raw": r["out"][:400]}
        res["bench"][label] = {k: o.get(k) for k in ("ok", "prefill_ms", "decode_ms", "prefill_tps", "decode_tps", "gen_tps", "n_prompt", "n_generated", "peak_rss_kb", "vm_hwm_kb", "gomaxprocs", "threads") if k in o} or o
res["bench"]["model"] = models[-1].name if models else None
# memory latency via h2mem (warm single-query vs batch)
if MEMBIN.exists() and IDX.exists():
    qs = [json.loads(l) for l in open(H2 / "memory/corpus/eval_queries.jsonl")][:20]
    single = []; batch_out = Path("/tmp/h2_rt_q.jsonl")
    with open(batch_out, "w") as f:
        for q in qs: f.write(json.dumps({"qid": q["qid"], "query": q["query"]}, ensure_ascii=False) + "\n")
    t0 = time.time(); rb = run([str(MEMBIN), "-index", str(IDX), "-queries", str(batch_out), "-topk", "10", "-out", "/tmp/h2_rt_out.jsonl"]); wall = time.time() - t0
    for q in qs[:8]:
        t0 = time.time(); r1 = run([str(MEMBIN), "-index", str(IDX), "-query", q["query"], "-topk", "10"]); single.append(round((time.time() - t0) * 1000, 1))
    try: bs = json.loads(rb["out"].strip().splitlines()[-1])
    except Exception: bs = {}
    res["mem_latency"] = {"batch_20_wall_ms": round(wall * 1000, 1), "batch_20_per_query_ms": round(1000 * wall / 20, 2), "reported_latency_ms": bs.get("latency_ms"), "single_process_wall_ms": {"n": len(single), "median": sorted(single)[len(single) // 2], "min": min(single), "max": max(single), "note": "includes process start + 11.3MB index load"}}
# image dispatch parity: h2cli image vs h1cli same prompt
res["image_dispatch"] = {}
if H1CLI.exists() and H1M.exists():
    with tempfile.TemporaryDirectory(prefix="h2img_") as td:
        a = os.path.join(td, "h2.png"); b = os.path.join(td, "h1.png")
        r2 = run([str(CLI), "-image-model", str(H1M), "-prompt", "红色圆形在蓝色背景上", "-out", a, "-json"])
        r1 = run([str(H1CLI), "-model", str(H1M), "-prompt", "红色圆形在蓝色背景上", "-out", b, "-json"])
        res["image_dispatch"] = {"h2cli_rc": r2["rc"], "h1cli_rc": r1["rc"], "png_exists": (os.path.exists(a), os.path.exists(b)), "png_identical": (os.path.exists(a) and os.path.exists(b) and open(a, "rb").read() == open(b, "rb").read()), "h2_sha": sha(a) if os.path.exists(a) else None, "h1_sha": sha(b) if os.path.exists(b) else None}
        if not res["image_dispatch"]["png_identical"]: res["observations"].append("h2cli image dispatch PNG differs from h1cli direct on same prompt")
# parity run by runtime agent (read)
res["agent_parity"] = {}
for p in ("results/runtime/parity_run.log", "results/runtime/parity_summary.json"):
    fp = H2 / p
    if fp.exists(): res["agent_parity"][p] = fp.read_text(errors="replace")[:1200]
# android artifacts
res["android"] = {"apk_files": [str(p.relative_to(H2)) for p in (H2 / "android").rglob("*.apk")] if (H2 / "android").exists() else [], "bins": [str(p.relative_to(H2)) for p in (RT / "bin").glob("*android*")]}
json.dump(res, open(OUT / "runtime_verify.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: res[k] for k in ("binaries", "files", "h1cli_matches_H1_frozen", "go_deps_runtime", "selfcheck", "strace", "bench", "mem_latency", "image_dispatch", "android", "issues", "observations")}, indent=1, ensure_ascii=False)[:8500])
