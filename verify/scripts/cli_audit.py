#!/usr/bin/env python3
"""Independent CLI / content-addressing / no-leakage audit for Hydrogen H1 (Go CLI)."""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path("/home/ship-2057/dsh-space/tai/hydrogen_h1")
OUT = ROOT / "verify/out"
WORK = OUT / "cli_audit_work"

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def run(cli, model, prompt, out, ablate="none", seed=0, debug=True, cwd=None, extra=(), timeout=180):
    cmd = [str(cli), "-model", str(model), "-prompt", prompt, "-out", str(out), "-json"]
    if debug: cmd.append("-debug")
    if ablate and ablate != "none": cmd += ["-ablate", ablate, "-seed", str(seed)]
    cmd += list(extra)
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(cwd or WORK), timeout=timeout)
    try: d = json.loads(r.stdout.strip())
    except Exception: d = {"_raw": r.stdout[-400:], "_err": r.stderr[-400:]}
    return r.returncode, d, r.stderr[-300:]

def psnr_u8(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10.0 * np.log10(255.0 * 255.0 / mse)

def img(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", default=str(ROOT / "infer_go/bin/h1cli-linux-amd64"))
    ap.add_argument("--model128", default=str(ROOT / "infer_go/models/h1_128.h1m"))
    ap.add_argument("--model256", default=str(ROOT / "infer_go/models/h1_256.h1m"))
    args = ap.parse_args()
    cli = Path(args.cli).resolve(); m128 = Path(args.model128).resolve(); m256 = Path(args.model256).resolve()
    WORK.mkdir(parents=True, exist_ok=True)
    for f in WORK.iterdir():
        if f.is_file(): f.unlink()
    res = {"cli": str(cli), "cli_sha256": sha(cli), "cli_bytes": cli.stat().st_size, "issues": [], "observations": [], "checks": {}}
    # ---------- selfcheck ----------
    sc = {}
    res["models"] = {}
    for tag, m in (("128", m128), ("256", m256)):
        if not m.exists():
            res["models"][tag] = {"missing": str(m)}
            if tag == "128": res["issues"].append(f"missing model {m}")
            else: res["observations"].append(f"model 256 not present yet: {m}")
            continue
        r = subprocess.run([str(cli), "-model", str(m), "-selfcheck"], capture_output=True, text=True, cwd=str(WORK))
        try: d = json.loads(r.stdout.strip())
        except Exception: d = {"_raw": r.stdout[-400:]}
        sc[tag] = {"rc": r.returncode, "ok": d.get("ok"), "model": d.get("model"), "offline": d.get("offline"),
                   "checks": d.get("checks"), "n_checks": len(d.get("checks", [])),
                   "all_checks_ok": all(c.get("ok") for c in d.get("checks", [])),
                   "file_sha256": d.get("model", {}).get("file_sha256"), "content_sha256": d.get("model", {}).get("content_sha256"),
                   "my_file_sha256": sha(m), "my_bytes": m.stat().st_size,
                   "my_content_sha256": hashlib.sha256(open(m, "rb").read()[:-32]).hexdigest(),
                   "model_bytes_field": d.get("model", {}).get("model_bytes"), "params": d.get("model", {}).get("params")}
        c = sc[tag]
        res["models"][tag] = {"ok": c["ok"], "file_sha256": c["file_sha256"], "content_sha256": c["content_sha256"], "params": c["params"], "my_file_sha256": c["my_file_sha256"]}
        if not c["ok"] or r.returncode != 0: res["issues"].append(f"selfcheck {tag} not ok")
        if c["file_sha256"] != c["my_file_sha256"] or c["content_sha256"] != c["my_content_sha256"]:
            res["issues"].append(f"selfcheck {tag} hash mismatch")
        if not c["all_checks_ok"]: res["issues"].append(f"selfcheck {tag} has failing checks")
        if c["offline"] and (c["offline"].get("network_imports") or c["offline"].get("outbound_network_code") or c["offline"].get("listener")):
            res["issues"].append(f"selfcheck {tag} offline flags not clean")
    res["checks"]["selfcheck"] = sc
    # ---------- list-vocab ----------
    r = subprocess.run([str(cli), "-model", str(m128), "-list-vocab"], capture_output=True, text=True, cwd=str(WORK))
    try: lv = json.loads(r.stdout.strip())
    except Exception: lv = {}
    res["checks"]["list_vocab"] = {"rc": r.returncode, "ok": lv.get("ok"), "n_tokens": len(lv.get("tokens", [])), "max_tokens": lv.get("max_tokens"),
                                   "vocab_sha256": lv.get("vocab_sha256")}
    # ---------- CLI flags (no target/label/answer index) ----------
    r = subprocess.run([str(cli), "-h"], capture_output=True, text=True, cwd=str(WORK))
    helps = r.stdout + r.stderr
    flags = sorted(set(re.findall(r"^\s*-(\w+)", helps, re.M)))
    res["checks"]["cli_flags"] = flags
    forbidden = [f for f in flags if any(k in f.lower() for k in ("label", "target", "answer", "slot", "scene", "index", "data"))]
    if forbidden: res["issues"].append(f"forbidden CLI flags present: {forbidden}")
    # static source audit
    go_files = sorted((ROOT / "infer_go").rglob("*.go"))
    src = "\n".join(p.read_text(errors="replace") for p in go_files)
    res["checks"]["go_files"] = [str(p.relative_to(ROOT)) for p in go_files]
    pats = {"net_import": r'"net(/|")', "http": r"http\.", "scenes": r"scenes_", "images_dir": r"images12|images256", "labels_json": r"labels\.json", "results_dir": r"results/", "os_readfile": r"os\.ReadFile", "os_open": r"os\.Open"}
    hits = {}
    for k, pat in pats.items():
        hits[k] = len(re.findall(pat, src))
    res["checks"]["source_scan"] = hits
    if hits["net_import"]: res["issues"].append("Go source imports net/*")
    if hits["scenes"] or hits["images_dir"] or hits["labels_json"] or hits["results_dir"]:
        res["issues"].append(f"Go source references data/results artifacts: {hits}")
    # go list deps
    if (ROOT / "infer_go/go.mod").exists():
        r = subprocess.run(["go", "list", "-deps", "./cmd/h1cli"], cwd=str(ROOT / "infer_go"), capture_output=True, text=True)
        deps = [x for x in r.stdout.splitlines() if x.strip()]
        netdeps = [x for x in deps if x == "net" or x.startswith("net/")]
        res["checks"]["go_deps"] = {"rc": r.returncode, "n": len(deps), "net_deps": netdeps,
                                     "stdlib_only": all("." not in x.split("/")[0] for x in deps if x)}
        if netdeps: res["issues"].append(f"net deps: {netdeps}")
    # ---------- error handling ----------
    err_cases = [("", "empty"), ("   ", "whitespace"), ("猫", "unknown zh"), ("hello", "unknown en"), ("红色", "color only"), ("大", "func only"),
                 ("123", "digits"), ("!!!", "punct"), ("red", "color en only"), ("反色圆", "unsupported invert"), ("on blue background", "bg only")]
    err_res = []
    for p, note in err_cases:
        op = WORK / "err.png"
        if op.exists(): op.unlink()
        rc, d, _ = run(cli, m128, p, op)
        rec = {"prompt": p, "note": note, "rc": rc, "ok": d.get("ok"), "error": (d.get("error") or "")[:160], "png_written": op.exists()}
        ok = (rc == 1 and d.get("ok") is False and not op.exists() and bool(d.get("error")))
        rec["pass"] = ok
        if not ok: res["issues"].append(f"error case failed: {note} {rec}")
        err_res.append(rec)
    # missing prompt / missing model / bad ablate / corrupt models
    r = subprocess.run([str(cli), "-model", str(m128), "-out", str(WORK / "noprompt.png"), "-json"], capture_output=True, text=True, cwd=str(WORK))
    try: d = json.loads(r.stdout.strip())
    except Exception: d = {}
    rec = {"case": "missing prompt", "rc": r.returncode, "ok": d.get("ok"), "error": (d.get("error") or "")[:100], "png_written": (WORK / "noprompt.png").exists()}
    rec["pass"] = rec["rc"] == 1 and rec["ok"] is False and not rec["png_written"]; err_res.append(rec)
    if not rec["pass"]: res["issues"].append("missing prompt case failed")
    r = subprocess.run([str(cli), "-model", str(WORK / "nope.h1m"), "-prompt", "红色圆形", "-out", str(WORK / "nope.png"), "-json"], capture_output=True, text=True, cwd=str(WORK))
    try: d = json.loads(r.stdout.strip())
    except Exception: d = {}
    rec = {"case": "missing model", "rc": r.returncode, "ok": d.get("ok"), "error": (d.get("error") or "")[:100]}
    rec["pass"] = rec["rc"] == 1 and rec["ok"] is False; err_res.append(rec)
    if not rec["pass"]: res["issues"].append("missing model case failed")
    rc, d, _ = run(cli, m128, "红色圆形", WORK / "badablate.png", ablate="bogus")
    rec = {"case": "invalid ablate", "rc": rc, "ok": d.get("ok"), "error": (d.get("error") or "")[:100], "png_written": (WORK / "badablate.png").exists()}
    rec["pass"] = rc == 1 and d.get("ok") is False and not rec["png_written"]; err_res.append(rec)
    if not rec["pass"]: res["issues"].append("invalid ablate case failed")
    # corrupt model copies
    raw = m128.read_bytes()
    corrupt = {}
    for name, data in (("truncated", raw[:len(raw) // 2]), ("bad_trailer", raw[:-32] + bytes([raw[-32] ^ 0xFF]) + raw[-31:]),
                       ("bad_magic", b"XXXX" + raw[4:]), ("nonfinite", None)):
        if data is None:
            # mutate one weight float to NaN: find weights start via manifest len
            import struct
            ml = struct.unpack_from("<I", raw, 8)[0]; vl = struct.unpack_from("<I", raw, 12)[0]
            off = 64 + ml + vl
            b = bytearray(raw); b[off:off + 4] = np.array([np.nan], dtype="<f4").tobytes(); data = bytes(b)
        cp = WORK / f"corrupt_{name}.h1m"; cp.write_bytes(data)
        r = subprocess.run([str(cli), "-model", str(cp), "-prompt", "红色圆形", "-out", str(WORK / f"c_{name}.png"), "-json"], capture_output=True, text=True, cwd=str(WORK))
        try: d = json.loads(r.stdout.strip())
        except Exception: d = {}
        rec = {"case": f"corrupt {name}", "rc": r.returncode, "ok": d.get("ok"), "error": (d.get("error") or "")[:120], "png_written": (WORK / f"c_{name}.png").exists()}
        rec["pass"] = rec["rc"] == 1 and rec["ok"] is False and not rec["png_written"]
        if not rec["pass"]: res["issues"].append(f"corrupt model {name} not rejected: {rec}")
        err_res.append(rec)
    res["checks"]["errors"] = err_res
    # long prompt truncation: 20 tokens, shape beyond 16 -> error; shape within -> ok with <=16 tokens
    long_ok = "红色圆形" + "和" * 10 + "蓝色方块" + "和" * 10  # tokens: 红色,圆形 + 10*和 + 蓝色,方块... 16 cut
    rc, d, _ = run(cli, m128, long_ok, WORK / "long1.png")
    res["checks"]["long_prompt"] = {"prompt": long_ok, "rc": rc, "ok": d.get("ok"), "n_tokens": len(d.get("tokens", [])), "tokens": [t["text"] for t in d.get("tokens", [])]}
    if d.get("ok") and len(d.get("tokens", [])) > 16: res["issues"].append("long prompt >16 tokens")
    # ---------- determinism ----------
    det_prompts = ["红色圆形", "红色圆形在蓝色背景上", "两个蓝色星形", "red circle", "红色圆形和蓝色三角"]
    det = []
    for i, p in enumerate(det_prompts):
        a = WORK / f"det_a_{i}.png"; b = WORK / f"det_b_{i}.png"; c = WORK / f"det_c_{i}.png"; e = WORK / f"det_e_{i}.png"
        rc1, d1, _ = run(cli, m128, p, a, debug=True)
        rc2, d2, _ = run(cli, m128, p, b, debug=True, cwd="/tmp")
        rc3, d3, _ = run(cli, m128, p, c, debug=False)
        rc4, d4, _ = run(cli, m128, p, e, debug=True, seed=7)
        same = sha(a) == sha(b) == sha(c) == sha(e)
        rec = {"prompt": p, "same_across_runs_cwd_debug_seed": same, "sha": sha(a), "png_bytes": a.stat().st_size}
        if not same: res["issues"].append(f"non-deterministic output for {p}")
        det.append(rec)
    res["checks"]["determinism"] = det
    # ---------- content addressing: permute_memory ----------
    ca_prompts = ["红色圆形", "红色圆形在蓝色背景上", "两个蓝色星形", "red circle", "红色圆形和蓝色三角", "左边是红色圆形右边是蓝色三角", "黑背景上的蓝心形"]
    perm_res = []
    for p in ca_prompts:
        p0 = WORK / "ca_full.png"
        rc, d0, _ = run(cli, m128, p, p0, ablate="none")
        base = sha(p0); base_canvas = d0.get("canvas_sha256")
        for seed in (0, 1, 42):
            pp = WORK / f"ca_perm_{seed}.png"
            rc, dp, _ = run(cli, m128, p, pp, ablate="permute_memory", seed=seed)
            same_png = (sha(pp) == base)
            same_canvas = (dp.get("canvas_sha256") == base_canvas)
            # retrieval: weights/cos equal, slots permuted
            q0 = d0.get("retrieval", {}).get("queries", []); qp = dp.get("retrieval", {}).get("queries", [])
            w_ok = c_ok = s_diff = True
            for a, b in zip(q0, qp):
                wa = [t["weight"] for t in a["top"]]; wb = [t["weight"] for t in b["top"]]
                ca = [t["cosine"] for t in a["top"]]; cb = [t["cosine"] for t in b["top"]]
                if sorted(wb) != sorted(wa): w_ok = False
                if sorted(cb) != sorted(ca): c_ok = False
                if [t["slot"] for t in a["top"]] == [t["slot"] for t in b["top"]]: s_diff = False
            rec = {"prompt": p, "seed": seed, "png_identical": same_png, "canvas_sha_identical": same_canvas,
                   "weights_multiset_equal": w_ok, "cos_multiset_equal": c_ok, "slots_changed": s_diff}
            if not same_png: res["issues"].append(f"permute_memory changed output: {p} seed={seed}")
            perm_res.append(rec)
    res["checks"]["permute_memory"] = perm_res
    # ---------- ablations: routing / sparse / fixed ----------
    abl_prompts = ["红色圆形", "红色圆形在蓝色背景上", "红色圆形和蓝色三角", "左边是红色圆形右边是蓝色三角", "on blue background, a red circle"]
    abl = {}
    for ab in ("none", "no_exec", "random_routing", "fixed_routing", "sparse", "no_memory", "random_retrieval", "broken_compress",
               "no_pair", "shuffled_pair", "fixed_pair", "permute_memory"):
        rows = []
        for p in abl_prompts:
            op = WORK / f"abl_{ab}_{abl_prompts.index(p)}.png"
            rc, d, _ = run(cli, m128, p, op, ablate=ab, seed=0)
            rows.append({"prompt": p, "rc": rc, "ok": d.get("ok"), "sha": sha(op) if op.exists() else None,
                         "routing": d.get("routing"), "retrieval": d.get("retrieval"), "pairing": d.get("pairing"),
                         "canvas_sha256": d.get("canvas_sha256"), "state": d.get("state")})
        abl[ab] = rows
    res["checks"]["ablations"] = {"prompts": abl_prompts, "rows": {k: [{"prompt": r["prompt"], "ok": r["ok"], "sha": r["sha"]} for r in v] for k, v in abl.items()}}
    # fixed routing content-independent?
    fr = [r["routing"]["steps"] for r in abl["fixed_routing"] if r["ok"]]
    fixed_same = True
    for sa in fr:
        for sb in fr:
            for a, b in zip(sa, sb):
                if len(a["dim_weights"]) != len(b["dim_weights"]):
                    fixed_same = False; continue
                if any(abs(a["dim_weights"][i] - b["dim_weights"][i]) >= 1e-9 or abs(a["rot_weights"][i] - b["rot_weights"][i]) >= 1e-9 for i in range(len(a["dim_weights"]))):
                    fixed_same = False
    res["checks"]["fixed_routing_content_independent"] = fixed_same
    # sparse: effective <=2 nonzero, sum 1
    sp = [r["routing"]["steps"] for r in abl["sparse"] if r["ok"]]
    sp_ok = True
    for steps in sp:
        for s in steps:
            nz = [v for v in s["effective"] if abs(v) > 1e-7]
            if len(nz) > 2 or abs(sum(s["effective"]) - 1.0) > 1e-4: sp_ok = False
    res["checks"]["sparse_top2_ok"] = sp_ok
    if not sp_ok: res["issues"].append("sparse routing not top-2/renormalized")
    # random routing deterministic across seeds/runs & differs by seed
    for ab in ("random_routing", "random_retrieval"):
        shas = {}
        for seed in (0, 1):
            op = WORK / f"rnd_{ab}_{seed}.png"
            rc, d, _ = run(cli, m128, "红色圆形和蓝色三角", op, ablate=ab, seed=seed)
            shas[seed] = sha(op)
        res["checks"][f"{ab}_seed_effect"] = {"seed0": shas[0], "seed1": shas[1], "differs": shas[0] != shas[1]}
    # routing sums / entropy
    full_steps = abl["none"][0]["routing"]["steps"]
    sums_ok = all(abs(sum(s["dim_weights"]) - 1) < 1e-5 and abs(sum(s["rot_weights"]) - 1) < 1e-5 and abs(sum(s["effective"]) - 1) < 1e-4 for s in full_steps)
    res["checks"]["routing_distributions_sum_to_1"] = sums_ok
    # single-object no_pair == full; pair changes; bg fixed_pair changes
    def same(ab, i): return abl[ab][i]["sha"] == abl["none"][i]["sha"]
    res["checks"]["no_pair_single_unchanged"] = {"红色圆形": same("no_pair", 0), "红色圆形在蓝色背景上": same("no_pair", 1)}
    res["checks"]["pairing_ablation_changes"] = {"pair_no_pair": not same("no_pair", 2), "pair_shuffled": not same("shuffled_pair", 2),
                                                 "wordorder_shuffled": not same("shuffled_pair", 3), "bg_fixed_pair": not same("fixed_pair", 1),
                                                 "bg_no_pair": not same("no_pair", 1), "wordorder_fixed": not same("fixed_pair", 3)}
    # ---------- state accounting / no target leakage runtime ----------
    st = {}
    for p in ("红色圆形", "红色圆形在蓝色背景上", "红色圆形和蓝色三角", "左边是红色圆形右边是蓝色三角"):
        rc, d, _ = run(cli, m128, p, WORK / "st.png")
        st[p] = d.get("state")
    res["checks"]["state_by_prompt"] = st
    if any(v.get("raw_bytes") != 19200 or v.get("compressed_bytes") != 3840 or v.get("memory_bytes") != 61440 for v in st.values() if v):
        res["issues"].append("state byte accounting mismatch")
    # strace run (if available) to prove no data/target files read
    strace = shutil.which("strace")
    if strace:
        op = WORK / "strace.png"
        r = subprocess.run([strace, "-f", "-e", "trace=%file", "-o", str(WORK / "strace.txt"), str(cli),
                            "-model", str(m128), "-prompt", "红色圆形", "-out", str(op), "-json"], capture_output=True, text=True, cwd=str(WORK))
        tr = (WORK / "strace.txt").read_text(errors="replace") if (WORK / "strace.txt").exists() else ""
        opened = sorted(set(re.findall(r'openat\([^,]+, "([^"]+)"', tr)))
        bad_open = [x for x in opened if "/hydrogen_h1/data" in x or "/hydrogen_h1/results" in x or "/tesseract_img" in x or x.endswith("scenes_test.jsonl")]
        res["checks"]["strace"] = {"opened_files": opened, "bad_reads": bad_open, "n_opened": len(opened)}
        if bad_open: res["issues"].append(f"CLI read data/target files: {bad_open}")
    else:
        res["observations"].append("strace not installed; runtime file-access trace UNRUN")
    # wrong prompt / follow-wrong-prompt
    scenes = [json.loads(l) for l in open(ROOT / "data/scenes_test.jsonl")]
    by_id = {s["id"]: s for s in scenes}
    pair_pairs = [("t0000", "t0130"), ("t0001", "t0131"), ("t0095", "t0170"), ("t0200", "t0260"), ("t0235", "t0299")]
    wp = []
    for a_id, b_id in pair_pairs:
        A, B = by_id[a_id], by_id[b_id]
        pa = next(p for p in A["prompts"] if p["lang"] == "zh")["text"]
        pb = next(p for p in B["prompts"] if p["lang"] == "zh")["text"]
        oa = WORK / "wp_a.png"; ob = WORK / "wp_b.png"; ow = WORK / "wp_wrong.png"
        run(cli, m128, pa, oa); run(cli, m128, pb, ob)
        # wrong prompt on A = pb (explicitly run again to ow; same command as B -> identical output)
        run(cli, m128, pb, ow)
        ta = img(ROOT / A["targets"]["128"]); tb = img(ROOT / B["targets"]["128"])
        ia = img(oa); ib = img(ob); iw = img(ow)
        r = {"A": a_id, "B": b_id, "prompt_A": pa, "prompt_B": pb, "wrong_output_equals_B_output": sha(ob) == sha(ow),
             "psnr_own_A": round(psnr_u8(ia, ta), 2), "psnr_wrong_to_A": round(psnr_u8(iw, ta), 2),
             "psnr_own_B": round(psnr_u8(ib, tb), 2), "psnr_wrong_to_B": round(psnr_u8(iw, tb), 2),
             "psnr_Boutput_to_A": round(psnr_u8(ib, ta), 2)}
        wp.append(r)
    res["checks"]["wrong_prompt"] = wp
    if any(not x["wrong_output_equals_B_output"] for x in wp): res["issues"].append("wrong prompt output not identical to B output")
    res["checks"]["wrong_prompt_drops_expected_target"] = all(x["psnr_wrong_to_A"] < x["psnr_own_A"] for x in wp)
    # selfcheck/bench
    r = subprocess.run([str(cli), "-model", str(m128), "-bench", "-prompt", "红色圆形", "-reps", "2", "-warmup", "1"], capture_output=True, text=True, cwd=str(WORK))
    try: bd = json.loads(r.stdout.strip())
    except Exception: bd = {"_raw": r.stdout[-300:]}
    res["checks"]["bench"] = {"rc": r.returncode, "ok": bd.get("ok"), "keys": sorted(bd.keys()), "gen_ms": bd.get("gen_ms"), "peak_rss_kb": bd.get("peak_rss_kb")}
    with open(OUT / "cli_audit.json", "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("issues", "observations", "checks")}, indent=1, ensure_ascii=False)[:6000])
    return 0 if not res["issues"] else 1

if __name__ == "__main__":
    sys.exit(main())
