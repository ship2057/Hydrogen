#!/usr/bin/env python3
"""Independent replay: Go CLI outputs vs independent numpy reference (h1_ref.py).

Usage: python3 replay.py --cli ... --model ... --prompts prompts.jsonl|prompts_open.json \
         [--ablate none] [--seed 0] [--tag 128_full] [--limit N] [--out-dir verify/out/replay]
"""
import argparse, csv, hashlib, json, math, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path("/home/ship-2057/dsh-space/tai/hydrogen_h1")
sys.path.insert(0, str(ROOT / "verify/scripts"))
import h1_ref
import h1m

OBS = {"pad_evidence": "model", "pair_mode": "go", "exec_mode": "sync"}  # training parity + Go ablation semantics

def psnr_u8(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10.0 * math.log10(255.0 * 255.0 / mse)

def load_prompts(path):
    p = Path(path)
    if p.suffix == ".jsonl":
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [{"prompt": x} for x in json.loads(p.read_text(encoding="utf-8"))]

def run_cli(cli, model, prompt, out_png, ablate, seed, workdir, timeout=180):
    out_png.parent.mkdir(parents=True, exist_ok=True)
    if out_png.exists(): out_png.unlink()
    cmd = [str(cli), "-model", str(model), "-prompt", prompt, "-out", str(out_png), "-json", "-debug",
           "-ablate", ablate, "-seed", str(seed)]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(workdir), capture_output=True, text=True, timeout=timeout)
    ms = (time.time() - t0) * 1000.0
    d = {}
    try:
        s = r.stdout.strip()
        d = json.loads(s)
    except Exception:
        for line in reversed(r.stdout.strip().splitlines()):
            try:
                d = json.loads(line); break
            except Exception:
                pass
    return r.returncode, d, ms, r.stderr[-500:]

def compare_one(ref, prompt, rc, g, png_path, want_debug=True):
    rec = {"prompt": prompt, "rc": rc, "ok": bool(g.get("ok"))}
    ids, err = ref.tok.validate_prompt(prompt)
    if err is not None:
        rec["expected_error"] = err
        rec["go_error"] = g.get("error", "")
        rec["error_consistent"] = (not rec["ok"]) and rc != 0 and ("no known" in rec["go_error"] or "empty" in rec["go_error"])
        rec["png_written"] = png_path.exists()
        return rec
    if not rec["ok"]:
        rec["error"] = g.get("error", "go returned ok=false for valid prompt")
        return rec
    ablate = g.get("ablate", "none")
    seed = int(g.get("seed", 0))
    r = ref.forward(prompt, ablate=None if ablate == "none" else ablate, seed=seed,
                    semantics="go", pad_evidence=OBS["pad_evidence"], pair_mode=OBS["pair_mode"],
                    exec_mode=OBS.get("exec_mode", "sync"))
    # layout (optional debug field)
    if "layout" in g:
        gl = g["layout"]
        rec["layout"] = {"go": gl, "ref": r.get("layout"), "match": (gl == r.get("layout"))}
    # tokens
    g_ids = [t["id"] for t in g.get("tokens", [])]
    rec["tokens_match"] = (g_ids == r["token_ids"]) and ([t["text"] for t in g.get("tokens", [])] == r["tokens"])
    # pixels
    im = np.asarray(Image.open(png_path).convert("RGB"), dtype=np.uint8)
    ref_img = r["image"].transpose(1, 2, 0)  # H,W,3
    ref_q = np.clip(np.floor(ref_img.astype(np.float64) * 255.0 + 0.5), 0, 255).astype(np.int64)
    diff = np.abs(ref_q - im.astype(np.int64))
    rec["pixel"] = {
        "max_abs_diff_lsb": int(diff.max()),
        "mean_abs_diff_lsb": round(float(diff.mean()), 4),
        "mismatch_pixels": int((diff > 0).sum()),
        "pixels_gt1_lsb": int((diff > 1).sum()),
        "pixels_gt2_lsb": int((diff > 2).sum()),
        "pct_pixels_le1_lsb": round(100.0 * float((diff <= 1).sum()) / diff.size, 4),
        "psnr_u8_db": round(psnr_u8(im, np.clip(ref_q, 0, 255).astype(np.uint8)), 3),
        "total_pixels": int(diff.size),
    }
    fdiff = np.abs(ref_img.astype(np.float64) * 255.0 - im.astype(np.float64))
    rec["pixel"]["max_abs_diff_float255"] = round(float(fdiff.max()), 4)
    # state
    st = g.get("state", {})
    exp_mem = 48 * (64 + 256) * 4 if ref.use_memory else 0
    exp_raw = ref.raw_dim * 4 + 11 * 8 * 8 * 4
    exp_comp = (ref.z_dim * 4 + 11 * 8 * 8 * 4) if ref.use_compress else exp_raw
    rec["state"] = {"go": st, "expected": {"memory_bytes": exp_mem, "raw_bytes": exp_raw, "compressed_bytes": exp_comp},
                    "match": st.get("memory_bytes") == exp_mem and st.get("raw_bytes") == exp_raw and st.get("compressed_bytes") == exp_comp}
    if not want_debug or not any(k in g for k in ("retrieval", "pairing", "routing", "canvas")):
        return rec
    Q = r["Q"]
    # retrieval (Go lists Q actual queries; ref sinks has 8 when padding parity)
    if g.get("retrieval") is not None:
        rq = g["retrieval"]["queries"]
        q_ok = len(rq) == Q
        dq = 0.0; dcos = 0.0; dw = 0.0; slots_ok = True
        for qi, gq in enumerate(rq):
            rs = r["ret"]["sinks"][qi]
            if [t["slot"] for t in gq["top"]] != rs["slot"]: slots_ok = False
            if len(gq.get("q", [])) == len(r["ret"]["q"][qi]):
                dq = max(dq, float(np.abs(np.array(gq["q"], dtype=np.float64) - r["ret"]["q"][qi]).max()))
            for j, t in enumerate(gq["top"]):
                dcos = max(dcos, abs(float(t["cosine"]) - rs["cos"][j]))
                dw = max(dw, abs(float(t["weight"]) - rs["weight"][j]))
        rec["retrieval"] = {"go_queries": len(rq), "ref_queries": Q, "count": g["retrieval"].get("count"),
                            "q_len_ok": q_ok, "slots_match": slots_ok, "q_maxdiff": dq, "cos_maxdiff": dcos, "weight_maxdiff": dw}
    # pairing
    if g.get("pairing") is not None:
        gp = g.get("pairing", [])
        p_ok = len(gp) == Q; dprob = 0.0; pair_slots = True; pair_ti = True
        for qi, p in enumerate(gp):
            a = int(r["obj_sel"][qi]); b = bool(r["bg_sel"][qi])
            if int(p["obj_slot"]) != a or bool(p["is_bg"]) != b: pair_slots = False
            if int(p["token_index"]) != int(r["content_pos"][qi]): pair_ti = False
            op = h1_ref.softmax(r["pair_obj_logits"][qi].astype(np.float64))
            bp = h1_ref.softmax(r["pair_bg_logits"][qi].astype(np.float64))
            dprob = max(dprob, float(np.abs(np.array(p["obj_prob"]) - op).max()), float(np.abs(np.array(p["bg_prob"]) - bp).max()))
        rec["pairing"] = {"go_len": len(gp), "ref_len": Q, "slots_match": pair_slots and p_ok, "token_index_match": pair_ti,
                          "prob_maxdiff": dprob}
    # routing
    if g.get("routing") is not None:
        gr = g.get("routing", {}).get("steps", [])
        r_ok = len(gr) == ref.T; dd = dwr = deff = 0.0; active_ok = True
        for t, s in enumerate(gr):
            dd = max(dd, float(np.abs(np.array(s["dim_weights"]) - r["qw"][t]).max()))
            dwr = max(dwr, float(np.abs(np.array(s["rot_weights"]) - r["rw"][t]).max()))
            deff = max(deff, float(np.abs(np.array(s["effective"]) - r["eff"][t]).max()))
            go_act = list(s.get("active", []))
            if go_act != h1_ref.go_top2(r["eff"][t]) and go_act != h1_ref.go_top2(np.asarray(r["eff"][t], dtype=np.float32).astype(np.float64)):
                sv = sorted(r["eff"][t], reverse=True)
                if len(sv) < 3 or (sv[1] - sv[2]) > 1e-5:
                    active_ok = False
        rec["routing"] = {"steps": len(gr), "dim_maxdiff": dd, "rot_maxdiff": dwr, "eff_maxdiff": deff, "active_match": active_ok}
    # canvas
    if g.get("canvas") is not None:
        gc = np.array(g.get("canvas", []), dtype=np.float64)
        rc = r["canvas"].reshape(-1).astype(np.float64)
        rec["canvas"] = {"len_go": len(gc), "len_ref": len(rc), "maxdiff": float(np.abs(gc - rc).max()) if len(gc) == len(rc) else None,
                         "sha_match": g.get("canvas_sha256") == ref.canvas_sha256(r["canvas"]),
                         "sha_note": "sha over float32; ref is float64 -> mismatch at rounding boundaries is expected; see maxdiff"}
    return rec

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", default=str(ROOT / "infer_go/bin/h1cli-linux-amd64"))
    ap.add_argument("--model", default=str(ROOT / "infer_go/models/h1_128.h1m"))
    ap.add_argument("--prompts", default=str(ROOT / "verify/out/prompts_open.json"))
    ap.add_argument("--ablate", default="none")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="128_full")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", default=str(ROOT / "verify/out/replay"))
    ap.add_argument("--no-debug", action="store_true")
    ap.add_argument("--exec-mode", default="sync", choices=["sync", "async"])
    args = ap.parse_args()
    OBS["exec_mode"] = args.exec_mode
    args.cli = str(Path(args.cli).resolve()); args.model = str(Path(args.model).resolve()); args.prompts = str(Path(args.prompts).resolve())
    outdir = (Path(args.out_dir) / args.tag).resolve()
    pngdir = outdir / "png"; workdir = outdir / "workdir"
    if outdir.exists() and args.tag.endswith("_fresh"):
        shutil.rmtree(outdir)
    pngdir.mkdir(parents=True, exist_ok=True)
    workdir.mkdir(parents=True, exist_ok=True)
    # empty cwd proves CLI reads no data/targets from workspace
    for f in workdir.iterdir(): f.unlink()
    d, params = h1m.load_canonical(args.model)
    cfg = d["manifest"]["config"]
    ref = h1_ref.H1Ref(params, cfg, d["vocab"], dtype=np.float64)
    prompts = load_prompts(args.prompts)
    if args.limit: prompts = prompts[:args.limit]
    rows = []
    t0 = time.time()
    for i, item in enumerate(prompts):
        prompt = item["prompt"]
        png = pngdir / f"{i:04d}.png"
        rc, g, ms, err = run_cli(args.cli, args.model, prompt, png, args.ablate, args.seed, workdir)
        try:
            rec = compare_one(ref, prompt, rc, g, png, want_debug=not args.no_debug)
        except Exception as e:
            rec = {"prompt": prompt, "rc": rc, "ok": bool(g.get("ok")), "compare_error": f"{type(e).__name__}: {e}"}
        rec["index"] = i; rec["go_ms"] = round(ms, 1); rec["scene_id"] = item.get("scene_id"); rec["lang"] = item.get("lang")
        rec["expected_target"] = item.get("targets")
        rows.append(rec)
        if (i + 1) % 25 == 0:
            print(f"[{args.tag}] {i+1}/{len(prompts)} elapsed={time.time()-t0:.1f}s", flush=True)
    with open(outdir / "details.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # summary over valid generations
    gen = [r for r in rows if r.get("ok") and "pixel" in r]
    errs = [r for r in rows if "expected_error" in r]
    bad = [r for r in rows if ("compare_error" in r) or (r.get("ok") and "pixel" not in r)]
    summary = {"tag": args.tag, "ablate": args.ablate, "seed": args.seed, "model": args.model, "cli": args.cli,
               "n_prompts": len(rows), "n_generated": len(gen), "n_expected_errors": len(errs), "n_compare_errors": len(bad),
               "elapsed_s": round(time.time() - t0, 1)}
    if gen:
        md = [r["pixel"]["max_abs_diff_lsb"] for r in gen]
        p1 = [r["pixel"]["pct_pixels_le1_lsb"] for r in gen]
        ps = [r["pixel"]["psnr_u8_db"] for r in gen]
        tot = sum(r["pixel"]["total_pixels"] for r in gen)
        mism = sum(r["pixel"]["mismatch_pixels"] for r in gen)
        g1 = sum(r["pixel"]["pixels_gt1_lsb"] for r in gen)
        g2 = sum(r["pixel"]["pixels_gt2_lsb"] for r in gen)
        summary["pixel"] = {
            "worst_max_abs_diff_lsb": int(max(md)),
            "mean_of_max_abs_diff_lsb": round(float(np.mean(md)), 4),
            "pixels_total": tot, "mismatch_pixels": mism, "mismatch_pct": round(100.0 * mism / tot, 4),
            "pixels_gt1_lsb": g1, "pct_pixels_le1_lsb": round(100.0 * (tot - g1) / tot, 5),
            "pixels_gt2_lsb": g2,
            "psnr_u8_min": round(float(np.min(ps)), 3), "psnr_u8_mean": round(float(np.mean(ps)), 3),
            "prompts_with_maxdiff_gt2": int(sum(1 for x in md if x > 2)),
            "prompts_with_maxdiff_gt1": int(sum(1 for x in md if x > 1)),
            "prompts_with_zero_mismatch": int(sum(1 for r in gen if r["pixel"]["mismatch_pixels"] == 0)),
        }
    if not args.no_debug:
        dbg = [r for r in gen if "retrieval" in r]
        if dbg:
            summary["debug"] = {
                "tokens_all_match": all(r.get("tokens_match") for r in gen),
                "retrieval_count_ok": all(r["retrieval"]["q_len_ok"] for r in dbg),
                "retrieval_slots_all_match": all(r["retrieval"]["slots_match"] for r in dbg),
                "retrieval_q_maxdiff": max(r["retrieval"]["q_maxdiff"] for r in dbg),
                "retrieval_cos_maxdiff": max(r["retrieval"]["cos_maxdiff"] for r in dbg),
                "retrieval_weight_maxdiff": max(r["retrieval"]["weight_maxdiff"] for r in dbg),
                "pairing_slots_all_match": all(r["pairing"]["slots_match"] for r in dbg),
                "pairing_prob_maxdiff": max(r["pairing"]["prob_maxdiff"] for r in dbg),
                "routing_steps_ok": all(r["routing"]["steps"] == ref.T for r in dbg),
                "routing_dim_maxdiff": max(r["routing"]["dim_maxdiff"] for r in dbg),
                "routing_rot_maxdiff": max(r["routing"]["rot_maxdiff"] for r in dbg),
                "routing_eff_maxdiff": max(r["routing"]["eff_maxdiff"] for r in dbg),
                "routing_active_all_match": all(r["routing"]["active_match"] for r in dbg),
                "canvas_maxdiff": max(r["canvas"]["maxdiff"] for r in dbg if r["canvas"]["maxdiff"] is not None),
                "canvas_sha_all_match": all(r["canvas"]["sha_match"] for r in dbg),
                "state_all_match": all(r["state"]["match"] for r in dbg),
            }
    summary["bad_examples"] = [{"prompt": r["prompt"], "error": r.get("compare_error") or r.get("error")} for r in bad[:5]]
    summary["expected_error_consistent"] = all(r.get("error_consistent", False) for r in errs)
    with open(outdir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
