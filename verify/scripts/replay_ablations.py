#!/usr/bin/env python3
"""Replay audit for all documented Go inference ablations and trained variants."""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path("/home/ship-2057/dsh-space/tai/hydrogen_h1")
sys.path.insert(0, str(ROOT / "verify/scripts"))
import replay as R
import h1_ref, h1m

OPEN_PROMPTS = ["红色圆形", "红色圆形在蓝色背景上", "两个蓝色星形", "red circle", "红色圆形和蓝色三角",
                "左边是红色圆形右边是蓝色三角", "黑背景上的蓝心形", "红色圆形在左边", "on blue background, a red circle",
                "大绿色方块", "粉背景上的绿色方形", "白背景上的红色圆和黄三角形", "圆", "红色圆形和蓝色方块和绿色三角"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", default=str(ROOT / "infer_go/bin/h1cli-linux-amd64"))
    ap.add_argument("--model128", default=str(ROOT / "infer_go/models/h1_128.h1m"))
    ap.add_argument("--out-dir", default=str(ROOT / "verify/out/replay_ablations"))
    ap.add_argument("--variants", default="no_mem,no_comp,mlp_only")
    ap.add_argument("--ablations", default="no_exec,random_routing,fixed_routing,sparse,no_memory,random_retrieval,broken_compress,no_pair,shuffled_pair,fixed_pair,permute_memory")
    args = ap.parse_args()
    outdir = Path(args.out_dir).resolve(); outdir.mkdir(parents=True, exist_ok=True)
    args.cli = str(Path(args.cli).resolve()); args.model128 = str(Path(args.model128).resolve())
    work = outdir / "workdir"; work.mkdir(exist_ok=True)
    summary = {"ablations": {}, "variants": {}, "issues": []}
    # full model ablations
    d, params = h1m.load_canonical(args.model128)
    ref = h1_ref.H1Ref(params, d["manifest"]["config"], d["vocab"])
    for ab in [a.strip() for a in args.ablations.split(",") if a.strip()]:
        rows = []
        for seed in (0, 1):
            pngdir = outdir / f"abl_{ab}_s{seed}"; pngdir.mkdir(exist_ok=True)
            for i, p in enumerate(OPEN_PROMPTS):
                png = pngdir / f"{i:02d}.png"
                rc, g, ms, err = R.run_cli(args.cli, args.model128, p, png, ab, seed, work)
                rec = R.compare_one(ref, p, rc, g, png)
                rec["seed"] = seed; rec["ablate"] = ab
                rows.append(rec)
        gen = [r for r in rows if r.get("ok") and "pixel" in r]
        tot = sum(r["pixel"]["total_pixels"] for r in gen); mism = sum(r["pixel"]["mismatch_pixels"] for r in gen)
        g1 = sum(r["pixel"]["pixels_gt1_lsb"] for r in gen); g2 = sum(r["pixel"]["pixels_gt2_lsb"] for r in gen)
        dbg = [r for r in gen if "retrieval" in r or "routing" in r]
        s = {"n": len(rows), "n_generated": len(gen), "worst_max_abs_diff_lsb": max([r["pixel"]["max_abs_diff_lsb"] for r in gen], default=None),
             "pixels_total": tot, "mismatch_pixels": mism, "pct_pixels_le1_lsb": round(100.0 * (tot - g1) / tot, 5) if tot else None,
             "pixels_gt2_lsb": g2,
             "all_tokens_match": all(r.get("tokens_match") for r in gen),
             "retrieval_slots_all_match": all(r["retrieval"]["slots_match"] for r in gen if "retrieval" in r),
             "pairing_slots_all_match": all(r["pairing"]["slots_match"] for r in gen if "pairing" in r),
             "routing_active_all_match": all(r["routing"]["active_match"] for r in gen if "routing" in r),
             "routing_eff_maxdiff": max([r["routing"]["eff_maxdiff"] for r in gen if "routing" in r], default=None),
             "canvas_sha_all_match": all(r["canvas"]["sha_match"] for r in gen if "canvas" in r),
             "canvas_maxdiff": max([r["canvas"]["maxdiff"] for r in gen if "canvas" in r and r["canvas"]["maxdiff"] is not None], default=None),
             "errors": [r for r in rows if "compare_error" in r][:2]}
        summary["ablations"][ab] = s
        print(f"[ablate {ab}] worst={s['worst_max_abs_diff_lsb']} mism={mism}/{tot} dbg_ok={s['retrieval_slots_all_match']},{s['pairing_slots_all_match']},{s['routing_active_all_match']},{s['canvas_sha_all_match']}", flush=True)
    # trained variants
    for var in [v.strip() for v in args.variants.split(",") if v.strip()]:
        mpath = ROOT / f"infer_go/models/h1_128_{var}.h1m"
        if not mpath.exists():
            summary["variants"][var] = {"missing": str(mpath)}; summary["issues"].append(f"missing variant model {mpath}"); continue
        dv, pv = h1m.load_canonical(mpath)
        rv = h1_ref.H1Ref(pv, dv["manifest"]["config"], dv["vocab"])
        rows = []
        pngdir = outdir / f"var_{var}"; pngdir.mkdir(exist_ok=True)
        for i, p in enumerate(OPEN_PROMPTS):
            png = pngdir / f"{i:02d}.png"
            rc, g, ms, err = R.run_cli(args.cli, mpath, p, png, "none", 0, work)
            rec = R.compare_one(rv, p, rc, g, png)
            rec["variant"] = var; rows.append(rec)
        gen = [r for r in rows if r.get("ok") and "pixel" in r]
        tot = sum(r["pixel"]["total_pixels"] for r in gen); g1 = sum(r["pixel"]["pixels_gt1_lsb"] for r in gen)
        s = {"n": len(rows), "n_generated": len(gen), "worst_max_abs_diff_lsb": max([r["pixel"]["max_abs_diff_lsb"] for r in gen], default=None),
             "pixels_total": tot, "mismatch_pixels": sum(r["pixel"]["mismatch_pixels"] for r in gen), "pct_pixels_le1_lsb": round(100.0 * (tot - g1) / tot, 5) if tot else None,
             "all_tokens_match": all(r.get("tokens_match") for r in gen),
             "retrieval_slots_all_match": all(r["retrieval"]["slots_match"] for r in gen if "retrieval" in r),
             "canvas_sha_all_match": all(r["canvas"]["sha_match"] for r in gen if "canvas" in r),
             "state_all_match": all(r["state"]["match"] for r in gen if "state" in r),
             "state_go_sample": gen[0]["state"]["go"] if gen else None,
             "errors": [r for r in rows if "compare_error" in r][:2]}
        summary["variants"][var] = s
        print(f"[variant {var}] worst={s['worst_max_abs_diff_lsb']} mism={s['mismatch_pixels']}/{tot} state_ok={s['state_all_match']}", flush=True)
    json.dump(summary, open(outdir / "summary.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=1, ensure_ascii=False))

if __name__ == "__main__":
    main()
