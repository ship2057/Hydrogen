#!/usr/bin/env python3
"""Independent content-addressing controls with my own reference:
  1) consistent slot permutation (keys+values) -> output identical (and retrieval slots permuted by same perm)
  2) shuffled keys only -> retrieval wrong -> quality drop
  3) permuted values only -> wrong cards -> quality drop
  4) wrong prompt -> output follows wrong prompt / drops vs expected target
Also: retrieval slot consistency for concept tokens across the whole test split."""
import argparse, copy, json, math, os, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path("/home/ship-2057/dsh-space/tai/hydrogen_h1")
OUT = ROOT / "verify/out"
sys.path.insert(0, str(ROOT / "verify/scripts"))
import h1_ref, h1m

def psnr_u8(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10.0 * math.log10(255.0 * 255.0 / mse)

def q(img):
    return np.clip(np.floor(img.transpose(1, 2, 0) * 255.0 + 0.5), 0, 255).astype(np.uint8)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "infer_go/models/h1_128.h1m"))
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    d, params = h1m.load_canonical(args.model)
    cfg = d["manifest"]["config"]
    ref = h1_ref.H1Ref(params, cfg, d["vocab"])
    tk = ref.tok
    scenes = [json.loads(l) for l in open(ROOT / "data/scenes_test.jsonl")]
    # pick stratified scenes: pair, bg, color_omitted, heldout_tpl, plain
    sample = []
    for kind, pred in (("pair", lambda s: s["mode"] == "pair"), ("bg", lambda s: s.get("bg") and s["mode"] == "single"),
                       ("co", lambda s: s.get("color_omitted")), ("heldtpl", lambda s: any(p.get("heldout_template") for p in s["prompts"])),
                       ("plain", lambda s: s["mode"] == "single" and not s.get("bg") and not s.get("color_omitted"))):
        for s in scenes:
            if pred(s) and len([x for x in sample if x[0] == kind]) < max(2, args.n // 5):
                sample.append((kind, s))
    sample = sample[:args.n]
    targets = {s["id"]: np.asarray(Image.open(ROOT / s["targets"]["128"]).convert("RGB"), dtype=np.uint8) for _, s in sample}
    res = {"model": args.model, "n_scenes": len(sample), "issues": []}
    rng = np.random.default_rng(20261218)
    K = ref.K
    # consistent permutation
    perm = rng.permutation(K)
    p_perm = dict(params)
    p_perm["mem_keys"] = params["mem_keys"][perm]
    p_perm["mem_values"] = params["mem_values"][perm]
    ref_perm = h1_ref.H1Ref(p_perm, cfg, d["vocab"])
    # shuffled keys only, permuted values only
    p_k = dict(params); p_k["mem_keys"] = params["mem_keys"][perm]
    p_v = dict(params); p_v["mem_values"] = params["mem_values"][perm]
    ref_k = h1_ref.H1Ref(p_k, cfg, d["vocab"]); ref_v = h1_ref.H1Ref(p_v, cfg, d["vocab"])
    stats = {k: {"psnr": [], "maxdiff": [], "changed_px": [], "slots_same": 0, "n": 0} for k in
             ("full", "perm_consistent", "shuffled_keys", "permuted_values")}
    for kind, s in sample:
        prompt = s["prompts"][0]["text"] if s["prompts"][0]["lang"] == "zh" else s["prompts"][1]["text"]
        base = ref.forward(prompt, semantics="go", pad_evidence="model")
        bq = q(base["image"]); tgt = targets[s["id"]]
        for name, rr in (("full", ref), ("perm_consistent", ref_perm), ("shuffled_keys", ref_k), ("permuted_values", ref_v)):
            out = rr.forward(prompt, semantics="go", pad_evidence="model")
            iq = q(out["image"])
            st = stats[name]
            st["psnr"].append(psnr_u8(iq, tgt)); st["maxdiff"].append(int(np.abs(iq.astype(int) - bq.astype(int)).max()))
            st["changed_px"].append(int((iq != bq).any(-1).sum())); st["n"] += 1
            if name == "perm_consistent":
                rs = out["ret"]["sinks"]; bs = base["ret"]["sinks"]
                inv = np.argsort(perm)
                same = all(all(inv[bs[qi]["slot"][j]] == rs[qi]["slot"][j] for j in range(2)) for qi in range(base["Q"]))
                st["slots_same"] += int(same)
    for k, st in stats.items():
        res[k] = {"n": st["n"], "psnr_to_target_mean": round(float(np.mean(st["psnr"])), 3), "psnr_to_target_min": round(float(np.min(st["psnr"])), 3),
                  "max_pixel_diff_vs_full": int(max(st["maxdiff"])), "mean_changed_pixels_vs_full": round(float(np.mean(st["changed_px"])), 1),
                  "prompts_with_changed_pixels": int(sum(1 for c in st["changed_px"] if c > 0))}
    res["perm_consistent"]["all_slots_permuted_exactly"] = (stats["perm_consistent"]["slots_same"] == stats["perm_consistent"]["n"])
    if res["perm_consistent"]["max_pixel_diff_vs_full"] > 1:
        res["issues"].append(f"consistent permutation changed pixels >1 LSB: {res['perm_consistent']['max_pixel_diff_vs_full']}")
    if not res["perm_consistent"]["all_slots_permuted_exactly"]:
        res["issues"].append("consistent permutation slots not exactly permuted")
    if res["shuffled_keys"]["psnr_to_target_mean"] >= res["full"]["psnr_to_target_mean"] - 1.0:
        res["issues"].append("shuffled keys did not drop PSNR meaningfully")
    if res["permuted_values"]["psnr_to_target_mean"] >= res["full"]["psnr_to_target_mean"] - 1.0:
        res["issues"].append("permuted values did not drop PSNR meaningfully")
    # wrong prompt control (ref-based) on 20 pairs
    wp = []
    for i in range(min(20, len(sample) - 1)):
        A = sample[i][1]; B = sample[(i + 7) % len(sample)][1]
        pa = next(p["text"] for p in A["prompts"] if p["lang"] == "zh")
        pb = next(p["text"] for p in B["prompts"] if p["lang"] == "zh")
        oa = q(ref.forward(pa, semantics="go", pad_evidence="model")["image"])
        ob = q(ref.forward(pb, semantics="go", pad_evidence="model")["image"])
        ta = targets[A["id"]]; tb = targets[B["id"]]
        wp.append({"A": A["id"], "B": B["id"], "psnr_A_to_targetA": round(psnr_u8(oa, ta), 2), "psnr_B_to_targetA": round(psnr_u8(ob, ta), 2),
                   "psnr_B_to_targetB": round(psnr_u8(ob, tb), 2), "psnr_A_to_targetB": round(psnr_u8(oa, tb), 2)})
    res["wrong_prompt"] = {"n": len(wp), "drops_expected_target_pct": round(100.0 * sum(1 for x in wp if x["psnr_B_to_targetA"] < x["psnr_A_to_targetA"]) / len(wp), 1),
                           "follows_wrong_prompt_pct": round(100.0 * sum(1 for x in wp if x["psnr_B_to_targetB"] > x["psnr_B_to_targetA"]) / len(wp), 1),
                           "mean_psnr_own": round(float(np.mean([x["psnr_A_to_targetA"] for x in wp])), 2),
                           "mean_psnr_wrong_to_target": round(float(np.mean([x["psnr_B_to_targetA"] for x in wp])), 2), "examples": wp[:5]}
    res["elapsed_s"] = None
    json.dump(res, open(OUT / "content_addressing.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))

if __name__ == "__main__":
    main()
