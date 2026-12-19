#!/usr/bin/env python3
"""Independent FID recomputation (own InceptionV3 feature extractor + FID formula; no lead eval code imported).
Compares against results/metrics/fid_h1.csv. Supports preprocessing variants for sensitivity analysis."""
import argparse, csv, json, math, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from scipy.linalg import sqrtm

ROOT = Path("/home/ship-2057/dsh-space/tai/hydrogen_h1")
OUT = ROOT / "verify/out"
INCEPTION = Path("/home/ship-2057/.cache/hydrogen_eval/torch/inception_v3_google-0cc3c7bd.pth")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def load_inception(transform_input=True):
    from torchvision.models import inception_v3
    m = inception_v3(weights=None, aux_logits=True, init_weights=False, transform_input=transform_input)
    sd = torch.load(str(INCEPTION), map_location="cpu", weights_only=True)
    m.load_state_dict(sd); m.fc = nn.Identity(); m.eval()
    return m

def preprocess(path, resample=Image.BICUBIC, resize=299):
    im = Image.open(path).convert("RGB").resize((resize, resize), resample)
    a = np.asarray(im, dtype=np.float32) / 255.0
    a = (a - MEAN) / STD
    return torch.from_numpy(a).permute(2, 0, 1)

def features(paths, model, batch=32, resample=Image.BICUBIC, resize=299, threads=4):
    torch.set_num_threads(threads)
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            x = torch.stack([preprocess(p, resample, resize) for p in paths[i:i + batch]])
            f = model(x)
            if isinstance(f, (tuple, list)): f = f[0]
            out.append(f.numpy())
    return np.concatenate(out, 0).astype(np.float64) if out else np.zeros((0, 2048))

def fid_stats(f):
    return f.mean(0), np.cov(f, rowvar=False, ddof=1)

def frechet(f1, f2, eps=1e-6):
    m1, s1 = fid_stats(f1); m2, s2 = fid_stats(f2)
    cm = sqrtm(s1 @ s2)
    if isinstance(cm, tuple): cm = cm[0]
    if not np.isfinite(cm).all():
        cm = sqrtm((s1 + eps * np.eye(s1.shape[0])) @ (s2 + eps * np.eye(s2.shape[0])))
        if isinstance(cm, tuple): cm = cm[0]
    if np.iscomplexobj(cm): cm = cm.real
    d = m1 - m2
    return float(d @ d + np.trace(s1) + np.trace(s2) - 2 * np.trace(cm))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="full,full_256")
    ap.add_argument("--langs", default="zh,en")
    ap.add_argument("--limit", type=int, default=0, help="subsample gen+real (for quick checks)")
    ap.add_argument("--alt", action="store_true", help="also compute alt preprocessing (bilinear, transform_input=False) for full zh")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--save-feats", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    scenes = [json.loads(l) for l in open(ROOT / "data/scenes_test.jsonl")]
    preds_root = ROOT / "results/preds"
    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    # discover sizes from preds
    tag_size = {}
    for tag in tags:
        d = preds_root / tag
        if not d.is_dir(): continue
        for sc in scenes:
            for lang in ("zh", "en"):
                p = d / f"{sc['id']}_{lang}.png"
                if p.exists():
                    tag_size[tag] = Image.open(p).size[0]; break
            if tag in tag_size: break
    print("tag sizes:", tag_size, flush=True)
    model = load_inception(True)
    cache = {}
    def feats(paths, key):
        if key in cache: return cache[key]
        t0 = time.time(); f = features(paths, model, args.batch, Image.BICUBIC, 299, args.threads); cache[key] = f
        print(f"[feat] {key}: {len(paths)} imgs in {time.time()-t0:.1f}s", flush=True)
        return f
    res = {"tags": {}, "split_half": {}, "issues": [], "compare": {}, "alt": {}}
    # real features for split-half 128
    real128_paths = [str(ROOT / sc["targets"]["128"]) for sc in scenes]
    real256_paths = [str(ROOT / sc["targets"]["256"]) for sc in scenes]
    if args.limit:
        idx = np.linspace(0, len(scenes) - 1, args.limit).astype(int)
        real128_paths = [real128_paths[i] for i in idx]; real256_paths = [real256_paths[i] for i in idx]; sel_scenes = [scenes[i] for i in idx]
    else:
        sel_scenes = scenes
    for sz, paths in ((128, real128_paths), (256, real256_paths)):
        if args.limit: f = feats(paths, f"real{sz}"); ev, od = f[0::2], f[1::2]
        else: f = feats(paths, f"real{sz}"); ev, od = f[0::2], f[1::2]
        res["split_half"][str(sz)] = {"n_even": len(ev), "n_odd": len(od), "fid": round(frechet(ev, od), 4)}
    for tag in tags:
        if tag not in tag_size: continue
        sz = tag_size[tag]; tpaths = real128_paths if sz == 128 else real256_paths
        tf = feats(tpaths, f"real{sz}")
        t = {}
        for lang in langs:
            gp = []; rp = []
            for sc in sel_scenes:
                p = preds_root / tag / f"{sc['id']}_{lang}.png"
                tp = ROOT / sc["targets"][str(sz)]
                if p.exists(): gp.append(str(p)); rp.append(str(tp))
            if len(gp) < 2: continue
            gf = feats(gp, f"{tag}_{lang}")
            rf = feats(rp, f"real{sz}") if len(rp) == len(tpaths) else features(rp, model, args.batch, Image.BICUBIC, 299, args.threads)
            d = {"n_gen": len(gp), "n_real": len(rp), "fid": round(frechet(gf, rf), 4)}
            t[lang] = d
            print(f"[fid] {tag} {sz} {lang}: {d['fid']} (n={len(gp)} vs {len(rp)})", flush=True)
        res["tags"][tag] = t
    # compare with eval fid_h1.csv
    fp = ROOT / "results/metrics/fid_h1.csv"
    if fp.exists():
        csvrows = list(csv.DictReader(open(fp)))
        cmp = []
        for r in csvrows:
            name = r.get("name", "")
            for tag in res["tags"]:
                for lang, d in res["tags"][tag].items():
                    if name == f"{tag}_{tag_size.get(tag)}_{lang}":
                        cmp.append({"name": name, "eval_fid": float(r["fid"]), "my_fid": d["fid"], "diff": round(abs(float(r["fid"]) - d["fid"]), 4)})
            for sz in ("128", "256"):
                if name == f"real_split_half_{sz}" and sz in res["split_half"]:
                    cmp.append({"name": name, "eval_fid": float(r["fid"]), "my_fid": res["split_half"][sz]["fid"], "diff": round(abs(float(r["fid"]) - res["split_half"][sz]["fid"]), 4)})
        res["compare"] = {"rows": cmp, "max_abs_diff": max([c["diff"] for c in cmp], default=None)}
        if any(c["diff"] > 0.05 for c in cmp):
            res["issues"].append("FID recompute differs from eval CSV by >0.05: " + str([c for c in cmp if c["diff"] > 0.05]))
    # alt preprocessing sensitivity on full zh (bilinear resize, transform_input=False)
    if args.alt:
        try:
            m2 = load_inception(False)
            gp = [str(preds_root / "full" / f"{sc['id']}_zh.png") for sc in sel_scenes if (preds_root / "full" / f"{sc['id']}_zh.png").exists()]
            rp = [str(ROOT / sc["targets"]["128"]) for sc in sel_scenes][:len(gp)]
            gf = features(gp, m2, args.batch, Image.BILINEAR, 299, args.threads)
            rf = features(rp, m2, args.batch, Image.BILINEAR, 299, args.threads)
            res["alt"]["full_zh_bilinear_transforminput_false"] = {"n": len(gp), "fid": round(frechet(gf, rf), 4)}
            print("[fid-alt] full zh:", res["alt"]["full_zh_bilinear_transforminput_false"], flush=True)
        except Exception as e:
            res["alt"]["error"] = f"{type(e).__name__}: {e}"
    json.dump(res, open(OUT / "fid_recompute.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))

if __name__ == "__main__":
    main()
