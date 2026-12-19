#!/usr/bin/env python3
"""Independent H2 image-metrics verifier (own code; runs locally; uses local H1 targets/caches read-only).
Computes PSNR, SSIM, LPIPS-Alex, Chinese-CLIP (zh prompt) for H2 preds dirs and H1 baseline.
Usage: python3 h2_image_metrics.py --preds <dir with variant subdirs> [--variants ...] [--skip-clip] [--skip-lpips]"""
import argparse, csv, json, math, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path("/home/ship-2057/dsh-space/tai")
H1 = ROOT / "hydrogen_h1"; CACHE = Path("/home/ship-2057/.cache/hydrogen_eval")
H2V = ROOT / "hydrogen_h2/verify"
def load_rgb(p): return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64)
def psnr(a, b):
    mse = float(np.mean(((a - b) / 255.0) ** 2)); return (99.0 if mse == 0 else 10 * math.log10(1.0 / mse)), mse
def _gauss(sigma=1.5, k=11):
    w = np.zeros((k, k)); z = 0.0
    for i in range(-(k // 2), k // 2 + 1):
        for j in range(-(k // 2), k // 2 + 1):
            w[i + k // 2, j + k // 2] = math.exp(-(i * i + j * j) / (2 * sigma * sigma)); z += w[i + k // 2, j + k // 2]
    return w / z
W = _gauss()
def conv(x, w):
    H, Wd = x.shape; kh, kw = w.shape; out = np.zeros((H - kh + 1, Wd - kw + 1))
    for i in range(kh):
        for j in range(kw): out += w[i, j] * x[i:i + H - kh + 1, j:j + Wd - kw + 1]
    return out
def ssim(a, b):
    a = a / 255.0; b = b / 255.0; C1, C2 = 1e-4, 9e-4; vals = []
    for c in range(3):
        x = a[:, :, c]; y = b[:, :, c]; mx = conv(x, W); my = conv(y, W)
        sxx = conv(x * x, W) - mx * mx; syy = conv(y * y, W) - my * my; sxy = conv(x * y, W) - mx * my
        vals.append(float((((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sxx + syy + C2))).mean()))
    return float(np.mean(vals))
class ClipZh:
    def __init__(self):
        from transformers import ChineseCLIPModel, ChineseCLIPProcessor
        self.m = ChineseCLIPModel.from_pretrained(str(CACHE / "hf/OFA-Sys__chinese-clip-vit-base-patch16"), local_files_only=True); self.m.eval()
        self.p = ChineseCLIPProcessor.from_pretrained(str(CACHE / "hf/OFA-Sys__chinese-clip-vit-base-patch16"), local_files_only=True)
        self.ic = {}; self.tc = {}
    def img(self, path):
        if path in self.ic: return self.ic[path]
        import torch
        im = Image.open(path).convert("RGB")
        with torch.no_grad():
            inp = self.p(images=[im], return_tensors="pt"); f = self.m.get_image_features(**inp)
            if not torch.is_tensor(f):
                for a in ("image_embeds", "pooler_output"):
                    v = getattr(f, a, None)
                    if v is not None: f = v; break
                else: f = f[0]
            f = torch.nn.functional.normalize(f.float(), dim=-1)
        self.ic[path] = f
        return f
    def txt(self, text):
        if text in self.tc: return self.tc[text]
        import torch
        with torch.no_grad():
            inp = self.p(text=[text], return_tensors="pt", padding=True, truncation=True); inp = {k: v for k, v in inp.items() if isinstance(v, torch.Tensor)}
            f = self.m.get_text_features(**inp)
            if not torch.is_tensor(f):
                for a in ("text_embeds", "pooler_output"):
                    v = getattr(f, a, None)
                    if v is not None: f = v; break
                else: f = f[0]
            f = torch.nn.functional.normalize(f.float(), dim=-1)
        self.tc[text] = f
        return f
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default=str(H2V / "work/h2_preds"))
    ap.add_argument("--out", default=str(H2V / "out/h2_image_metrics.json"))
    ap.add_argument("--variants", default="")
    ap.add_argument("--skip-clip", action="store_true"); ap.add_argument("--skip-lpips", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--clip-sub", type=int, default=0, help="compute CLIP only on first N scenes (0=all)")
    args = ap.parse_args()
    P = Path(args.preds)
    scenes = [json.loads(l) for l in open(H1 / "data/scenes_test.jsonl", encoding="utf-8") if l.strip()]
    even = [s for s in scenes if int(s["id"][1:]) % 2 == 0]
    if args.limit: even = even[:args.limit]
    def find(var):
        cands = [var]
        base = var.replace("h2_image_", "")
        if base == "full": cands += ["h2_image", "full"]
        else: cands += [base, "h2_image_" + base]
        for c in cands:
            d = P / c
            if d.is_dir() and any(d.glob("*.png")): return d
        return None
    if args.variants: variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    else: variants = sorted([d.name for d in P.iterdir() if d.is_dir() and any(d.glob("*.png"))])
    variants = ["h2_image_full" if v == "h2_image" else v for v in variants]
    lp = None
    if not args.skip_lpips:
        import torch, lpips
        lp = lpips.LPIPS(net="alex", version="0.1", lpips=True, verbose=False); lp.eval()
    clip = None
    if not args.skip_clip: clip = ClipZh()
    def lpips_pair(a, b):
        import torch
        ta = torch.from_numpy(a.astype(np.float32) / 255.0).permute(2, 0, 1) * 2 - 1
        tb = torch.from_numpy(b.astype(np.float32) / 255.0).permute(2, 0, 1) * 2 - 1
        with torch.no_grad():
            ta = ta.unsqueeze(0); tb = tb.unsqueeze(0)
            if ta.shape[1] == 3: pass
            return float(lp(ta, tb).item())
    rows = []; preds_data = {}
    h1dir = H1 / "results/preds/full"
    for var in variants:
        d = find(var)
        if d is None: rows.append({"variant": var, "status": "UNRUN", "note": "no png dir"}); continue
        recs = []
        for s in even:
            sid = s["id"]; p = d / f"{sid}_zh.png"; tgt = H1 / s["targets"]["128"]
            if not p.exists(): continue
            a = load_rgb(p); b = load_rgb(tgt)
            if a.shape != b.shape: recs.append({"id": sid, "error": f"size {a.shape} vs {b.shape}"}); continue
            ps, mse = psnr(a, b); ss = ssim(a, b)
            z = (a - b); changed = int(np.any(np.abs(z) > 0, axis=2).sum())
            r = {"id": sid, "psnr": ps, "mse": mse, "ssim": ss, "changed_vs_target_px": changed}
            if lp is not None: r["lpips"] = lpips_pair(a, b)
            if clip is not None and (not args.clip_sub or len(recs) < args.clip_sub):
                pr = next(x["text"] for x in s["prompts"] if x["lang"] == "zh")
                c = float((clip.img(str(p)) * clip.txt(pr)).sum().item()); r["clip_cos"] = c; r["clipscore"] = 2.5 * max(c, 0.0)
            recs.append(r)
        ok = [r for r in recs if "psnr" in r]
        agg = {"variant": var, "dir": str(d), "n": len(ok)}
        for k in ("psnr", "mse", "ssim", "lpips", "clip_cos", "clipscore", "changed_vs_target_px"):
            vals = [r[k] for r in ok if k in r]
            if vals: agg[k + "_mean"] = round(float(np.mean(vals)), 6)
        rows.append(agg)
        for r in ok:
            preds_data[(var, r["id"])] = r
        print(var, {k: v for k, v in agg.items() if k.endswith("_mean") or k in ("n", "status")}, flush=True)
    # H1 baseline on same scenes
    hrecs = []
    for s in even:
        sid = s["id"]; p = h1dir / f"{sid}_zh.png"; tgt = H1 / s["targets"]["128"]
        if not p.exists(): continue
        a = load_rgb(p); b = load_rgb(tgt); ps, mse = psnr(a, b); ss = ssim(a, b)
        r = {"id": sid, "psnr": ps, "mse": mse, "ssim": ss}
        if lp is not None: r["lpips"] = lpips_pair(a, b)
        if clip is not None and (not args.clip_sub or len(hrecs) < args.clip_sub):
            pr = next(x["text"] for x in s["prompts"] if x["lang"] == "zh")
            c = float((clip.img(str(p)) * clip.txt(pr)).sum().item()); r["clip_cos"] = c; r["clipscore"] = 2.5 * max(c, 0.0)
        hrecs.append(r)
    h1agg = {"variant": "h1_128_baseline", "n": len(hrecs)}
    for k in ("psnr", "mse", "ssim", "lpips", "clip_cos", "clipscore"):
        vals = [r[k] for r in hrecs if k in r]
        if vals: h1agg[k + "_mean"] = round(float(np.mean(vals)), 6)
    rows.append(h1agg); print("h1_128_baseline", {k: v for k, v in h1agg.items() if k.endswith("_mean") or k == "n"}, flush=True)
    # paired diffs + changed pixels vs full
    full = {sid: r for (v, sid), r in preds_data.items() if v == "h2_image_full"}
    full_dir = find("h2_image_full") or find("h2_image")
    out = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "preds": str(P), "variants": {}, "h1_baseline": h1agg, "n_scenes": len(even), "clip_sub": args.clip_sub, "issues": []}
    for agg in rows:
        v = agg["variant"]
        if "n" not in agg: out["variants"][v] = agg; continue
        if v == "h1_128_baseline": continue
        d = find(v)
        pair = {"n_paired_full": 0, "dp_psnr": [], "dp_ssim": [], "byte_identical_to_full": 0, "pixel_changed_mean": 0.0, "pixel_changed_frac_mean": 0.0, "n_vs_h1": 0, "dp_psnr_vs_h1": [], "dp_lpips_vs_h1": []}
        for s in even:
            sid = s["id"]; p = d / f"{sid}_zh.png"
            if not p.exists() or sid not in full: continue
            fp = full_dir / f"{sid}_zh.png"
            ab = p.read_bytes(); fb = fp.read_bytes() if fp.exists() else b""
            if ab == fb: pair["byte_identical_to_full"] += 1
            a = load_rgb(p); f = load_rgb(fp)
            diff = np.any(np.abs(a - f) > 0, axis=2)
            pair["pixel_changed_mean"] += float(diff.sum()); pair["pixel_changed_frac_mean"] += float(diff.mean())
            pair["n_paired_full"] += 1
            pair["dp_psnr"].append(preds_data[(v, sid)]["psnr"] - full[sid]["psnr"])
            pair["dp_ssim"].append(preds_data[(v, sid)]["ssim"] - full[sid]["ssim"])
        if pair["n_paired_full"]:
            n = pair["n_paired_full"]
            pair["pixel_changed_mean"] = round(pair["pixel_changed_mean"] / n, 2); pair["pixel_changed_frac_mean"] = round(pair["pixel_changed_frac_mean"] / n, 5)
            pair["dp_psnr"] = round(float(np.mean(pair["dp_psnr"])), 4); pair["dp_ssim"] = round(float(np.mean(pair["dp_ssim"])), 5)
        # vs H1 paired
        h1map = {r["id"]: r for r in hrecs}
        for s in even:
            sid = s["id"]
            if (v, sid) in preds_data and sid in h1map:
                pair["n_vs_h1"] += 1
                pair["dp_psnr_vs_h1"].append(preds_data[(v, sid)]["psnr"] - h1map[sid]["psnr"])
                if "lpips" in preds_data[(v, sid)] and "lpips" in h1map[sid]: pair["dp_lpips_vs_h1"].append(preds_data[(v, sid)]["lpips"] - h1map[sid]["lpips"])
        if pair["n_vs_h1"]:
            pair["dp_psnr_vs_h1"] = round(float(np.mean(pair["dp_psnr_vs_h1"])), 4)
            if pair["dp_lpips_vs_h1"]: pair["dp_lpips_vs_h1"] = round(float(np.mean(pair["dp_lpips_vs_h1"])), 5)
        agg["paired"] = pair
        out["variants"][v] = agg
    out["h1_baseline"] = h1agg
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1, ensure_ascii=False)
    with open(str(args.out).replace(".json", ".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["variant", "n", "psnr_mean", "ssim_mean", "lpips_mean", "clip_cos_mean", "clipscore_mean", "dp_psnr", "dp_ssim", "dp_psnr_vs_h1", "byte_identical_to_full", "pixel_changed_mean", "pixel_changed_frac_mean"])
        for v, a in out["variants"].items():
            p = a.get("paired", {})
            w.writerow([v, a.get("n"), a.get("psnr_mean"), a.get("ssim_mean"), a.get("lpips_mean"), a.get("clip_cos_mean"), a.get("clipscore_mean"), p.get("dp_psnr"), p.get("dp_ssim"), p.get("dp_psnr_vs_h1"), p.get("byte_identical_to_full"), p.get("pixel_changed_mean"), p.get("pixel_changed_frac_mean")])
    print("wrote", args.out)
if __name__ == "__main__":
    main()
