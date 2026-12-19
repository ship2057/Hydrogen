#!/usr/bin/env python3
"""Independent CLIPScore / LPIPS subset recomputation and CSV consistency audit (own code; no eval imports)."""
import argparse, csv, json, math, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch

ROOT = Path("/home/ship-2057/dsh-space/tai/hydrogen_h1")
OUT = ROOT / "verify/out"
CACHE = Path("/home/ship-2057/.cache/hydrogen_eval")
CLIP_EN = CACHE / "hf/openai__clip-vit-base-patch32"
CLIP_ZH = CACHE / "hf/OFA-Sys__chinese-clip-vit-base-patch16"

def load_clip(lang):
    from transformers import CLIPModel, CLIPProcessor, ChineseCLIPModel, ChineseCLIPProcessor
    if lang == "zh":
        m = ChineseCLIPModel.from_pretrained(str(CLIP_ZH), local_files_only=True)
        p = ChineseCLIPProcessor.from_pretrained(str(CLIP_ZH), local_files_only=True)
    else:
        m = CLIPModel.from_pretrained(str(CLIP_EN), local_files_only=True)
        p = CLIPProcessor.from_pretrained(str(CLIP_EN), local_files_only=True)
    m.eval()
    return m, p

def embed_images(model, proc, paths, batch=16):
    fs = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            imgs = [Image.open(p).convert("RGB") for p in paths[i:i + batch]]
            inp = proc(images=imgs, return_tensors="pt")
            f = model.get_image_features(**inp)
            if not torch.is_tensor(f):
                for attr in ("image_embeds", "pooler_output"):
                    v = getattr(f, attr, None)
                    if v is not None:
                        f = v; break
                else:
                    f = f[0]
            f = f.float()
            fs.append(torch.nn.functional.normalize(f, dim=-1))
    return torch.cat(fs, 0) if fs else torch.zeros((0, 1))

def embed_texts(model, proc, texts, batch=16):
    fs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            inp = proc(text=texts[i:i + batch], return_tensors="pt", padding=True, truncation=True)
            inp = {k: v for k, v in inp.items() if isinstance(v, torch.Tensor)}
            f = model.get_text_features(**inp)
            if not torch.is_tensor(f):
                for attr in ("text_embeds", "pooler_output"):
                    v = getattr(f, attr, None)
                    if v is not None:
                        f = v; break
                else:
                    f = f[0]
            f = f.float()
            fs.append(torch.nn.functional.normalize(f, dim=-1))
    return torch.cat(fs, 0) if fs else torch.zeros((0, 1))

def audit_clip(n_sub=40):
    p = ROOT / "results/metrics/clip.csv"
    if not p.exists(): return {"status": "missing"}
    rows = list(csv.DictReader(open(p)))
    out = {"n_rows": len(rows), "by_tag": {}, "subset_check": {}, "issues": []}
    from collections import defaultdict
    g = defaultdict(list)
    for r in rows: g[(r["tag"], r["lang"])].append(r)
    for (tag, lang), rs in sorted(g.items()):
        ok = [r for r in rs if r.get("status") == "ok" and r.get("cosine") not in ("", None)]
        cos = [float(r["cosine"]) for r in ok]
        out["by_tag"][f"{tag}/{lang}"] = {"n": len(rs), "n_ok": len(ok), "cos_mean": round(float(np.mean(cos)), 4) if cos else None,
                                          "clipscore_mean": round(float(np.mean([2.5 * max(c, 0) for c in cos])), 4) if cos else None,
                                          "encoders": sorted(set(r.get("encoder", "") for r in ok))}
    # independent recompute subset for selected (tag,lang) pairs
    scenes = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/scenes_test.jsonl")}
    # check prompt text matches scene prompt for all rows
    bad_prompt = 0
    for r in rows:
        if r.get("status") != "ok": continue
        sc = scenes.get(r["scene_id"])
        if sc:
            exp = next((x["text"] for x in sc["prompts"] if x["lang"] == r["lang"]), None)
            if exp != r["prompt"]: bad_prompt += 1
    out["prompt_mismatch_rows"] = bad_prompt
    if bad_prompt: out["issues"].append(f"{bad_prompt} clip rows have prompt != scene prompt")
    for tag, lang in [("full", "zh"), ("full", "en"), ("full_256", "zh"), ("no_mem", "zh"), ("no_comp", "zh"), ("mlp_only", "zh")]:
        rs = [r for r in g.get((tag, lang), []) if r.get("status") == "ok"]
        if not rs: continue
        rs = rs[:n_sub] if len(rs) > n_sub else rs
        try:
            m, proc = load_clip(lang)
            paths = [str(ROOT / r["image"]) if not os.path.isabs(r["image"]) else r["image"] for r in rs]
            paths = [p if os.path.exists(p) else str(ROOT / "results/preds" / tag / f"{r['scene_id']}_{r['lang']}.png") for p in paths]
            ie = embed_images(m, proc, paths); te = embed_texts(m, proc, [r["prompt"] for r in rs])
            cos = (ie * te).sum(-1).numpy()
            d = [abs(float(c) - float(r["cosine"])) for c, r in zip(cos, rs)]
            out["subset_check"][f"{tag}/{lang}"] = {"n": len(rs), "max_abs_diff": round(float(max(d)), 6), "mean_abs_diff": round(float(np.mean(d)), 6),
                                                     "my_cos_mean": round(float(cos.mean()), 4),
                                                     "csv_cos_mean": round(float(np.mean([float(r["cosine"]) for r in rs])), 4)}
            if max(d) > 1e-4: out["issues"].append(f"clip recompute mismatch {tag}/{lang}: max {max(d)}")
            del m
        except Exception as e:
            out["subset_check"][f"{tag}/{lang}"] = {"error": f"{type(e).__name__}: {e}"}
    return out

def audit_lpips(n_sub=16):
    p = ROOT / "results/metrics/lpips.csv"
    if not p.exists(): return {"status": "missing"}
    rows = list(csv.DictReader(open(p)))
    out = {"n_rows": len(rows), "by_pair": {}, "subset_check": {}, "issues": []}
    from collections import defaultdict
    g = defaultdict(list)
    for r in rows: g[r.get("pair_type", r.get("tag", "?"))].append(r)
    for k, rs in sorted(g.items()):
        ok = [r for r in rs if r.get("status") == "ok" and r.get("lpips") not in ("", None)]
        v = [float(r["lpips"]) for r in ok]
        out["by_pair"][k] = {"n": len(rs), "n_ok": len(ok), "mean": round(float(np.mean(v)), 5) if v else None,
                             "median": round(float(np.median(v)), 5) if v else None}
    try:
        import lpips as lp
        net = lp.LPIPS(net="alex", version="0.1", lpips=True, verbose=False); net.eval()
        def t(path):
            a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
            return torch.from_numpy(a).permute(2, 0, 1) * 2 - 1
        # sample rows from full tag and v4 pairs
        for key in ("full", "v4_64 vs real64", "h1_down64_direct vs real64", "h1_down64_pred vs real64"):
            rs = g.get(key, [])
            if not rs: continue
            rs = [r for r in rs if r.get("status") == "ok"][:n_sub]
            if not rs: continue
            ds = []
            with torch.no_grad():
                for r in rs:
                    gp = r["image"]; tp = r["target"]
                    if not os.path.exists(gp): continue
                    g0 = Image.open(gp).convert("RGB"); t0 = Image.open(tp).convert("RGB")
                    if g0.size != t0.size: g0 = g0.resize(t0.size, Image.BILINEAR)
                    v = net(t(gp), t(tp)).item() if g0.size == Image.open(gp).size else None
                    ds.append((float(r["lpips"]), v))
            if ds:
                diffs = [abs(a - b) for a, b in ds if b is not None]
                out["subset_check"][key] = {"n": len(ds), "max_abs_diff": round(float(max(diffs)), 6) if diffs else None,
                                             "my_mean": round(float(np.mean([b for _, b in ds if b is not None])), 5) if diffs else None,
                                             "csv_mean": round(float(np.mean([a for a, _ in ds])), 5)}
                if diffs and max(diffs) > 1e-3: out["issues"].append(f"lpips recompute mismatch {key}: {max(diffs)}")
    except Exception as e:
        out["subset_check"]["error"] = f"{type(e).__name__}: {e}"
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-sub", type=int, default=40)
    ap.add_argument("--lpips-sub", type=int, default=16)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()
    res = {"clip": audit_clip(args.clip_sub), "lpips": audit_lpips(args.lpips_sub), "elapsed_s": None}
    res["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(res, open(OUT / "clip_lpips_recompute.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False)[:6000])

if __name__ == "__main__":
    main()
