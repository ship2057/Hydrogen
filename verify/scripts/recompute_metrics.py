#!/usr/bin/env python3
"""Independent recomputation of H1 image metrics, retrieval/pairing accuracy from raw preds/debug JSON,
and consistency checks against results/metrics CSVs. No lead eval code imported."""
import argparse, csv, json, math, os, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path("/home/ship-2057/dsh-space/tai/hydrogen_h1")
OUT = ROOT / "verify/out"
SHAPES = ["circle", "ring", "square", "triangle", "diamond", "star", "heart", "cross", "plus", "hexagon", "stripes", "checker", "dots"]
COLORS = ["red", "blue", "green", "yellow", "purple", "orange", "cyan", "pink", "white", "black"]
S_SLOT = {n: i for i, n in enumerate(SHAPES)}; C_SLOT = {n: i for i, n in enumerate(COLORS)}
SHARED12 = ["circle", "ring", "square", "triangle", "diamond", "heart", "cross", "plus", "hexagon", "stripes", "checker", "dots"]

def load(p): return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0

def mse_rgb(a, b): return float(np.mean((a - b) ** 2))

def psnr_from_mse(m):
    return float("inf") if m == 0 else 10.0 * math.log10(1.0 / m)

def _gauss_win():
    sigma = 1.5; w = np.zeros((11, 11), dtype=np.float64); z = 0.0
    for di in range(-5, 6):
        for dj in range(-5, 6):
            w[di + 5, dj + 5] = math.exp(-(di * di + dj * dj) / (2.0 * sigma * sigma)); z += w[di + 5, dj + 5]
    return w / z

_W = _gauss_win()
def _conv_valid(x, w):
    H, W = x.shape; kh, kw = w.shape
    out = np.zeros((H - kh + 1, W - kw + 1), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            out += w[i, j] * x[i:i + H - kh + 1, j:j + W - kw + 1]
    return out

def ssim_rgb(a, b):
    C1, C2 = 1e-4, 9e-4; vals = []
    for c in range(3):
        x = a[:, :, c]; y = b[:, :, c]
        mx = _conv_valid(x, _W); my = _conv_valid(y, _W)
        sxx = _conv_valid(x * x, _W) - mx * mx
        syy = _conv_valid(y * y, _W) - my * my
        sxy = _conv_valid(x * y, _W) - mx * my
        s = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sxx + syy + C2))
        vals.append(float(s.mean()))
    return float(np.mean(vals))

def expected_items(scene, vocab, tk):
    """Independent expected slot/role/pairing per content token (my tokenizer)."""
    text2id = {t["text"]: i for i, t in enumerate(vocab["tokens"])}
    out = []
    for p in scene["prompts"]:
        ids = tk.tokenize(p["text"])
        bg = scene.get("bg"); objs = scene["objects"]
        bg_assigned = 0; shape_i = 0; obj_color_i = 0; items = []
        for pos, tid in enumerate(ids):
            t = vocab["tokens"][tid]
            if t["kind"] == "shape":
                oi = min(shape_i, len(objs) - 1); shape_i += 1
                items.append({"qi": len(items), "token_index": pos, "text": t["text"], "role": "shape", "slot": S_SLOT[t["concept"]], "obj_slot": oi, "is_bg": False})
            elif t["kind"] == "color":
                c = t["concept"]
                if bg is not None and c == bg and bg_assigned < 1:
                    bg_assigned += 1
                    items.append({"qi": len(items), "token_index": pos, "text": t["text"], "role": "bgcolor", "slot": 32 + C_SLOT[c], "obj_slot": 0, "is_bg": True})
                else:
                    oi = min(obj_color_i, len(objs) - 1); obj_color_i += 1
                    items.append({"qi": len(items), "token_index": pos, "text": t["text"], "role": "objcolor", "slot": 16 + C_SLOT[c], "obj_slot": oi, "is_bg": False})
        out.append({"lang": p["lang"], "text": p["text"], "template": p["template"], "heldout_template": p["heldout_template"], "items": items})
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="full,full_256,no_mem,no_comp,mlp_only,no_mem_no_comp,no_exec,random_routing,fixed_routing,sparse,no_memory,random_retrieval,broken_compress,no_pair,shuffled_pair,fixed_pair,permute_memory")
    ap.add_argument("--skip-ssim", action="store_true")
    ap.add_argument("--compare-eval", action="store_true", default=True)
    ap.add_argument("--preds-dir", default="")
    ap.add_argument("--debug-dir", default="")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    scenes = [json.loads(l) for l in open(ROOT / "data/scenes_test.jsonl")]
    by_id = {s["id"]: s for s in scenes}
    vocab = json.load(open(ROOT / "data/vocab.json"))
    sys.path.insert(0, str(ROOT / "verify/scripts"))
    import h1_ref
    tk = h1_ref.Tokenizer(vocab)
    res = {"tags": {}, "issues": [], "observations": []}
    # ---------- image metrics ----------
    preds_root = Path(args.preds_dir).resolve() if args.preds_dir else ROOT / "results/preds"
    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    for tag in tags:
        d = preds_root / tag
        if not d.is_dir(): continue
        rows = []
        for sc in scenes:
            for p in sc["prompts"]:
                lang = p["lang"]; fp = d / f"{sc['id']}_{lang}.png"
                if not fp.exists(): continue
                im = np.asarray(Image.open(fp).convert("RGB"), dtype=np.uint8)
                sz = im.shape[0]
                tp = ROOT / sc["targets"][str(sz)] if str(sz) in sc["targets"] else None
                if tp is None or not tp.exists(): continue
                tgt = np.asarray(Image.open(tp).convert("RGB"), dtype=np.uint8)
                a = im.astype(np.float64) / 255.0; b = tgt.astype(np.float64) / 255.0
                if a.shape != b.shape:
                    b = np.asarray(Image.open(tp).convert("RGB").resize((sz, sz), Image.BILINEAR), dtype=np.float64) / 255.0
                m = mse_rgb(a, b); ps = psnr_from_mse(m)
                ssim = None if args.skip_ssim else ssim_rgb(a, b)
                rows.append({"scene": sc["id"], "lang": lang, "size": sz, "mse": m, "psnr": ps, "ssim": ssim,
                             "heldout_pair": bool(sc.get("heldout_pair")), "heldout_template": bool(p.get("heldout_template")),
                             "color_omitted": bool(sc.get("color_omitted")), "mode": sc["mode"], "count": sc.get("count"),
                             "template": p["template"], "shapes": [o["shape"] for o in sc["objects"]], "bg": sc.get("bg")})
        def agg(rs, key):
            xs = [r[key] for r in rs if r[key] is not None and math.isfinite(r[key])]
            if not xs: return None
            return {"n": len(xs), "mean": round(float(np.mean(xs)), 4), "median": round(float(np.median(xs)), 4),
                    "min": round(float(np.min(xs)), 4), "max": round(float(np.max(xs)), 4)}
        def by(pred):
            g = defaultdict(list)
            for r in rows: g[pred(r)].append(r)
            return {k: {"n": len(v), "psnr_mean": round(float(np.mean([x["psnr"] for x in v if math.isfinite(x["psnr"])])), 4) if any(math.isfinite(x["psnr"]) for x in v) else None,
                        "mse_mean": round(float(np.mean([x["mse"] for x in v])), 6),
                        "ssim_mean": (round(float(np.mean([x["ssim"] for x in v])), 4) if not args.skip_ssim and all(x["ssim"] is not None for x in v) else None)} for k, v in sorted(g.items())}
        tr = {"n": len(rows), "psnr": agg(rows, "psnr"), "mse": agg(rows, "mse"), "ssim": agg(rows, "ssim") if not args.skip_ssim else None,
              "by_lang": by(lambda r: r["lang"]), "by_mode": by(lambda r: r["mode"]),
              "by_bucket": {"heldout_pair": by(lambda r: "heldout_pair" if r["heldout_pair"] else "seen_pair"),
                            "heldout_template": by(lambda r: "heldout_tpl" if r["heldout_template"] else "std_tpl"),
                            "color_omitted": by(lambda r: "color_omitted" if r["color_omitted"] else "has_color"),
                            "count": by(lambda r: "two" if (r["mode"] == "pair" or r["count"] == 2) else "one")},
              "by_shape": by(lambda r: r["shapes"][0]), "by_bg": by(lambda r: r["bg"] or "default")}
        res["tags"][tag] = {"image": tr, "n_preds": len(rows)}
    # ---------- compare eval image_metrics.csv ----------
    em_path = ROOT / "results/metrics/image_metrics.csv"
    if args.compare_eval and not args.preds_dir and em_path.exists():
        em = list(csv.DictReader(open(em_path)))
        cmp = {"n_eval_rows": len(em), "tags": {}}
        for tag in tags:
            if tag not in res["tags"]: continue
            rows = [r for r in em if r["tag"] == tag]
            if not rows: continue
            # recompute each row directly from files
            dmax = {"mse": 0.0, "psnr": 0.0, "ssim": 0.0}; n = 0; misses = 0
            for r in rows:
                sc = by_id[r["scene_id"]]
                lang = r["lang"]
                fp = preds_root / tag / f"{sc['id']}_{lang}.png"
                if not fp.exists(): misses += 1; continue
                im = np.asarray(Image.open(fp).convert("RGB"), dtype=np.uint8); sz = im.shape[0]
                tp = ROOT / sc["targets"][str(sz)]
                tgt = np.asarray(Image.open(tp).convert("RGB"), dtype=np.uint8)
                a = im.astype(np.float64) / 255.0; b = tgt.astype(np.float64) / 255.0
                if a.shape != b.shape:
                    b = np.asarray(Image.open(tp).convert("RGB").resize((sz, sz), Image.BILINEAR), dtype=np.float64) / 255.0
                m = mse_rgb(a, b); ps = psnr_from_mse(m)
                dmax["mse"] = max(dmax["mse"], abs(m - float(r["mse"])))
                if math.isfinite(ps): dmax["psnr"] = max(dmax["psnr"], abs(ps - float(r["psnr"])))
                if not args.skip_ssim and r.get("ssim"):
                    ss = ssim_rgb(a, b); dmax["ssim"] = max(dmax["ssim"], abs(ss - float(r["ssim"])))
                n += 1
            cmp["tags"][tag] = {"n": n, "missing": misses, "max_abs_diff": {k: round(v, 8) for k, v in dmax.items()},
                                "ok": dmax["mse"] < 1e-5 and dmax["psnr"] < 1e-3 and dmax["ssim"] < 2e-3}
            if not cmp["tags"][tag]["ok"]: res["issues"].append(f"image_metrics mismatch vs eval CSV for {tag}: {cmp['tags'][tag]}")
        res["eval_compare"] = cmp
    # ---------- retrieval from lead debug JSON ----------
    dbg_root = Path(args.debug_dir).resolve() if args.debug_dir else ROOT / "results/debug"
    ret = {}
    if args.preds_dir: dbg_root = Path("/nonexistent")
    for tag in ("full", "full_256", "no_mem", "no_comp", "mlp_only", "no_mem_no_comp"):
        dd = dbg_root / tag
        if not dd.is_dir(): continue
        hit1 = Counter(); hit2 = Counter(); hit4 = Counter(); tot = Counter(); conf = Counter()
        ptot = 0; pok = 0; pobj = 0; bg_tot = 0; bg_ok = 0; n = 0; qcounts = Counter(); state_bad = 0
        missing = 0
        for sc in scenes:
            exps = expected_items(sc, vocab, tk)
            for pe in exps:
                fp = dd / f"{sc['id']}_{pe['lang']}.json"
                if not fp.exists(): missing += 1; continue
                dj = json.load(open(fp)); n += 1
                qs = dj.get("retrieval", {}).get("queries", [])
                ps = dj.get("pairing", [])
                qcounts[len(qs)] += 1
                st = dj.get("state", {})
                Q = len(qs)
                for it in pe["items"]:
                    qi = it["qi"]
                    if qi >= Q: continue
                    gq = qs[qi]; slots = [t["slot"] for t in gq["top"]]
                    ok1 = slots[0] == it["slot"]; ok2 = it["slot"] in slots[:2]; ok4 = it["slot"] in slots[:4]
                    tot[it["role"]] += 1; hit1[it["role"]] += ok1; hit2[it["role"]] += ok2; hit4[it["role"]] += ok4
                    pr = "shape" if slots[0] < 16 else ("objcolor" if slots[0] < 32 else "bgcolor")
                    conf[(it["role"], pr)] += 1
                    if qi < len(ps):
                        p = ps[qi]; ptot += 1
                        okp = (int(p["obj_slot"]) == it["obj_slot"] and bool(p["is_bg"]) == it["is_bg"])
                        pok += okp; pobj += int(p["obj_slot"]) == it["obj_slot"]
                        if it["is_bg"]: bg_tot += 1; bg_ok += okp
                # state sanity
                exp_mem = 61440 if tag not in ("no_mem", "no_mem_no_comp") else 0
                if st.get("raw_bytes") != 19200 or st.get("compressed_bytes") != (3840 if tag not in ("no_comp",) else 19200):
                    state_bad += 1
        def acc(c, k): return round(100.0 * c[k] / tot[k], 3) if tot[k] else None
        ret[tag] = {"n_prompts": n, "missing": missing, "query_counts": dict(qcounts),
                    "retrieval_acc_pct": {"overall": {"top1": round(100.0 * sum(hit1.values()) / max(1, sum(tot.values())), 3),
                                                      "top2": round(100.0 * sum(hit2.values()) / max(1, sum(tot.values())), 3),
                                                      "top4": round(100.0 * sum(hit4.values()) / max(1, sum(tot.values())), 3)},
                                          "by_role": {r: {"n": tot[r], "top1": acc(hit1, r), "top2": acc(hit2, r), "top4": acc(hit4, r)} for r in ("shape", "objcolor", "bgcolor")}},
                    "role_confusion": {f"{a}->{b}": v for (a, b), v in sorted(conf.items())},
                    "pairing": {"n": ptot, "both_ok_pct": round(100.0 * pok / max(1, ptot), 3), "obj_pct": round(100.0 * pobj / max(1, ptot), 3),
                                "bg_ok_pct": round(100.0 * bg_ok / bg_tot, 3) if bg_tot else None, "n_bg": bg_tot},
                    "state_bad": state_bad}
    res["retrieval_from_debug"] = ret
    json.dump(res, open(OUT / "recompute_metrics.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps({"tags": {k: {"n": v["image"]["n"], "psnr_mean": v["image"]["psnr"]["mean"] if v["image"]["psnr"] else None,
                                    "psnr_median": v["image"]["psnr"]["median"] if v["image"]["psnr"] else None,
                                    "ssim_mean": v["image"]["ssim"]["mean"] if v["image"]["ssim"] else None,
                                    "by_lang": {kk: vv["psnr_mean"] for kk, vv in v["image"]["by_lang"].items()}}
                              for k, v in res["tags"].items()},
                   "eval_compare": res.get("eval_compare", {}).get("tags"),
                   "retrieval": ret, "issues": res["issues"]}, indent=1, ensure_ascii=False))

if __name__ == "__main__":
    main()
