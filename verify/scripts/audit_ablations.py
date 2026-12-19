#!/usr/bin/env python3
"""Independent ablation table recomputation from raw preds PNGs (no lead eval code)."""
import json, math, hashlib
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path("/home/ship-2057/dsh-space/tai/hydrogen_h1")
OUT = ROOT / "verify/out"
sc = [json.loads(l) for l in open(ROOT / "data/scenes_test.jsonl")]
by = {s["id"]: s for s in sc}
def load(p): return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
def psnr(im, tg):
    mse = float(np.mean((im - tg) ** 2)); return 99.0 if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)
tags = sorted([p.name for p in (ROOT / "results/preds").iterdir() if p.is_dir()])
full_hashes = {}; full_ps = {}
for p in sorted((ROOT / "results/preds/full").glob("*.png")):
    sid, lang = p.stem.rsplit("_", 1)
    full_hashes[(sid, lang)] = hashlib.sha256(p.read_bytes()).hexdigest()
    full_ps[(sid, lang)] = psnr(load(p), load(ROOT / by[sid]["targets"]["128"]))
res = {"tags": {}, "issues": []}
all_rows = []
for tag in tags:
    d = ROOT / "results/preds" / tag
    pngs = sorted(d.glob("*.png"))
    if not pngs: continue
    rows = []
    for p in pngs:
        sid, lang = p.stem.rsplit("_", 1); s = by.get(sid)
        if s is None: continue
        im = load(p); sz = im.shape[0]
        tg = load(ROOT / s["targets"][str(sz)])
        pi = next(pp for pp in s["prompts"] if pp["lang"] == lang)
        rows.append({"sid": sid, "lang": lang, "psnr": psnr(im, tg), "sz": sz, "mode": s["mode"], "bg": bool(s["bg"]),
                     "htpl": bool(pi.get("heldout_template")), "tpl": pi["template"],
                     "sha": hashlib.sha256(p.read_bytes()).hexdigest()})
    all_rows.extend(rows)
    if tag == "full":
        fe = [r for r in rows if r["lang"] == "zh" and int(r["sid"][1:]) % 2 == 0]
        res["full_even_zh"] = {"n": len(fe), "psnr_mean": round(float(np.mean([r["psnr"] for r in fe])), 3),
                               "by_template": {tpl: round(float(np.mean([r["psnr"] for r in fe if r["tpl"] == tpl])), 3) for tpl in sorted(set(r["tpl"] for r in fe))}}
    def mean(xs): return round(float(np.mean(xs)), 3) if xs else None
    common = [r for r in rows if r["sz"] == 128 and (r["sid"], r["lang"]) in full_hashes]
    same = sum(1 for r in common if r["sha"] == full_hashes[(r["sid"], r["lang"])])
    t = {"n": len(rows), "sizes": sorted(set(r["sz"] for r in rows)), "langs": sorted(set(r["lang"] for r in rows)),
         "psnr_mean": mean([r["psnr"] for r in rows]), "psnr_median": round(float(np.median([r["psnr"] for r in rows])), 3),
         "psnr_single": mean([r["psnr"] for r in rows if r["mode"] == "single"]),
         "psnr_pair": mean([r["psnr"] for r in rows if r["mode"] == "pair"]),
         "psnr_bg": mean([r["psnr"] for r in rows if r["bg"]]), "psnr_nobg": mean([r["psnr"] for r in rows if not r["bg"]]),
         "psnr_htpl": mean([r["psnr"] for r in rows if r["htpl"]]), "psnr_std": mean([r["psnr"] for r in rows if not r["htpl"]]),
         "n_common_zh150": len(common),
         "full_common_psnr_mean": mean([full_ps[(r["sid"], r["lang"])] for r in common]) if common else None,
         "byte_identical_to_full": same, "byte_diff_from_full": len(common) - same if common else 0,
         "by_template": {}}
    for tpl in sorted(set(r["tpl"] for r in rows)):
        t["by_template"][tpl] = mean([r["psnr"] for r in rows if r["tpl"] == tpl])
    if common and t["full_common_psnr_mean"] is not None:
        t["delta_psnr_vs_full_common"] = round(t["psnr_mean"] - t["full_common_psnr_mean"], 3)
        ckeys = set((r["sid"], r["lang"]) for r in common)
        fc = [r for r in all_rows if r["sz"] == 128 and (r["sid"], r["lang"]) in ckeys]
        t["full_common_single"] = mean([r["psnr"] for r in fc if r["mode"] == "single"])
        t["full_common_pair"] = mean([r["psnr"] for r in fc if r["mode"] == "pair"])
        t["full_common_bg"] = mean([r["psnr"] for r in fc if r["bg"]])
        t["full_common_nobg"] = mean([r["psnr"] for r in fc if not r["bg"]])
    res["tags"][tag] = t
# key claims checks
T = res["tags"]
def chk(name, cond, detail=""):
    if not cond: res["issues"].append(f"claim check failed: {name} {detail}")
if "full_s750" in T and "full" in T:
    chk("full@2000 > full@750 on same 150 zh", T["full"]["psnr_mean"] > T["full_s750"]["psnr_mean"], f"{T['full']['psnr_mean']} vs {T['full_s750']['psnr_mean']}")
    for v in ("no_mem", "no_comp", "mlp_only"):
        if v in T:
            chk(f"{v} (750) drops vs full_s750", T[v]["psnr_mean"] < T["full_s750"]["psnr_mean"] - 0.1, f"{T[v]['psnr_mean']} vs {T['full_s750']['psnr_mean']}")
if "permute_memory" in T:
    chk("permute_memory byte-identical to full", T["permute_memory"]["byte_identical_to_full"] == T["permute_memory"]["n_common_zh150"])
if "sparse" in T:
    res["observations"] = res.get("observations", []) + [f"sparse byte-identical to full on {T['sparse']['byte_identical_to_full']}/{T['sparse']['n_common_zh150']} zh prompts (routing collapse -> top-2 equals dense effective)"]
for v in ("no_exec", "random_routing", "fixed_routing", "no_memory", "random_retrieval", "broken_compress", "no_mem_broken_compress", "no_comp_no_memory"):
    if v in T: chk(f"{v} differs from full", T[v]["byte_identical_to_full"] < T[v]["n_common_zh150"])
if "full" in T:
    F = {"by_template": res.get("full_even_zh", {}).get("by_template", T["full"]["by_template"])}
    for v in ("no_pair", "shuffled_pair", "fixed_pair"):
        if v in T:
            # standard-order templates: single plain unchanged; pair_plain/pair_bg drop; bg drops; wordorder is a known failure case for all
            chk(f"{v} single_plain ~unchanged", T[v]["by_template"].get("single_plain", 0) >= F["by_template"].get("single_plain", 0) - 0.25, f"{T[v]['by_template'].get('single_plain')} vs {F['by_template'].get('single_plain')}")
            chk(f"{v} pair_bg drops", T[v]["by_template"].get("pair_bg", 99) <= F["by_template"].get("pair_bg", 0) - 0.5, f"{T[v]['by_template'].get('pair_bg')} vs {F['by_template'].get('pair_bg')}")
            if v != "fixed_pair":
                chk(f"{v} pair_plain drops", T[v]["by_template"].get("pair_plain", 99) <= F["by_template"].get("pair_plain", 0) - 1.0, f"{T[v]['by_template'].get('pair_plain')} vs {F['by_template'].get('pair_plain')}")
            else:
                chk("fixed_pair pair_plain unchanged (standard order == fixed rule)", abs(T[v]["by_template"].get("pair_plain", 0) - F["by_template"].get("pair_plain", 0)) < 0.05)
    if "pair_wordorder" in F["by_template"]:
        res["observations"] = res.get("observations", []) + [f"held-out pair_wordorder template fails for full and all ablations (PSNR {F['by_template'].get('pair_wordorder')} dB full; min {min(T[t]['by_template'].get('pair_wordorder', 99) for t in T if 'pair_wordorder' in T[t]['by_template'])} / max {max(T[t]['by_template'].get('pair_wordorder', 0) for t in T if 'pair_wordorder' in T[t]['by_template'])}) — pairing ablations cannot be credited/discounted on this template"]
json.dump(res, open(OUT / "ablation_audit.json", "w"), indent=2, ensure_ascii=False)
for k, v in T.items():
    print(f"{k:24s} n={v['n']:3d} psnr={v['psnr_mean']:6.2f} d_full={v.get('delta_psnr_vs_full_common')} single={v['psnr_single']} pair={v['psnr_pair']} bg={v['psnr_bg']} nobg={v['psnr_nobg']} htpl={v['psnr_htpl']} ident={v['byte_identical_to_full']}/{v['n_common_zh150']}")
print("issues:", res["issues"])
print("observations:", res.get("observations"))
