#!/usr/bin/env python3
"""Independent H2 hypercube verifier (remote): recompute PSNR/SSIM, ablation pixel diffs, routing entropy/
top1 stats from debug JSON, permutation mapping/addr invariance, sparse & retrieval checks vs reported tables."""
import csv, hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
H2 = Path("/ship-ai/Hydrogen/h2"); HC = H2 / "results/hypercube"; T = HC / "tables"; OUT = H2 / "verify/out"; OUT.mkdir(parents=True, exist_ok=True)
H1_DATA = H2 / "h1_ref/data"  # read-only H1 reference scenes (128 targets included? h1_ref/data/images128/test present)
def load_rgb(p): return np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
def psnr_u8(a, b):
    a = a.astype(np.float64) / 255.0; b = b.astype(np.float64) / 255.0
    mse = float(np.mean((a - b) ** 2)); return (float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse)), mse
def _win(sigma=1.5, k=11):
    w = np.zeros((k, k)); z = 0.0
    for i in range(-(k // 2), k // 2 + 1):
        for j in range(-(k // 2), k // 2 + 1):
            w[i + k // 2, j + k // 2] = math.exp(-(i * i + j * j) / (2 * sigma * sigma)); z += w[i + k // 2, j + k // 2]
    return w / z
W = _win()
def conv(x, w):
    H, Wd = x.shape; kh, kw = w.shape; out = np.zeros((H - kh + 1, Wd - kw + 1))
    for i in range(kh):
        for j in range(kw): out += w[i, j] * x[i:i + H - kh + 1, j:j + Wd - kw + 1]
    return out
def ssim_rgb(a, b):
    a = a.astype(np.float64) / 255.0; b = b.astype(np.float64) / 255.0; C1, C2 = 1e-4, 9e-4; vals = []
    for c in range(3):
        x = a[:, :, c]; y = b[:, :, c]; mx = conv(x, W); my = conv(y, W)
        sxx = conv(x * x, W) - mx * mx; syy = conv(y * y, W) - my * my; sxy = conv(x * y, W) - mx * my
        vals.append(float((((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sxx + syy + C2))).mean()))
    return float(np.mean(vals))
def pdir(tag):
    cands = {"full": ["h2_image", "h2_image_full", "full"]}.get(tag, [tag, "h2_image_" + tag, tag.replace("h2_image_", "")])
    for c in cands:
        d = HC / "preds" / c
        if d.is_dir() and any(d.glob("*.png")): return d
    return None
def dbgdir(tag):
    for c in ([ "h2_image", "h2_image_full"] if tag == "full" else [tag, "h2_image_" + tag]):
        d = HC / "debug" / c
        if d.is_dir() and any(d.glob("*.json")): return d
    return None
res = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "issues": [], "observations": [], "checks": {}}
# scenes: even zh from H1 ref scenes_test
scenes = [json.loads(l) for l in open(H1_DATA / "scenes_test.jsonl", encoding="utf-8") if l.strip()]
even = [s for s in scenes if int(s["id"][1:]) % 2 == 0]
def target(s):
    cands = []
    if s.get("targets", {}).get("128"):
        cands.append(s["targets"]["128"])
    cands += ["images128/test/" + s["id"] + ".png", "data/images128/test/" + s["id"] + ".png"]
    for cand in cands:
        for base in (H1_DATA, H2 / "h1_ref", Path("/home/ship-2057/dsh-space/tai/hydrogen_h1")):
            p = Path(cand) if Path(cand).is_absolute() else base / cand
            if p.exists(): return load_rgb(p)
            p2 = base / "images128/test" / (s["id"] + ".png") if base.name != "hydrogen_h1" else base / "data/images128/test" / (s["id"] + ".png")
            if p2.exists(): return load_rgb(p2)
    raise FileNotFoundError(s["id"] + " candidates=" + str(cands))
# ---------- 1. PSNR/SSIM recompute vs metrics_summary.csv ----------
full_dir = pdir("full"); full_imgs = {s["id"]: load_rgb(full_dir / f"{s['id']}_zh.png") for s in even}
rep = {}
if (T / "metrics_summary.csv").exists():
    for r in csv.DictReader(open(T / "metrics_summary.csv")): rep[(r["tag"], r["subset"])] = r
ps = {}
for s in even:
    ps[s["id"]] = target(s)
mine = {}
for tag in ["full"] + sorted([d.name for d in (HC / "preds").iterdir() if d.is_dir() and (d / "t0000_zh.png").exists()]):
    tname = "full" if tag == "h2_image" else tag.replace("h2_image_", "")
    d = pdir(tname)
    if d is None: continue
    psnrs = []; ssims = []
    for s in even:
        p = d / f"{s['id']}_zh.png"
        if not p.exists(): continue
        a = load_rgb(p); b = ps[s["id"]]; pv, _ = psnr_u8(a, b); sv = ssim_rgb(a, b)
        psnrs.append(pv); ssims.append(sv)
    mine[tname] = {"n": len(psnrs), "psnr_mean": round(float(np.mean(psnrs)), 5), "ssim_mean": round(float(np.mean(ssims)), 5)}
res["checks"]["metrics_recompute"] = {"mine": mine, "table_matches": {}, "issues": []}
for tag, m in mine.items():
    r = rep.get((tag, "150_even_zh")) or rep.get((tag, "150_even_zh".replace("even_zh", "even_zh")))
    if r is None:
        res["observations"].append(f"{tag}: no metrics_summary row for 150_even_zh (new/control tag?)"); continue
    dp = abs(m["psnr_mean"] - float(r["psnr_mean"])); ds = abs(m["ssim_mean"] - float(r["ssim_mean"]))
    ok = dp <= 2e-4 and ds <= 2e-4
    res["checks"]["metrics_recompute"]["table_matches"][tag] = {"rep_psnr": float(r["psnr_mean"]), "my_psnr": m["psnr_mean"], "rep_ssim": float(r["ssim_mean"]), "my_ssim": m["ssim_mean"], "ok": ok}
    if not ok: res["issues"].append(f"{tag}: PSNR/SSIM mismatch vs metrics_summary (dP={dp:.4f} dS={ds:.4f})")
# 300zh / 600all (from h2_full_300zh / h2_full_600all)
for sub, dname, idset in (("300_zh", "h2_full_300zh", [s for s in scenes]), ("600_all", "h2_full_600all", None)):
    d = HC / "preds" / dname
    if not d.exists(): continue
    psnrs = []; ssims = []
    if sub == "300_zh":
        for s in scenes:
            p = d / f"{s['id']}_zh.png"
            if p.exists(): a = load_rgb(p); b = target(s); pv, _ = psnr_u8(a, b); psnrs.append(pv); ssims.append(ssim_rgb(a, b))
    else:
        for s in scenes:
            for lang in ("zh", "en"):
                p = d / f"{s['id']}_{lang}.png"
                if p.exists(): a = load_rgb(p); b = target(s); pv, _ = psnr_u8(a, b); psnrs.append(pv); ssims.append(ssim_rgb(a, b))
    m = {"n": len(psnrs), "psnr_mean": round(float(np.mean(psnrs)), 5), "ssim_mean": round(float(np.mean(ssims)), 5)}
    res["checks"]["metrics_recompute"][sub] = m
    r = rep.get(("full", sub))
    if r:
        ok = abs(m["psnr_mean"] - float(r["psnr_mean"])) <= 2e-4 and abs(m["ssim_mean"] - float(r["ssim_mean"])) <= 2e-4
        res["checks"]["metrics_recompute"][sub]["rep"] = {"psnr": float(r["psnr_mean"]), "ssim": float(r["ssim_mean"]), "ok": ok}
        if not ok: res["issues"].append(f"full {sub}: PSNR/SSIM mismatch vs table")
# ---------- 2. ablation diffs vs full vs ablation_vs_full.csv ----------
rep_ab = {r["tag"]: r for r in csv.DictReader(open(T / "ablation_vs_full.csv"))} if (T / "ablation_vs_full.csv").exists() else {}
diffs = {}
for tag in sorted(mine):
    d = pdir(tag)
    if d is None: continue
    eq = 0; diffs_mean = []; flips = 0; psnrs_vs = []
    for s in even:
        p = d / f"{s['id']}_zh.png"
        if not p.exists(): continue
        a = full_imgs[s["id"]]; b = load_rgb(p)
        if np.array_equal(a, b): eq += 1
        dif = np.abs(a.astype(np.int16) - b.astype(np.int16))
        diffs_mean.append(float(dif.mean())); flips += int((dif > 0).any(-1).sum())
        pv, _ = psnr_u8(b, a); psnrs_vs.append(pv)
    pm = float(np.mean(psnrs_vs))
    diffs[tag] = {"n": len(psnrs_vs), "n_byte_identical": eq, "mean_abs_u8_diff": round(float(np.mean(diffs_mean)), 4),
                  "pixels_changed_frac": round(flips / (len(psnrs_vs) * 128 * 128), 6), "psnr_vs_full": (round(pm, 5) if math.isfinite(pm) else "inf")}
    r = rep_ab.get(tag)
    if r:
        ok = (int(r["n_byte_identical"]) == eq and abs(float(r["mean_abs_u8_diff"]) - diffs[tag]["mean_abs_u8_diff"]) <= 1e-3 and abs(float(r["pixels_changed_frac"]) - diffs[tag]["pixels_changed_frac"]) <= 2e-6)
        diffs[tag]["table_ok"] = ok
        if not ok: res["issues"].append(f"{tag}: ablation diff mismatch vs ablation_vs_full.csv (mine {diffs[tag]} rep {dict(r)})")
    elif tag != "full": res["observations"].append(f"{tag}: no ablation_vs_full row yet")
res["checks"]["ablation_diffs"] = diffs
# sparse_vs_full per-scene
if (T / "sparse_vs_full.csv").exists():
    rows = {r["scene"]: r for r in csv.DictReader(open(T / "sparse_vs_full.csv"))}
    bad = 0; n = 0
    for s in even:
        p = pdir("sparse") / f"{s['id']}_zh.png"
        if not p.exists() or s["id"] not in rows: continue
        a = full_imgs[s["id"]]; b = load_rgb(p); dif = np.abs(a.astype(np.int16) - b.astype(np.int16)); pv, _ = psnr_u8(b, a)
        r = rows[s["id"]]; n += 1
        if int(r["byte_identical"]) != int(np.array_equal(a, b)) or abs(float(r["mean_abs_u8_diff"]) - float(dif.mean())) > 1e-3 or abs(float(r["changed_pixels_frac"]) - float((dif > 0).any(-1).mean())) > 2e-6 or abs(float(r["psnr_sparse_vs_full"]) - pv) > 2e-3:
            bad += 1
    res["checks"]["sparse_vs_full"] = {"n": n, "mismatches": bad}
    if bad: res["issues"].append(f"sparse_vs_full.csv: {bad}/{n} per-scene rows mismatch")
# ---------- 3. routing recompute from debug ----------
def aggregate(dbg_list):
    out = {"n": len(dbg_list)}
    for tagk in ("q", "r", "e"):
        for key in ("ent_", "maxp_", "cell_nonmajority_", "top1_dims_"):
            vals = [float(d[key + tagk]) for d in dbg_list if (key + tagk) in d]
            out[key + tagk + "_mean"] = round(float(np.mean(vals)), 5) if vals else None
            out[key + tagk + "_std"] = round(float(np.std(vals)), 5) if vals else None
    effs = [np.array(d["mean_p_e"]) for d in dbg_list if "mean_p_e" in d]
    if effs:
        E = np.array(effs); g = E.mean(0)
        out["prompt_eff_l1"] = round(float(np.abs(E - g).mean()), 5)
        t1 = np.array([d["top1_freq_e"] for d in dbg_list if "top1_freq_e" in d])
        out["top1_prompt_std"] = round(float(t1.std(axis=0).mean()), 5); out["top1_dims_used_e"] = int((t1.mean(0) > 0.01).sum())
    return out
routing = {}; top1 = {}
for tag in ["full"] + sorted([d.name for d in (HC / "debug").iterdir() if d.is_dir()]):
    d = dbgdir(tag if tag != "h2_image" else "full")
    if d is None: continue
    dd = [json.load(open(p)) for p in sorted(d.glob("*.json"))]
    if not dd or "ent_e" not in dd[0]:
        routing[tag] = {"n": len(dd), "note": "no routing stats in debug (e.g. no_exec) or untrained"}; continue
    ag = aggregate(dd); routing[tag] = ag
    fq = np.mean([x["top1_freq_q"] for x in dd if "top1_freq_q" in x], axis=0) if any("top1_freq_q" in x for x in dd) else None
    fr = np.mean([x["top1_freq_r"] for x in dd if "top1_freq_r" in x], axis=0) if any("top1_freq_r" in x for x in dd) else None
    fe = np.mean([x["top1_freq_e"] for x in dd if "top1_freq_e" in x], axis=0) if any("top1_freq_e" in x for x in dd) else None
    # verify cell_nonmajority == 1-max(freq), top1_dims == count(freq>0.01) for every sample
    bad = 0
    for x in dd:
        for k in ("q", "r", "e"):
            if f"top1_freq_{k}" in x:
                f = x[f"top1_freq_{k}"]
                if abs((1 - max(f)) - x[f"cell_nonmajority_{k}"]) > 2e-4 or int(sum(1 for v in f if v > 0.01)) != int(x[f"top1_dims_{k}"]) or abs(sum(f) - 1) > 2e-3: bad += 1
    routing[tag]["internal_consistency_bad"] = bad
    routing[tag]["top1_freq_q"] = [round(float(v), 5) for v in fq] if fq is not None else None
    routing[tag]["top1_freq_r"] = [round(float(v), 5) for v in fr] if fr is not None else None
    routing[tag]["top1_freq_e"] = [round(float(v), 5) for v in fe] if fe is not None else None
    if bad: res["issues"].append(f"routing debug {tag}: {bad} inconsistent samples")
res["checks"]["routing"] = routing
# compare routing_summary full rows
if (T / "routing_summary.csv").exists():
    for r in csv.DictReader(open(T / "routing_summary.csv")):
        tag = "full" if r["tag"] == "full" else r["tag"]
        mine_r = routing.get(tag) or routing.get("h2_image_" + tag) or routing.get(tag.replace("h2_image_", ""))
        if not mine_r or mine_r.get("ent_e_mean") is None: continue
        if r["subset"] == "150_even_zh":
            ok = True; msgs = []
            for k in ("ent_q_mean", "ent_r_mean", "ent_e_mean", "maxp_q_mean", "maxp_e_mean", "cell_nonmajority_e_mean", "top1_dims_e_mean", "prompt_eff_l1", "top1_prompt_std", "top1_dims_used_e"):
                if k in r and r[k] not in ("", "nan") and mine_r.get(k) is not None:
                    if abs(float(r[k]) - float(mine_r[k])) > 2e-4: ok = False; msgs.append(f"{k}: rep {r[k]} mine {mine_r[k]}")
            res["checks"].setdefault("routing_table_check", {})[tag] = {"ok": ok, "msgs": msgs}
            if not ok: res["issues"].append(f"routing_summary {tag}: mismatch {msgs[:4]}")
# ---------- 4. permutation/address + retrieval ----------
try:
    import torch
    ck = torch.load(H2 / "models/hypercube/h2_128_full_r1_best.pt", map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    perm = sd["mem_perm"].cpu().numpy().astype(int)
    mapping = list(csv.DictReader(open(T / "permutation_mapping.csv"))) if (T / "permutation_mapping.csv").exists() else []
    m_ok = True; msgs = []
    if mapping:
        for i, r in enumerate(mapping):
            if int(r["new_slot"]) != i or int(r["old_payload_slot"]) != int(perm[i]): m_ok = False; msgs.append(f"row {i} perm")
            inv = int(np.where(perm == int(r["old_slot_to_new"]))[0][0]) if False else None
        # old_slot_to_new = inverse permutation (old slot -> new index)
        inv = np.argsort(perm)
        for i, r in enumerate(mapping):
            if int(r["old_slot_to_new"]) != int(inv[i]): m_ok = False; msgs.append(f"row {i} inv")
            ak = float(sd["addr_key"].float()[i].norm()); av = float(sd["addr_val"].float()[i].flatten().norm())
            if abs(float(r["addr_key_l2"]) - ak) > 1e-3 or abs(float(r["addr_val_l2"]) - av) > 1e-3: m_ok = False; msgs.append(f"row {i} addr norm")
    moved = int((perm != np.arange(48)).sum())
    res["checks"]["permute"] = {"ckpt_step": ck.get("step"), "mem_perm_seed_cfg": ck["cfg"].get("mem_perm_seed"), "perm_moved": moved, "perm_identity": bool(moved == 0),
        "mapping_rows": len(mapping), "mapping_matches_ckpt_and_addr_norms": m_ok, "msgs": msgs[:6],
        "addr_key_l2_mean": round(float(sd["addr_key"].float().norm(dim=-1).mean()), 5), "addr_val_l2_mean": round(float(sd["addr_val"].float().flatten(1).norm(dim=-1).mean()), 5),
        "note": "addr_key/addr_val are buffers; model_h2.memory_bank(permute=True) indexes only content_keys/content_values with mem_perm and adds unchanged addr rows (code inspected)."}
    if not m_ok: res["issues"].append(f"permutation_mapping.csv vs ckpt/addr mismatch: {msgs[:3]}")
    if moved == 0: res["issues"].append("mem_perm is identity")
    # params count
    nparam = sum(v.numel() for k, v in sd.items() if not any(s in k for s in ("addr_key", "addr_val", "mem_perm")))
    res["checks"]["ckpt"] = {"step": ck.get("step"), "val": ck.get("val"), "n_state": len(sd), "params_excl_buffers": nparam, "has_addr_buffers": "addr_key" in sd and "addr_val" in sd, "cfg_keys_of_interest": {k: ck["cfg"].get(k) for k in ("route_ent_floor", "route_ent_ceil", "route_ent_lambda", "mem_perm_seed", "route_seed", "lambda_route_ent") if k in ck["cfg"]}}
except Exception as e:
    import traceback; res["checks"]["permute"] = {"error": traceback.format_exc()[-600:]}; res["issues"].append(f"ckpt/perm check error: {e}")
# retrieval from debug: full & permute
def ret_acc(tag, mapping=None):
    d = dbgdir(tag); dd = [json.load(open(p)) for p in sorted(d.glob("*.json"))]
    n = t1 = t2 = p1 = p2 = 0
    inv = None; perm = None
    if mapping:
        perm = np.array([int(r["old_payload_slot"]) for r in mapping])
    for x in dd:
        tg = x.get("mem_target_slots", []); ti = x.get("top_idx", [])
        for qi, slot in enumerate(tg[:len(ti)]):
            idx = ti[qi]; n += 1; t1 += int(idx[0] == slot); t2 += int(slot in idx)
            if perm is not None:
                # payload match: perm[new_idx] == target_old_slot (model: perm[idx]==slot)
                p1 += int(perm[idx[0]] == slot); p2 += int(any(perm[j] == slot for j in idx))
    return {"n": n, "top1": round(100 * t1 / n, 2) if n else None, "top2": round(100 * t2 / n, 2) if n else None, "payload_top1": round(100 * p1 / n, 2) if n else None, "payload_top2": round(100 * p2 / n, 2) if n else None}
rt = {"full": ret_acc("full"), "permute_memory": ret_acc("permute_memory", mapping if (T / "permutation_mapping.csv").exists() else None), "random_retrieval": ret_acc("random_retrieval")}
res["checks"]["retrieval_debug"] = rt
if (T / "memory_retrieval.csv").exists():
    mr = {r["tag"]: r for r in csv.DictReader(open(T / "memory_retrieval.csv")) if r["subset"] == "150_even_zh"}
    mc = {}
    for tag, v in rt.items():
        if tag in mr and v["n"]:
            r = mr[tag]; ok = abs(float(r["top1_slot_acc"]) * 100 - v["top1"]) < 0.15 and abs(float(r["top2_slot_acc"]) * 100 - v["top2"]) < 0.15
            if tag == "permute_memory": ok = ok and abs(float(r["payload_top1_acc"]) * 100 - v["payload_top1"]) < 0.15 and abs(float(r["payload_top2_acc"]) * 100 - v["payload_top2"]) < 0.15
            mc[tag] = {"ok": ok, "rep": {k: float(r[k]) for k in ("top1_slot_acc", "top2_slot_acc", "payload_top1_acc", "payload_top2_acc")}, "mine_pct": v}
            if not ok: res["issues"].append(f"memory_retrieval {tag}: debug recompute mismatch {v} vs {mc[tag]['rep']}")
    res["checks"]["retrieval_table_check"] = mc
# ---------- 5. routing collapse assessment ----------
def collapse_assess(tag="full"):
    r = routing.get(tag) or {}
    if r.get("ent_e_mean") is None: return {}
    return {"ent_q_mean": r.get("ent_q_mean"), "ent_r_mean": r.get("ent_r_mean"), "ent_e_mean": r.get("ent_e_mean"), "maxp_e_mean": r.get("maxp_e_mean"),
            "cell_nonmajority_e_mean": r.get("cell_nonmajority_e_mean"), "top1_dims_e_mean": r.get("top1_dims_e_mean"), "top1_dims_used_e": r.get("top1_dims_used_e"),
            "top1_prompt_std": r.get("top1_prompt_std"), "prompt_eff_l1": r.get("prompt_eff_l1"), "top1_freq_e": r.get("top1_freq_e"), "top1_freq_q": r.get("top1_freq_q"), "top1_freq_r": r.get("top1_freq_r")}
res["checks"]["routing_collapse"] = collapse_assess("full")
for tagname in ("h2_image_sparse", "sparse"):
    if tagname in routing:
        rs = routing[tagname]
        res["checks"]["sparse_routing"] = {k: rs.get(k) for k in ("n", "ent_e_mean", "maxp_e_mean", "top1_dims_used_e", "top1_freq_e", "cell_nonmajority_e_mean", "top1_freq_q")}
        break
json.dump(res, open(OUT / "hypercube_verify.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({"issues": res["issues"], "observations": res["observations"], "metrics_recompute": {k: v for k, v in res["checks"].get("metrics_recompute", {}).items() if k not in ("mine",)}, "ablation_diffs": res["checks"].get("ablation_diffs"), "sparse_vs_full": res["checks"].get("sparse_vs_full"), "routing_collapse": res["checks"].get("routing_collapse"), "sparse_routing": res["checks"].get("sparse_routing"), "permute": res["checks"].get("permute"), "ckpt": res["checks"].get("ckpt"), "retrieval_debug": res["checks"].get("retrieval_debug"), "retrieval_table_check": res["checks"].get("retrieval_table_check"), "routing_table_check": res["checks"].get("routing_table_check")}, indent=1, ensure_ascii=False)[:9000])
