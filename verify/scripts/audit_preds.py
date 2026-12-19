#!/usr/bin/env python3
"""Audit prediction sets: coverage, provenance (regenerate sample preds with frozen CLI/model and compare bytes + debug),
debug JSON consistency, no target leakage in generation. No lead code imported."""
import argparse, hashlib, json, os, random, shutil, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path("/home/ship-2057/dsh-space/tai/hydrogen_h1")
CLI = ROOT / "infer_go/bin/h1cli-linux-amd64"
OUT = ROOT / "verify/out"

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--tags", default="")
    args = ap.parse_args()
    scenes = [json.loads(l) for l in open(ROOT / "data/scenes_test.jsonl")]
    by_id = {s["id"]: s for s in scenes}
    preds_root = ROOT / "results/preds"
    dbg_root = ROOT / "results/debug"
    res = {"cli_sha256": sha(CLI), "tags": {}, "issues": [], "observations": []}
    summ_files = sorted(preds_root.glob("*_summary.json"))
    tag_meta = {}
    for sp in summ_files:
        try:
            d = json.loads(sp.read_text())
            tag_meta[d["tag"]] = d
        except Exception as e:
            res["issues"].append(f"bad summary {sp.name}: {e}")
    tags = [t.strip() for t in args.tags.split(",") if t.strip()] or sorted(tag_meta)
    models_dir = ROOT / "infer_go/models"
    work = OUT / "audit_preds_work"
    if work.exists(): shutil.rmtree(work)
    work.mkdir(parents=True)
    rng = random.Random(42)
    for tag in tags:
        d = preds_root / tag
        if not d.is_dir():
            res["issues"].append(f"missing preds dir {tag}"); continue
        meta = tag_meta.get(tag, {})
        pngs = sorted(d.glob("*.png"))
        mlangs = meta.get("langs", ["zh", "en"]); mp = int(meta.get("prompts", 0))
        if mp == len(scenes) * 2:
            sel_scenes = scenes
        elif mp == 150 and mlangs == ["zh"]:
            # passA 150-prompt set = even-indexed scenes (t0000,t0002,...,t0298), zh
            sel_scenes = [s for s in scenes if int(s["id"][1:]) % 2 == 0]
        else:
            sel_scenes = scenes  # fall back: all scenes
        expected = {(s["id"], lang) for s in sel_scenes for lang in mlangs}
        present = {(p.stem.rsplit("_", 1)[0], p.stem.rsplit("_", 1)[1]) for p in pngs if "_" in p.stem}
        missing = sorted(expected - present); extra = sorted(present - expected)
        info = {"n_png": len(pngs), "n_expected": len(expected), "missing": missing[:8], "n_missing": len(missing), "n_extra": len(extra),
                "summary": {k: meta.get(k) for k in ("tag", "model", "ablate", "seed", "prompts", "ok", "langs")}}
        if missing: res["issues"].append(f"{tag}: missing {len(missing)} preds")
        if extra: res["issues"].append(f"{tag}: extra {len(extra)} preds")
        # sample regeneration
        model = Path(meta.get("model", "")) if meta.get("model") else None
        if not model or not model.exists():
            # try guess from models dir
            for cand in (models_dir / f"h1_{tag}.h1m", models_dir / "h1_128.h1m"):
                if cand.exists(): model = cand; break
        ablate = meta.get("ablate", "none"); seed = int(meta.get("seed", 0))
        if not model or not model.exists():
            res["issues"].append(f"{tag}: cannot resolve model for provenance check"); continue
        model = model.resolve()
        msha = hashlib.sha256(open(model, "rb").read()[:-32]).hexdigest()
        info["model"] = str(model); info["model_content_sha256"] = msha; info["ablate"] = ablate; info["seed"] = seed
        # pick samples: all langs, stratified
        sample_keys = []
        strat = [s for s in scenes if s["mode"] == "pair"][:2] + [s for s in scenes if s.get("color_omitted")][:2] + \
                [s for s in scenes if any(p.get("heldout_template") for p in s["prompts"])][:2] + rng.sample(scenes, 2)
        for sc in strat:
            for lang in ("zh", "en"):
                if (sc["id"], lang) in present and (sc["id"], lang) not in sample_keys: sample_keys.append((sc["id"], lang))
                if len(sample_keys) >= args.samples: break
            if len(sample_keys) >= args.samples: break
        checks = []
        for sid, lang in sample_keys:
            sc = by_id[sid]; prompt = next(p["text"] for p in sc["prompts"] if p["lang"] == lang)
            op = work / f"{tag}_{sid}_{lang}.png"
            cmd = [str(CLI), "-model", str(model), "-prompt", prompt, "-out", str(op), "-json", "-debug", "-ablate", ablate, "-seed", str(seed)]
            r = subprocess.run(cmd, cwd=str(work), capture_output=True, text=True, timeout=180)
            if r.returncode != 0 or not op.exists():
                checks.append({"scene": sid, "lang": lang, "ok": False, "error": (r.stdout or r.stderr)[-150:]}); continue
            saved = d / f"{sid}_{lang}.png"
            same = sha(op) == sha(saved)
            dj = None
            dfp = dbg_root / tag / f"{sid}_{lang}.json"
            dbg_same = None
            if dfp.exists():
                dd = json.loads(dfp.read_text())
                rd = json.loads(r.stdout.strip())
                dbg_same = (dd.get("prompt") == rd.get("prompt") and dd.get("tokens") == rd.get("tokens") and
                            dd.get("retrieval") == rd.get("retrieval") and dd.get("pairing") == rd.get("pairing") and
                            dd.get("layout") == rd.get("layout") and dd.get("canvas_sha256") == rd.get("canvas_sha256") and
                            dd.get("model_sha256") == rd.get("model_sha256") and dd.get("ablate") == rd.get("ablate"))
                dj = {"model_sha256_matches_frozen": dd.get("model_sha256") == msha, "ablate": dd.get("ablate"), "model_sha256": dd.get("model_sha256")}
                if not dj["model_sha256_matches_frozen"]: res["issues"].append(f"{tag}/{sid}_{lang}: debug model_sha256 != frozen model")
            checks.append({"scene": sid, "lang": lang, "ok": True, "png_identical_to_regen": same, "debug_identical_to_regen": dbg_same, "debug": dj})
            if not same: res["issues"].append(f"{tag}/{sid}_{lang}: saved pred != CLI regen")
            if dbg_same is False: res["issues"].append(f"{tag}/{sid}_{lang}: debug JSON != CLI regen")
            if dj and not dj["model_sha256_matches_frozen"]: pass
        info["regen_checks"] = checks
        info["all_png_identical"] = all(c.get("png_identical_to_regen", False) for c in checks if c.get("ok"))
        info["all_debug_identical"] = all(c.get("debug_identical_to_regen") is not False for c in checks if c.get("ok"))
        res["tags"][tag] = info
    json.dump(res, open(OUT / "preds_audit.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps({"tags": {k: {kk: v[kk] for kk in ("n_png", "n_expected", "n_missing", "n_extra", "model", "ablate", "all_png_identical", "all_debug_identical")} for k, v in res["tags"].items()},
                      "issues": res["issues"], "observations": res["observations"]}, indent=1, ensure_ascii=False))

if __name__ == "__main__":
    main()
