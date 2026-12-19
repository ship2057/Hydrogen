#!/usr/bin/env python3
"""Independent retrieval/pairing/content-addressing audit on H1 test prompts (my own reference, no lead code)."""
import argparse, json, math, os, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path("/home/ship-2057/dsh-space/tai/hydrogen_h1")
sys.path.insert(0, str(ROOT / "verify/scripts"))
import h1_ref, h1m

SHAPES = ["circle", "ring", "square", "triangle", "diamond", "star", "heart", "cross", "plus", "hexagon", "stripes", "checker", "dots"]
COLORS = ["red", "blue", "green", "yellow", "purple", "orange", "cyan", "pink", "white", "black"]
S_SLOT = {n: i for i, n in enumerate(SHAPES)}
C_SLOT = {n: i for i, n in enumerate(COLORS)}

def expected_targets(scene, tk):
    """Independent expected slot/role/obj/is_bg per content token from scene parse + prompt text."""
    out = []
    for p in scene["prompts"]:
        ids = tk.tokenize(p["text"])
        bg = scene.get("bg"); objs = scene["objects"]
        bg_assigned = 0; shape_i = 0; obj_color_i = 0
        items = []
        for pos, tid in enumerate(ids):
            t = tk.tokens[tid]
            if t["kind"] == "shape":
                oi = min(shape_i, len(objs) - 1); shape_i += 1
                items.append({"qi": len(items), "token_index": pos, "text": t["text"], "kind": "shape", "role": "shape",
                              "slot": S_SLOT[t["concept"]], "obj_slot": oi, "is_bg": False})
            elif t["kind"] == "color":
                c = t["concept"]
                if bg is not None and c == bg and bg_assigned < 1:
                    bg_assigned += 1
                    items.append({"qi": len(items), "token_index": pos, "text": t["text"], "kind": "color", "role": "bgcolor",
                                  "slot": 32 + C_SLOT[c], "obj_slot": 0, "is_bg": True})
                else:
                    oi = min(obj_color_i, len(objs) - 1); obj_color_i += 1
                    items.append({"qi": len(items), "token_index": pos, "text": t["text"], "kind": "color", "role": "objcolor",
                                  "slot": 16 + C_SLOT[c], "obj_slot": oi, "is_bg": False})
        out.append({"lang": p["lang"], "text": p["text"], "template": p["template"], "items": items})
    return out

def psnr_u8(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10.0 * math.log10(255.0 * 255.0 / mse)

def load_img(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)

def quant(img):
    return np.clip(np.floor(img.transpose(1, 2, 0).astype(np.float64) * 255.0 + 0.5), 0, 255).astype(np.uint8)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "infer_go/models/h1_128.h1m"))
    ap.add_argument("--tag", default="128")
    args = ap.parse_args()
    t0 = time.time()
    d, params = h1m.load_canonical(args.model)
    cfg = d["manifest"]["config"]
    ref = h1_ref.H1Ref(params, cfg, d["vocab"], dtype=np.float64)
    tk = ref.tok
    scenes = [json.loads(l) for l in open(ROOT / "data/scenes_test.jsonl")]
    outdir = ROOT / "verify/out/retrieval"; outdir.mkdir(parents=True, exist_ok=True)
    rows = []; detail = []
    hit1 = Counter(); hit2 = Counter(); hit4 = Counter(); tot = Counter()
    role_conf = Counter(); pair_tot = 0; pair_ok = 0; pair_obj_ok = 0; pair_bg_ok = 0; bg_tot = 0; bg_ok = 0
    per_prompt_q = Counter(); n_prompts = 0
    for sc in scenes:
        exps = expected_targets(sc, tk)
        # use zh prompt for main retrieval audit; also en
        for pe in exps:
            r = ref.forward(pe["text"], semantics="go", pad_evidence="model")
            Q = r["Q"]
            n_prompts += 1; per_prompt_q[Q] += 1
            cos_all = r["ret"]["cos"]  # [8,48]
            sinks = r["ret"]["sinks"]
            rec = {"scene": sc["id"], "lang": pe["lang"], "prompt": pe["text"], "Q": Q, "items": []}
            for it in pe["items"]:
                qi = it["qi"]
                if qi >= Q: continue
                order = np.argsort(-cos_all[qi], kind="stable")
                top1 = int(order[0]); top2 = [int(x) for x in order[:2]]; top4 = [int(x) for x in order[:4]]
                # Go debug top slots (from my ref go retrieval)
                go_slots = sinks[qi]["slot"]
                ok1 = (top1 == it["slot"]); ok2 = (it["slot"] in top2); ok4 = (it["slot"] in top4)
                tot[it["role"]] += 1; hit1[it["role"]] += ok1; hit2[it["role"]] += ok2; hit4[it["role"]] += ok4
                pred_role = "shape" if top1 < 16 else ("objcolor" if top1 < 32 else "bgcolor")
                role_conf[(it["role"], pred_role)] += 1
                obj_pred = int(r["obj_sel"][qi]); bg_pred = bool(r["bg_sel"][qi])
                pair_tot += 1; pair_obj_ok += (obj_pred == it["obj_slot"]); pair_ok += (obj_pred == it["obj_slot"] and bg_pred == it["is_bg"])
                if it["role"] == "bgcolor" or it["is_bg"]:
                    bg_tot += 1; bg_ok += (bg_pred == it["is_bg"] and obj_pred == it["obj_slot"])
                rec["items"].append({"qi": qi, "role": it["role"], "expected_slot": it["slot"], "expected_obj": it["obj_slot"], "expected_bg": it["is_bg"],
                                     "top1": top1, "top2": top2, "top4": top4, "go_top_slots": go_slots, "cos_top1": float(cos_all[qi][top1]),
                                     "hit1": bool(ok1), "hit2": bool(ok2), "hit4": bool(ok4),
                                     "obj_pred": obj_pred, "bg_pred": bg_pred, "pair_ok": bool(obj_pred == it["obj_slot"] and bg_pred == it["is_bg"])})
            detail.append(rec)
    def acc(c, key):
        return round(100.0 * c[key] / tot[key], 3) if tot[key] else None
    summary = {"model": args.model, "n_prompts": n_prompts, "n_content_queries": sum(tot.values()),
               "per_prompt_query_counts": dict(per_prompt_q),
               "retrieval_acc_pct": {"overall": {"top1": round(100.0 * sum(hit1.values()) / sum(tot.values()), 3),
                                                 "top2": round(100.0 * sum(hit2.values()) / sum(tot.values()), 3),
                                                 "top4": round(100.0 * sum(hit4.values()) / sum(tot.values()), 3)},
                                     "by_role": {r: {"n": tot[r], "top1": acc(hit1, r), "top2": acc(hit2, r), "top4": acc(hit4, r)} for r in ("shape", "objcolor", "bgcolor")}},
               "role_confusion": {f"{a}->{b}": v for (a, b), v in sorted(role_conf.items())},
               "pairing": {"n": pair_tot, "both_ok_pct": round(100.0 * pair_ok / pair_tot, 3), "obj_slot_pct": round(100.0 * pair_obj_ok / pair_tot, 3),
                           "bg_ok_pct_of_bg": round(100.0 * bg_ok / bg_tot, 3) if bg_tot else None, "n_bg": bg_tot},
               "elapsed_s": round(time.time() - t0, 1)}
    json.dump(summary, open(outdir / f"retrieval_audit_{args.tag}.json", "w"), indent=2, ensure_ascii=False)
    json.dump(detail, open(outdir / f"retrieval_details_{args.tag}.json", "w"), ensure_ascii=False)
    print(json.dumps(summary, indent=1, ensure_ascii=False))

if __name__ == "__main__":
    main()
