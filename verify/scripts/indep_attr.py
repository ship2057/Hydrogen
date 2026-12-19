#!/usr/bin/env python3
"""Independent attribute classifier (own MLP on 32x32) trained ONLY on real train split,
evaluated on real test targets and generated H1 images; cross-checks eval-agent's attribute claims."""
import argparse, csv, json, math, os, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

ROOT = Path("/home/ship-2057/dsh-space/tai/hydrogen_h1")
OUT = ROOT / "verify/out"
SHAPES = ["circle", "ring", "square", "triangle", "diamond", "star", "heart", "cross", "plus", "hexagon", "stripes", "checker", "dots"]
COLORS = ["red", "blue", "green", "yellow", "purple", "orange", "cyan", "pink", "white", "black"]
BG_LABELS = COLORS + ["default"]
SIZE = 32

def load_scenes(split): return [json.loads(l) for l in open(ROOT / f"data/scenes_{split}.jsonl")]

def load_img(path):
    im = Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0

def labels_for(scene):
    objs = scene["objects"]
    if scene["mode"] == "pair" or scene.get("count") == 2:
        return {"mode": "pair" if scene["mode"] == "pair" else "single",
                "shape": objs[0]["shape"], "shape_any": [o["shape"] for o in objs],
                "color": objs[0]["color"] or "black", "color_any": [o["color"] or "black" for o in objs],
                "bg": scene["bg"] or "default", "count": "2"}
    o = objs[0]
    return {"mode": "single", "shape": o["shape"], "shape_any": [o["shape"]],
            "color": o["color"] or "black", "color_any": [o["color"] or "black"],
            "bg": scene["bg"] or "default", "count": "2" if scene.get("count") == 2 else "1"}

class MLP(nn.Module):
    def __init__(self, n_cls, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(SIZE * SIZE * 3, hidden), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_cls))
    def forward(self, x): return self.net(x)

def train_task(task, scenes, imgs, labels, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    idx_tr = [i for i, s in enumerate(scenes) if task != "shape" and task != "color" or s["mode"] == "single"]
    X = torch.from_numpy(imgs[idx_tr])
    if task == "shape":
        classes = SHAPES; y = torch.tensor([SHAPES.index(labels[i]["shape"]) for i in idx_tr])
    elif task == "color":
        classes = COLORS; y = torch.tensor([COLORS.index(labels[i]["color"]) for i in idx_tr])
    elif task == "bg":
        classes = BG_LABELS; y = torch.tensor([BG_LABELS.index(labels[i]["bg"]) for i in idx_tr])
    else:
        classes = ["1", "2"]; y = torch.tensor([int(labels[i]["count"]) - 1 for i in idx_tr])
    ids = np.array([int(scenes[i]["id"][1:]) for i in idx_tr])
    val = (ids % 10 == 0); tr = ~val
    m = MLP(len(classes)); opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    Xtr = X[torch.from_numpy(tr)]; ytr = y[torch.from_numpy(tr)]
    Xva = X[torch.from_numpy(val)]; yva = y[torch.from_numpy(val)]
    best = None; best_acc = -1
    for ep in range(12):
        m.train(); perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 256):
            b = perm[i:i + 256]
            opt.zero_grad(); loss = nn.functional.cross_entropy(m(Xtr[b]), ytr[b]); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            va = float((m(Xva).argmax(1) == yva).float().mean())
        if va > best_acc: best_acc = va; best = {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best); m.eval()
    return m, classes, float(best_acc)

def predict(m, classes, imgs):
    X = torch.from_numpy(np.asarray(imgs))
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            out.append(m(X[i:i + 512]).argmax(1).numpy())
    pred = np.concatenate(out) if out else np.array([], dtype=int)
    return [classes[int(p)] for p in pred]


def nn_eval(tr_imgs, tr_labels, eval_imgs, eval_labels, chunk=64):
    """Nearest real-train-target classifier (MSE on 32x32 RGB); independent of trained CNNs/MLP."""
    Xtr = tr_imgs.reshape(len(tr_imgs), -1).astype(np.float32)
    trn = np.sum(Xtr * Xtr, axis=1).astype(np.float32)
    out = {"shape": [], "shape_any": [], "color": [], "color_any": [], "bg": [], "count": []}
    for i in range(0, len(eval_imgs), chunk):
        E = eval_imgs[i:i + chunk].reshape(-1, eval_imgs.shape[1] * eval_imgs.shape[2] * 3).astype(np.float32)
        # dist^2 = |e|^2 + |t|^2 - 2 e.t
        D = (np.sum(E * E, axis=1)[:, None] + trn[None, :] - 2.0 * (E @ Xtr.T))
        idx = np.argmin(D, axis=1)
        for k, j in enumerate(idx):
            l = eval_labels[i + k]; tl = tr_labels[int(j)]
            out["shape"].append(tl["shape"] == l["shape"]); out["shape_any"].append(tl["shape"] in l["shape_any"])
            out["color"].append(tl["color"] == l["color"]); out["color_any"].append(tl["color"] in l["color_any"])
            out["bg"].append(tl["bg"] == l["bg"]); out["count"].append(tl["count"] == l["count"])
    return {k: round(float(np.mean(v)), 4) if v else None for k, v in out.items()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-tags", default="full,full_256")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--train-only", action="store_true")
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--no-nn", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()
    tr_scenes = load_scenes("train"); te_scenes = load_scenes("test")
    tr_labels = [labels_for(s) for s in tr_scenes]; te_labels = [labels_for(s) for s in te_scenes]
    MODEL_PATH = OUT / "indep_attr_models.pt"
    saved = torch.load(str(MODEL_PATH), map_location="cpu", weights_only=False) if (args.reuse and MODEL_PATH.exists()) else None
    tr_imgs = np.stack([load_img(ROOT / "data/images128/train" / f"{s['id']}.png") for s in tr_scenes])
    te_imgs = np.stack([load_img(ROOT / "data/images128/test" / f"{s['id']}.png") for s in te_scenes])
    models = {}
    res = {"train_images": len(tr_scenes), "test_images": len(te_scenes), "tasks": {}, "eval": {}, "issues": []}
    for task in ("shape", "color", "bg", "count"):
        if saved is not None and task in saved:
            classes = saved[task]["classes"]; m = MLP(len(classes)); m.load_state_dict(saved[task]["state_dict"]); m.eval(); va = saved[task]["val_acc"]
        else:
            m, classes, va = train_task(task, tr_scenes, tr_imgs, tr_labels)
        models[task] = (m, classes)
        res["tasks"][task] = {"classes": classes, "train_val_acc": round(va, 4), "params": int(sum(p.numel() for p in m.parameters()))}
    if not args.train_only:
        torch.save({t: {"classes": models[t][1], "state_dict": models[t][0].state_dict(), "val_acc": res["tasks"][t]["train_val_acc"]} for t in models}, str(MODEL_PATH))
    if args.train_only:
        json.dump(res, open(OUT / "indep_attr_train.json", "w"), indent=2, ensure_ascii=False)
        print(json.dumps(res, indent=1, ensure_ascii=False)); return
    # real test target accuracy (single scenes for shape/color; all for bg/count)
    def eval_set(imgs, labels, task):
        m, classes = models[task]
        pred = predict(m, classes, imgs)
        ok = []; anyok = []
        for p, l in zip(pred, labels):
            if task == "shape": ok.append(p == l["shape"]); anyok.append(p in l["shape_any"])
            elif task == "color": ok.append(p == l["color"]); anyok.append(p in l["color_any"])
            elif task == "bg": ok.append(p == l["bg"])
            else: ok.append(p == l["count"])
        return pred, np.array(ok), np.array(anyok)
    target_acc = {}
    single_idx = [i for i, s in enumerate(te_scenes) if s["mode"] == "single"]
    for task in ("shape", "color", "bg", "count"):
        if task in ("shape", "color"):
            pred, ok, anyok = eval_set(te_imgs[single_idx], [te_labels[i] for i in single_idx], task)
            target_acc[task] = {"n": len(ok), "acc_single": round(float(ok.mean()), 4)}
        else:
            pred, ok, anyok = eval_set(te_imgs, te_labels, task)
            target_acc[task] = {"n": len(ok), "acc": round(float(ok.mean()), 4)}
    # pair any-accuracy for shape/color on real targets
    pair_idx = [i for i, s in enumerate(te_scenes) if s["mode"] == "pair"]
    for task in ("shape", "color"):
        pred, ok, anyok = eval_set(te_imgs[pair_idx], [te_labels[i] for i in pair_idx], task)
        target_acc[task]["pair_any_acc"] = round(float(anyok.mean()), 4); target_acc[task]["n_pair"] = int(len(anyok))
    res["real_test_target_acc"] = target_acc
    # independent nearest-real-train-target classifier (no training)
    tr_all_nn = None
    if not args.no_nn:
        tr_all_nn = np.stack([load_img(ROOT / "data/images128/train" / f"{s['id']}.png") for s in tr_scenes])
        nn_real_single = nn_eval(tr_all_nn, tr_labels, te_imgs[single_idx], [te_labels[i] for i in single_idx])
        nn_real_all = nn_eval(tr_all_nn, tr_labels, te_imgs, te_labels)
        res["real_test_target_nn"] = {"single": nn_real_single, "all": nn_real_all}
    # generated images
    preds_root = ROOT / "results/preds"
    eval_out = {}
    for tag in [t.strip() for t in args.eval_tags.split(",") if t.strip()]:
        d = preds_root / tag
        if not d.is_dir(): continue
        rows = []
        for i, sc in enumerate(te_scenes):
            for lang in ("zh", "en"):
                fp = d / f"{sc['id']}_{lang}.png"
                if not fp.exists(): continue
                rows.append((i, lang, fp))
        if not rows: continue
        imgs = np.stack([load_img(fp) for _, _, fp in rows])
        lab = [te_labels[i] for i, _, _ in rows]
        single_idx_g = [k for k, (i, _, _) in enumerate(rows) if te_scenes[i]["mode"] == "single"]
        tag_res = {"n": len(rows)}
        for task in ("shape", "color", "bg", "count"):
            m, classes = models[task]
            pred = predict(m, classes, imgs)
            ok = []; anyok = []
            for p, l in zip(pred, lab):
                if task == "shape": ok.append(p == l["shape"]); anyok.append(p in l["shape_any"])
                elif task == "color": ok.append(p == l["color"]); anyok.append(p in l["color_any"])
                elif task == "bg": ok.append(p == l["bg"])
                else: ok.append(p == l["count"])
            ok = np.array(ok); anyok = np.array(anyok)
            tag_res[task + "_acc"] = round(float(ok.mean()), 4)
            if task in ("shape", "color"):
                tag_res[task + "_any_acc"] = round(float(anyok.mean()), 4)
                sm = np.array([lab[k]["mode"] == "single" for k in range(len(lab))])
                pm = np.array([lab[k]["mode"] != "single" for k in range(len(lab))])
                tag_res[task + "_single_acc"] = round(float(ok[sm].mean()), 4) if sm.any() else None
                tag_res[task + "_pair_any_acc"] = round(float(anyok[pm].mean()), 4) if pm.any() else None
            if task == "bg":
                tag_res["bg_single_acc"] = round(float(np.array([ok[k] and lab[k]["mode"] == "single" for k in range(len(lab))]).sum() / max(1, sum(1 for x in lab if x["mode"] == "single"))), 4)
            if task == "count":
                tag_res["count_pair_acc"] = round(float(np.mean([ok[k] for k in range(len(lab)) if lab[k]["mode"] == "pair"])) if any(x["mode"] == "pair" for x in lab) else 0, 4)
        if tr_all_nn is not None:
            nn_all = nn_eval(tr_all_nn, tr_labels, imgs, lab)
            nn_single = nn_eval(tr_all_nn, tr_labels, imgs[single_idx_g], [lab[i] for i in single_idx_g]) if single_idx_g else {}
            tag_res["nn_all"] = nn_all; tag_res["nn_single"] = nn_single
        eval_out[tag] = tag_res
    res["generated"] = eval_out
    # compare with eval-agent attr_summary.csv (if present)
    asp = ROOT / "results/metrics/attr_summary.csv"
    if asp.exists():
        rows = list(csv.DictReader(open(asp)))
        cmp = {}
        for r in rows:
            if r.get("tag") in eval_out and not r.get("lang"):
                cmp[r["tag"]] = {k: r.get(k) for k in r if k.endswith("_acc")}
        res["eval_agent_claim_vs_indep"] = {"eval": cmp, "indep": eval_out}
    res["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(res, open(OUT / "indep_attr.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))

if __name__ == "__main__":
    main()
