#!/usr/bin/env python3
"""Hydrogen H1 trainer (CPU; PyTorch dev-machine only)."""
from __future__ import annotations
import argparse
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from model import H1Model, default_config, make_batch, N_QUERIES, N_SLOTS, RAW_DIM, Z_DIM, D_KEY, D_H, PATCH

DATA = ROOT / "data"


class H1Dataset(Dataset):
    def __init__(self, split, size, preload=True, max_items=None, lang=None):
        self.scenes = [json.loads(l) for l in open(DATA / f"scenes_{split}.jsonl", encoding="utf-8")]
        self.size = size
        self.items = []
        for sc in self.scenes:
            if sc["mode"] == "pair":
                lay = 3
            elif sc.get("count", 1) == 2:
                lay = 4
            elif sc.get("position") == "left":
                lay = 1
            elif sc.get("position") == "right":
                lay = 2
            else:
                lay = 0
            for p in sc["prompts"]:
                if lang and p["lang"] != lang:
                    continue
                self.items.append({
                    "scene_id": sc["id"], "lang": p["lang"], "text": p["text"], "template": p["template"],
                    "heldout_template": p["heldout_template"],
                    "token_ids": p["token_ids"], "token_targets": p["token_targets"],
                    "layout": lay,
                    "image_path": sc.get("targets", {}).get(str(size), f"data/images{size}/{split}/{sc['id']}.png"),
                    "scene": sc,
                })
        if max_items is not None and len(self.items) > max_items:
            # deterministic stride subset
            rng = random.Random(1234)
            idx = sorted(rng.sample(range(len(self.items)), max_items))
            self.items = [self.items[i] for i in idx]
        self.preload = preload
        self.images = None
        if preload:
            arr = np.zeros((len(self.items), 3, size, size), dtype=np.uint8)
            for i, it in enumerate(self.items):
                im = Image.open(ROOT / it["image_path"]).convert("RGB")
                arr[i] = np.asarray(im, dtype=np.uint8).transpose(2, 0, 1)
            self.images = torch.from_numpy(arr)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        if self.images is not None:
            img = self.images[i].float() / 255.0
        else:
            im = Image.open(ROOT / it["image_path"]).convert("RGB")
            img = torch.from_numpy(np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0)
        out = dict(it); out["image"] = img
        return out


def collate(samples):
    return samples


def compute_losses(model, out, batch, lambdas):
    pred = out["image"]; target = batch["images"]
    mse = ((pred - target) ** 2).mean()
    l1 = (pred - target).abs().mean()
    L = mse + lambdas["l1"] * l1
    stats = {"mse": float(mse.detach()), "l1": float(l1.detach())}
    acc = {}
    if model.use_memory and out["ret"] is not None:
        ret = out["ret"]
        B = pred.shape[0]
        mask = batch["content_mask"] & (batch["target_slot"] >= 0)
        logits = ret["logits"]  # [B,8,K]
        tgt = batch["target_slot"].clone()
        tgt[~mask] = 0
        ce = F.cross_entropy(logits.reshape(-1, N_SLOTS), tgt.reshape(-1), reduction="none").reshape(B, N_QUERIES)
        ce = (ce * mask.float()).sum() / mask.float().sum().clamp(min=1)
        # pairing losses
        obj_mask = batch["content_mask"] & (batch["target_obj"] >= 0)
        to = batch["target_obj"].clone(); to[~obj_mask] = 0
        ce_obj = F.cross_entropy(out["pair_obj_logits"].reshape(-1, 2), to.reshape(-1), reduction="none").reshape(B, N_QUERIES)
        ce_obj = (ce_obj * obj_mask.float()).sum() / obj_mask.float().sum().clamp(min=1)
        bg_mask = batch["content_mask"] & (batch["target_is_bg"] >= 0)
        tb = batch["target_is_bg"].clone(); tb[~bg_mask] = 0
        ce_bg = F.cross_entropy(out["pair_bg_logits"].reshape(-1, 2), tb.reshape(-1), reduction="none").reshape(B, N_QUERIES)
        ce_bg = (ce_bg * bg_mask.float()).sum() / bg_mask.float().sum().clamp(min=1)
        L = L + lambdas["ret"] * ce + lambdas["pair"] * (ce_obj + ce_bg)
        stats.update({"ret_ce": float(ce.detach()), "pair_ce": float((ce_obj + ce_bg).detach())})
        with torch.no_grad():
            pred_slot = ret["top_idx"][..., 0]
            top2 = (ret["top_idx"] == tgt[..., None]).any(-1)
            top1ok = ((pred_slot == tgt) & mask).float().sum()
            top2ok = (top2 & mask).float().sum()
            n = mask.float().sum().clamp(min=1)
            stats["ret_top1"] = float(top1ok / n); stats["ret_top2"] = float(top2ok / n)
            pob = out["pair_obj_logits"].argmax(-1)
            pbg = out["pair_bg_logits"].argmax(-1)
            obj_ok = ((pob == batch["target_obj"]) & obj_mask).float().sum()
            bg_ok = ((pbg == batch["target_is_bg"]) & bg_mask).float().sum()
            stats["pair_obj"] = float(obj_ok / obj_mask.float().sum().clamp(min=1))
            stats["pair_bg"] = float(bg_ok / bg_mask.float().sum().clamp(min=1))
        lay_logits = out["layout_logits"]
        lay_tgt = batch["layout"]
        ce_lay = F.cross_entropy(lay_logits, lay_tgt)
        L = L + lambdas.get("layout", 0.2) * ce_lay
        with torch.no_grad():
            stats["layout_ce"] = float(ce_lay.detach())
            stats["layout_acc"] = float((lay_logits.argmax(-1) == lay_tgt).float().mean())
    # route entropy (encourage structured, non-uniform routing)
    with torch.no_grad():
        pass
    ent = 0.0
    for name in ("q", "r", "eff"):
        p = out[name].clamp(min=1e-9)
        ent = ent + (-(p * p.log()).sum(-1)).mean()
    L = L + lambdas["route"] * ent
    stats["route_ent"] = float(ent.detach()) if torch.is_tensor(ent) else float(ent)
    return L, stats


def run_val(model, val_loader, lambdas, max_batches=100):
    model.eval()
    agg = {}
    n = 0
    with torch.no_grad():
        for bi, batch in enumerate(val_loader):
            if bi >= max_batches:
                break
            batch = make_batch(batch)
            batch = {k: v for k, v in batch.items() if v is not None}
            out = model(batch)
            _, st = compute_losses(model, out, batch, lambdas)
            for k, v in st.items():
                agg[k] = agg.get(k, 0.0) + v
            n += 1
    model.train()
    return {k: v / max(1, n) for k, v in agg.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=128, choices=[128, 256])
    ap.add_argument("--variant", default="full", choices=["full", "no_mem", "no_comp", "mlp_only"])
    ap.add_argument("--tag", default="h1_128_full")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--init-from", default="")
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--val-n", type=int, default=320)
    ap.add_argument("--val-batches", type=int, default=10)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--max-items", type=int, default=0)
    ap.add_argument("--no-preload", action="store_true")
    ap.add_argument("--resume", default="")
    ap.add_argument("--lambda-ret", type=float, default=0.2)
    ap.add_argument("--lambda-pair", type=float, default=0.2)
    ap.add_argument("--lambda-route", type=float, default=0.001)
    ap.add_argument("--lambda-layout", type=float, default=0.2)
    ap.add_argument("--no-val", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    outdir = ROOT / "train_export"; (outdir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "runs").mkdir(parents=True, exist_ok=True)
    run_csv = ROOT / "results" / "runs" / f"{args.tag}_train.csv"
    val_csv = ROOT / "results" / "runs" / f"{args.tag}_val.csv"
    cfg = default_config(args.size, args.variant)
    cfg["lambda_ret"] = args.lambda_ret; cfg["lambda_pair"] = args.lambda_pair; cfg["lambda_route"] = args.lambda_route; cfg["lambda_layout"] = args.lambda_layout
    vocab = json.load(open(DATA / "vocab.json", encoding="utf-8"))
    V = len(vocab["tokens"])
    model = H1Model(cfg, V)
    if args.init_from:
        ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
        sd = ck["state_dict"] if "state_dict" in ck else ck
        cur = model.state_dict()
        loaded, skipped = [], []
        for k, v in sd.items():
            if k in cur and cur[k].shape == v.shape:
                cur[k] = v.clone(); loaded.append(k)
            else:
                skipped.append(k)
        model.load_state_dict(cur)
        print(f"[init] loaded {len(loaded)} tensors from {args.init_from}; skipped {skipped}")
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        print(f"[resume] {args.resume} step={ck.get('step')}")
    nparams = sum(p.numel() for p in model.parameters())
    print(f"[model] tag={args.tag} variant={args.variant} size={args.size} params={nparams:,} (text encoder subpart included)")
    train_ds = H1Dataset("train", args.size, preload=not args.no_preload, max_items=(args.max_items or None))
    val_ds = H1Dataset("val", args.size, preload=True, max_items=args.val_n) if not args.no_val else None
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, collate_fn=collate, num_workers=0, drop_last=False) if val_ds else None
    lambdas = {"l1": 0.2, "ret": args.lambda_ret, "pair": args.lambda_pair, "route": args.lambda_route, "layout": args.lambda_layout}
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.999))
    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / max(1, args.warmup)
        t = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * min(1.0, t)))
    fields = ["step", "loss", "mse", "l1", "ret_ce", "pair_ce", "layout_ce", "ret_top1", "ret_top2", "pair_obj", "pair_bg", "layout_acc", "route_ent", "lr", "ms"]
    vfields = ["step", "val_loss", "val_mse", "val_l1", "val_ret_top1", "val_ret_top2", "val_pair_obj", "val_pair_bg", "val_layout_acc", "val_route_ent"]
    def write_header(path, fs):
        if not path.exists():
            with open(path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=fs).writeheader()
    write_header(run_csv, fields); write_header(val_csv, vfields)
    model.train()
    step = 0; best = 1e9; t0 = time.time(); last_log = time.time(); running = {}
    while step < args.steps:
        for batch in train_loader:
            if step >= args.steps:
                break
            batch = make_batch(batch)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            batch = {k: (v.float() if k == "images" else v) for k, v in batch.items()}
            tf = time.time()
            out = model(batch)
            L, st = compute_losses(model, out, batch, lambdas)
            opt.zero_grad(set_to_none=True)
            L.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ms = (time.time() - tf) * 1000
            for k, v in st.items():
                running[k] = running.get(k, 0.0) + v
            running["loss"] = running.get("loss", 0.0) + float(L.detach())
            step += 1
            if step % args.log_every == 0 or step == 1:
                row = {"step": step}
                for k in ["loss", "mse", "l1", "ret_ce", "pair_ce", "layout_ce", "ret_top1", "ret_top2", "pair_obj", "pair_bg", "layout_acc", "route_ent"]:
                    row[k] = round(running.get(k, 0.0) / args.log_every if step > 1 else running.get(k, 0.0), 5)
                row["lr"] = round(lr_at(step), 7); row["ms"] = round(ms, 1)
                with open(run_csv, "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=fields).writerow(row)
                running = {}
                print(f"[{args.tag}] step {step}/{args.steps} loss {row['loss']:.4f} mse {row['mse']:.4f} l1 {row['l1']:.4f} retCE {row['ret_ce']:.3f} top1 {row['ret_top1']:.2f} pairObj {row['pair_obj']:.2f} pairBg {row['pair_bg']:.2f} layAcc {row['layout_acc']:.2f} ent {row['route_ent']:.2f} {ms:.0f}ms", flush=True)
            if val_loader is not None and ((args.val_every and step % args.val_every == 0) or step == args.steps):
                vs = run_val(model, val_loader, lambdas, max_batches=args.val_batches)
                # val_loss approximate: combine image + retrieval etc.
                vrow = {"step": step}
                for k in ["mse", "l1", "ret_top1", "ret_top2", "pair_obj", "pair_bg", "layout_acc", "route_ent"]:
                    vrow["val_" + k] = round(vs.get(k, 0.0), 5)
                vrow["val_loss"] = round(vs.get("mse", 0.0) + 0.2 * vs.get("l1", 0.0), 5)
                with open(val_csv, "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=vfields).writerow(vrow)
                score = vrow["val_loss"]
                flag = ""
                if score < best:
                    best = score; flag = " *best*"
                    torch.save({"step": step, "cfg": cfg, "vocab": vocab, "state_dict": model.state_dict(), "val": vrow, "args": vars(args)}, outdir / "checkpoints" / f"{args.tag}_best.pt")
                print(f"[{args.tag}] VAL step {step}: {vrow}{flag}", flush=True)
            if args.save_every and step % args.save_every == 0:
                torch.save({"step": step, "cfg": cfg, "vocab": vocab, "state_dict": model.state_dict(), "args": vars(args)}, outdir / "checkpoints" / f"{args.tag}_last.pt")
    torch.save({"step": step, "cfg": cfg, "vocab": vocab, "state_dict": model.state_dict(), "args": vars(args)}, outdir / "checkpoints" / f"{args.tag}_last.pt")
    print(f"[{args.tag}] done step={step} best_val={best:.5f} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
