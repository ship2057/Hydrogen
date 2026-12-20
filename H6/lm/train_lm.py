#!/usr/bin/env python3
"""Train H6-LM v0.1 (byte-level, fixed hypercube state, no attention/KV)."""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
from h6lm_core import H6LM

def load_bytes(p): return np.fromfile(p, dtype=np.uint8)

def bigram_baseline(train, val, alpha=0.5):
    # V=256; additive-smoothed bigram; bits/byte on val
    counts = np.zeros((256, 256), dtype=np.float64)
    if len(train) > 1:
        prev = train[:-1].astype(np.int64); cur = train[1:].astype(np.int64)
        np.add.at(counts, (prev, cur), 1)
    row = counts.sum(axis=1, keepdims=True) + alpha * 256
    probs = (counts + alpha) / row
    if len(val) > 1:
        p = probs[val[:-1].astype(np.int64), val[1:].astype(np.int64)]
        return float(-np.log2(p).mean())
    return float("nan")

def val_eval(model, data, device, batch=32, seq=64):
    model.eval(); losses = []; correct = 0; total = 0
    with torch.no_grad():
        n = (len(data) - 1) // (batch * seq)
        for i in range(n):
            start = i * batch * seq
            chunk = data[start:start + batch * seq].reshape(batch, seq)
            x = torch.tensor(chunk[:, :-1], dtype=torch.long, device=device)
            y = torch.tensor(chunk[:, 1:], dtype=torch.long, device=device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            losses.append(float(loss.item())); pred = logits.argmax(-1)
            correct += int((pred == y).sum().item()); total += y.numel()
    mean = float(np.mean(losses)) if losses else float("nan")
    return {"loss": mean, "bits_per_byte": mean / math.log(2), "top1": correct / max(total, 1), "tokens": total}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/home/ship-2057/项目-未知/Hydrogen/H6/lm/data")
    ap.add_argument("--out-dir", default="/home/ship-2057/项目-未知/Hydrogen/H6/lm")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--n-cells", type=int, default=128)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--max-train-bytes", type=int, default=0, help="0 = full corpus; stage-1 can cap to a contiguous subset")
    ap.add_argument("--max-val-bytes", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    os.makedirs(os.path.join(args.out_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "results"), exist_ok=True)
    train = load_bytes(os.path.join(args.data_dir, "train.bin")); val = load_bytes(os.path.join(args.data_dir, "val.bin"))
    if args.max_train_bytes > 0: train = train[:args.max_train_bytes]
    if args.max_val_bytes > 0: val = val[:args.max_val_bytes]
    model = H6LM(n_cells=args.n_cells, d=args.d, hid=args.hid, steps=args.steps).to(args.device)
    print("params", model.param_count(), "state_bytes", model.state_bytes(), "device", args.device, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = args.epochs * (len(train) // (args.batch * args.seq))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=args.lr * 0.1)
    g = np.random.default_rng(args.seed); best = 1e9; t0 = time.time(); global_step = 0
    for ep in range(args.epochs):
        model.train(); n = len(train) // (args.batch * args.seq); losses = []
        for i in range(n):
            start = int(g.integers(0, max(1, len(train) - args.batch * args.seq - 1)))
            chunk = train[start:start + args.batch * args.seq].reshape(args.batch, args.seq)
            x = torch.tensor(chunk[:, :-1], dtype=torch.long, device=args.device)
            y = torch.tensor(chunk[:, 1:], dtype=torch.long, device=args.device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            losses.append(float(loss.item())); global_step += 1
            if global_step % 200 == 0:
                print(f"ep {ep} step {global_step}/{total_steps} loss {np.mean(losses[-200:]):.4f} elapsed {time.time()-t0:.1f}s", flush=True)
        vr = val_eval(model, val, args.device, batch=args.batch, seq=args.seq)
        print(f"val ep {ep}: {vr}", flush=True)
        if vr["loss"] < best:
            best = vr["loss"]; torch.save({"config": {"vocab": 256, "n_cells": args.n_cells, "d": args.d, "hid": args.hid, "steps": args.steps}, "state_dict": model.state_dict()}, os.path.join(args.out_dir, "checkpoints", "h6lm_v0_1.pt"))
    val_res = val_eval(model, val, args.device, batch=args.batch, seq=args.seq)
    bigram = bigram_baseline(train, val)
    metrics = {"params": model.param_count(), "state_bytes_fp32": model.state_bytes(), "state_bytes_fp16": model.state_bytes(2), "n_cells": args.n_cells, "d": args.d, "hid": args.hid, "steps_per_token": args.steps, "vocab": 256, "train_bytes": int(len(train)), "val_bytes": int(len(val)), "epochs": args.epochs, "batch": args.batch, "seq": args.seq, "seed": args.seed, "val": val_res, "bigram_bits_per_byte": bigram, "elapsed_s": time.time() - t0, "no_attention": True, "no_kv": True}
    with open(os.path.join(args.out_dir, "results", "metrics.json"), "w") as f: json.dump(metrics, f, indent=2)
    print("METRICS", json.dumps(metrics, indent=2), flush=True)
    prompts = [b"Hydrogen ", b"def ", b"# H6"]
    with open(os.path.join(args.out_dir, "results", "samples.txt"), "wb") as f:
        for p in prompts:
            s = model.generate(p, n_bytes=160, temperature=0.8, top_k=64, seed=args.seed)
            f.write(b"=== prompt: " + p + b" ===\n" + s + b"\n\n")
    print("GENERATION_DONE", flush=True)

if __name__ == "__main__": main()
