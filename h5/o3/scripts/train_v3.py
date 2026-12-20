#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Train Hydrogen H5-O v3 state->text formatter from scratch (new weights, 1600 steps).

Portable: config paths are resolved relative to the H5/o3 root; no /ship-ai paths. No H3/H4
checkpoint is loaded (init_from must be empty). Reads the pre-tokenized >=1M-row synthetic pool
produced by build_data.py / train_tokenizer.py / tokenize_data.py.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from model import ModelConfig, build_model
from tokenizer import ByteBPE, PAD_ID, BOS_ID, EOS_ID
import h5o_core as C

DEFAULTS = {
    "tag": "h5_o_v3", "data_dir": "data", "tokenized_dir": "data/tokenized",
    "tokenizer": "data/tokenizer_v3.json", "val_path": "data/val.jsonl",
    "steps": 1600, "batch_size": 16, "grad_accum": 2, "lr": 1e-3, "min_lr": 1e-4, "warmup": 120,
    "weight_decay": 0.1, "grad_clip": 1.0, "eval_every": 200, "log_every": 100, "probe_every": 400,
    "probe_n": 24, "probe_max_new": 64, "early_stop": 0,
    "max_seq": 1024, "dtype": "bf16", "device": "auto", "seed": 20261228, "init_from": "",
    "vocab_size": 4096, "d_model": 320, "n_layers": 3, "n_heads": 4, "n_kv_heads": 4, "head_dim": 80,
    "ffn_dim": 832, "rope_theta": 10000.0, "norm_eps": 1e-5, "dropout": 0.0,
    "tie_embeddings": True, "use_refiner": False, "refiner_steps": 0, "refiner_nodes": 8,
    "refiner_dim": 64, "routing": "none",
}


def resolve(p):
    if not p:
        return p
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(ROOT, p))


def load_cfg(path):
    with open(path, "r", encoding="utf-8") as f:
        user = json.load(f)
    cfg = dict(DEFAULTS)
    cfg.update({k: v for k, v in user.items() if v is not None})
    return cfg


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class TokenizedPool:
    def __init__(self, tokenized_dir, split):
        prefix = os.path.join(tokenized_dir, split)
        self.ids = np.load(prefix + "_ids.npy", mmap_mode="r")
        self.offsets = np.load(prefix + "_offsets.npy")
        self.prompt_lens = np.load(prefix + "_prompt_lens.npy")
        self.n = int(len(self.offsets) - 1)

    def get(self, i):
        o0, o1 = int(self.offsets[i]), int(self.offsets[i + 1])
        full = np.asarray(self.ids[o0:o1], dtype=np.int64)
        plen = int(self.prompt_lens[i])
        return full, plen


def make_batch(pool, idxs, bos_id=BOS_ID, pad_id=PAD_ID, max_seq=1024):
    seqs = []
    labels = []
    for i in idxs:
        full, plen = pool.get(int(i))
        x = full[:-1]
        y = np.full(len(x), -100, dtype=np.int64)
        mask = max(0, plen - 1)
        if mask < len(y):
            y[mask:] = full[plen:]
        seqs.append(x)
        labels.append(y)
    L = max(len(s) for s in seqs)
    B = len(seqs)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    lab = torch.full((B, L), -100, dtype=torch.long)
    for bi, (x, y) in enumerate(zip(seqs, labels)):
        n = min(len(x), max_seq)
        ids[bi, :n] = torch.from_numpy(x[:n])
        lab[bi, :n] = torch.from_numpy(y[:n])
    return ids, lab


@torch.no_grad()
def eval_loss(model, pool, batch_size, device, max_batches=0):
    model.eval()
    total, toks, nb = 0.0, 0, 0
    for bi in range(0, pool.n, batch_size):
        idxs = list(range(bi, min(bi + batch_size, pool.n)))
        ids, labels = make_batch(pool, idxs)
        ids, labels = ids.to(device), labels.to(device)
        logits = model(ids)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), labels.view(-1), ignore_index=-100, reduction="sum")
        total += float(loss.item())
        toks += int((labels != -100).sum().item())
        nb += 1
        if max_batches and nb >= max_batches:
            break
    model.train()
    return total / max(1, toks), toks


@torch.no_grad()
def greedy_probe(model, tok, rows, device, max_new=64):
    model.eval()
    max_seq = int(getattr(model.cfg, "max_seq", 1024))
    out = []
    for r in rows:
        prompt = r.get("prompt", "")
        state, _q = C.parse_prompt(prompt)
        ids = [BOS_ID] + tok.encode_ids(prompt)
        ids = ids[: max(64, max_seq - max_new - 2)]
        cur = torch.tensor([ids], dtype=torch.long, device=device)
        gen = []
        for _ in range(max_new):
            logits = model(cur)
            nxt = int(torch.argmax(logits[0, -1]).item())
            if nxt == EOS_ID:
                break
            gen.append(nxt)
            cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
            if cur.shape[1] >= max_seq:
                break
        text = tok.decode(gen)
        sc = C.score_task(state, text) if state is not None else {"ok": False}
        out.append({"id": r.get("id"), "task": (state or {}).get("task"), "prompt": prompt, "ref": r.get("response", ""),
                    "gen": text, "ok": bool(sc.get("ok")), "score": sc})
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(HERE, "config_h5_o_v3.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "h5_o_v3"))
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--device", default="")
    ap.add_argument("--dtype", default="")
    ap.add_argument("--resume", default="", help="optional checkpoint to warm-start (not used for release)")
    ap.add_argument("--allow-small", action="store_true", help="smoke-test only: allow <1M train pool")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    if args.steps:
        cfg["steps"] = args.steps
    if args.device:
        cfg["device"] = args.device
    if args.dtype:
        cfg["dtype"] = args.dtype
    os.makedirs(args.out, exist_ok=True)
    seed = int(cfg["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    dev_cfg = str(cfg.get("device", "auto"))
    if dev_cfg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(dev_cfg)
    if device.type != "cuda":
        dtype = "fp32"
    else:
        dtype = str(cfg.get("dtype", "bf16"))
    if dtype not in ("fp32", "bf16", "fp16"):
        dtype = "fp32"
    tok_path = resolve(cfg["tokenizer"])
    tok = ByteBPE.load(tok_path)
    tok_sha = sha256_file(tok_path)
    tok_dir = resolve(cfg["tokenized_dir"])
    train_pool = TokenizedPool(tok_dir, "train")
    val_pool = TokenizedPool(tok_dir, "val")
    if train_pool.n < 1_000_000 and not args.allow_small:
        raise SystemExit("train pool has %d rows (<1,000,000); rebuild data first" % train_pool.n)
    val_path = resolve(cfg["val_path"])
    probe_rows = []
    if os.path.exists(val_path):
        with open(val_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                probe_rows.append(json.loads(line))
                if len(probe_rows) >= int(cfg["probe_n"]):
                    break
    mcfg = ModelConfig(
        vocab_size=int(cfg["vocab_size"]), d_model=int(cfg["d_model"]), n_layers=int(cfg["n_layers"]),
        n_heads=int(cfg["n_heads"]), n_kv_heads=int(cfg["n_kv_heads"]), head_dim=int(cfg["head_dim"]),
        ffn_dim=int(cfg["ffn_dim"]), rope_theta=float(cfg["rope_theta"]), max_seq=int(cfg["max_seq"]),
        norm_eps=float(cfg["norm_eps"]), tie_embeddings=bool(cfg["tie_embeddings"]),
        use_refiner=bool(cfg["use_refiner"]), refiner_nodes=int(cfg["refiner_nodes"]),
        refiner_dim=int(cfg["refiner_dim"]), refiner_steps=int(cfg["refiner_steps"]),
        refiner_routing=str(cfg["routing"]), dropout=float(cfg.get("dropout", 0.0) or 0.0),
    )
    model = build_model(mcfg, seed=seed).to(device)
    n_params = model.num_params()
    init_from = str(cfg.get("init_from") or "")
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        print("[resume] loaded %s step=%s" % (args.resume, ck.get("step")), flush=True)
    elif init_from:
        raise SystemExit("init_from must be empty for the clean-room H5-O v3 from-scratch release")
    n_refiner = sum(p.numel() for p in model.refiner.parameters()) if model.refiner is not None else 0
    tag = cfg.get("tag") or os.path.basename(os.path.abspath(args.out))
    print("[init] tag=%s params=%d backbone=%d refiner=%d device=%s dtype=%s seed=%d train_rows=%d val_rows=%d tok=%s" % (
        tag, n_params, n_params - n_refiner, n_refiner, device, dtype, seed, train_pool.n, val_pool.n, tok_sha[:12]), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), betas=(0.9, 0.95), weight_decay=float(cfg["weight_decay"]))
    steps = int(cfg["steps"])
    warmup = int(cfg["warmup"])
    lr0, lr_min = float(cfg["lr"]), float(cfg["min_lr"])
    use_amp = device.type == "cuda" and dtype in ("bf16", "fp16")
    amp_dtype = torch.bfloat16 if dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dtype == "fp16"))
    batch_size = int(cfg["batch_size"])
    grad_accum = max(1, int(cfg["grad_accum"]))
    eval_every = max(1, int(cfg["eval_every"]))
    log_every = max(1, int(cfg["log_every"]))
    probe_every = int(cfg.get("probe_every", 0) or 0)
    patience = int(cfg.get("early_stop", 0) or 0)
    t0 = time.time()
    rng_np = np.random.default_rng(seed + 1)
    perm = rng_np.permutation(train_pool.n)
    cursor = 0
    tokens_seen = 0
    sup_tokens = 0
    samples_seen = 0
    val_tok = 0

    def save(path, step, vl, extra=None):
        ck = {"format": "h2_ckpt_v1", "config": mcfg.to_dict(),
              "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
              "step": step, "val_loss": vl, "seed": seed, "tag": tag,
              "variant": "state_formatter_from_scratch", "params": n_params, "refiner_params": n_refiner,
              "tokens_seen": tokens_seen, "supervised_tokens": sup_tokens, "samples_seen": samples_seen,
              "elapsed_s": time.time() - t0, "train_args": cfg, "tokenizer_sha256": tok_sha,
              "train_pool_rows": train_pool.n}
        if extra:
            ck.update(extra)
        torch.save(ck, path)

    val_loss, val_tok = eval_loss(model, val_pool, 32, device)
    last_val = val_loss
    save(os.path.join(args.out, "init.pt"), 0, val_loss)
    print("[init] val_loss=%.4f val_tokens=%d init_sha256=%s" % (val_loss, val_tok, sha256_file(os.path.join(args.out, "init.pt"))[:16]), flush=True)
    history = []
    csv_path = os.path.join(args.out, "train_log.csv")
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(["step", "lr", "train_loss", "val_loss", "tokens_seen", "samples_seen", "elapsed_s", "probe_ok", "probe_n"])
    best_val, best_step = val_loss, 0
    bad_evals = 0
    model.train()
    opt.zero_grad(set_to_none=True)
    run_loss, run_n = 0.0, 0
    early_stopped = False
    final_step = 0
    last_probe = None

    def lr_at(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        prog = min(1.0, (step - warmup) / max(1, steps - warmup))
        return lr_min / lr0 + (1.0 - lr_min / lr0) * 0.5 * (1.0 + math.cos(math.pi * prog))

    for step in range(1, steps + 1):
        final_step = step
        lr = lr0 * lr_at(step - 1)
        for g in opt.param_groups:
            g["lr"] = lr
        for _ in range(grad_accum):
            if cursor + batch_size > len(perm):
                perm = rng_np.permutation(train_pool.n)
                cursor = 0
            idxs = perm[cursor:cursor + batch_size]
            cursor += batch_size
            ids, labels = make_batch(train_pool, idxs)
            ids, labels = ids.to(device), labels.to(device)
            ntok = int((labels != -100).sum().item())
            nin = int((ids != PAD_ID).sum().item())
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(ids)
                lm = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), labels.view(-1), ignore_index=-100, reduction="sum") / max(1, ntok)
            if use_amp and dtype == "fp16":
                scaler.scale(lm / grad_accum).backward()
            else:
                (lm / grad_accum).backward()
            tokens_seen += nin
            sup_tokens += ntok
            samples_seen += batch_size
            run_loss += float(lm.item())
            run_n += 1
        if use_amp and dtype == "fp16":
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            opt.step()
        opt.zero_grad(set_to_none=True)
        if step % log_every == 0 or step == steps:
            el = time.time() - t0
            print("[train] step=%d/%d lr=%.2e loss=%.4f tokens=%d elapsed=%.1fs tok/s=%.0f" % (
                step, steps, lr, run_loss / max(1, run_n), tokens_seen, el, tokens_seen / max(el, 1e-9)), flush=True)
            run_loss, run_n = 0.0, 0
        if step % eval_every == 0 or step == steps:
            vl, _vt = eval_loss(model, val_pool, 32, device)
            last_val = vl
            el = time.time() - t0
            improved = vl < best_val
            if improved:
                best_val, best_step = vl, step
                bad_evals = 0
                save(os.path.join(args.out, "best.pt"), step, vl)
            else:
                bad_evals += 1
            probe_ok = probe_n = ""
            if probe_every and (step % probe_every == 0 or step == steps):
                last_probe = greedy_probe(model, tok, probe_rows, device, max_new=int(cfg["probe_max_new"]))
                probe_ok = sum(1 for x in last_probe if x["ok"])
                probe_n = len(last_probe)
                with open(os.path.join(args.out, "probe_step%04d.json" % step), "w", encoding="utf-8") as f:
                    json.dump(last_probe, f, ensure_ascii=False, indent=1)
                print("[probe] step=%d format_ok=%d/%d" % (step, probe_ok, probe_n), flush=True)
            history.append({"step": step, "val_loss": round(vl, 4), "elapsed_s": round(el, 2),
                            "probe_ok": probe_ok, "probe_n": probe_n})
            with open(csv_path, "a", newline="") as f:
                csv.writer(f).writerow([step, lr, round(run_loss / max(1, run_n), 4) if run_n else "", round(vl, 4), tokens_seen, samples_seen,
                                        round(el, 1), probe_ok, probe_n])
            print("[val] step=%d val_loss=%.4f best=%.4f@%d elapsed=%.1fs" % (step, vl, best_val, best_step, el), flush=True)
            if patience and bad_evals >= patience and step < steps:
                early_stopped = True
                print("[early_stop] step=%d best=%.4f@%d" % (step, best_val, best_step), flush=True)
                break
            model.train()
    if not history:
        last_val = val_loss
    save(os.path.join(args.out, "last.pt"), final_step, last_val)
    if patience == 0 and final_step >= steps:
        save(os.path.join(args.out, "best.pt"), final_step, last_val)
        best_val, best_step = last_val, final_step
    elapsed = time.time() - t0
    metrics = {
        "tag": tag, "variant": "state_formatter_from_scratch", "seed": seed, "init_from": "",
        "params": n_params, "backbone_params": n_params - n_refiner, "refiner_params": n_refiner,
        "steps_run": final_step, "steps_requested": steps, "batch_size": batch_size, "grad_accum": grad_accum,
        "effective_batch": batch_size * grad_accum, "lr": lr0, "min_lr": lr_min, "warmup": warmup,
        "weight_decay": float(cfg["weight_decay"]), "dtype": dtype, "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "train_pool_rows": int(train_pool.n), "val_rows": int(val_pool.n),
        "samples_seen": samples_seen, "tokens_seen": tokens_seen, "supervised_tokens": sup_tokens,
        "optimizer_updates": final_step // grad_accum,
        "elapsed_s": round(elapsed, 2), "tokens_per_s": round(tokens_seen / max(elapsed, 1e-9), 0),
        "best_val_loss": best_val, "best_step": best_step, "final_val_loss": last_val,
        "early_stopped": early_stopped, "history": history,
        "tokenizer": tok_path, "tokenizer_sha256": tok_sha,
        "train_tokenized_ids": os.path.join(tok_dir, "train_ids.npy"),
        "best_checkpoint": os.path.join(args.out, "best.pt"),
    }
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out, "config_used.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    print("[done] " + json.dumps({k: metrics[k] for k in ("tag", "params", "steps_run", "train_pool_rows", "samples_seen",
                                                                           "best_val_loss", "best_step", "final_val_loss", "elapsed_s", "early_stopped")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
