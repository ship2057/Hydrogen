# SPDX-License-Identifier: AGPL-3.0-or-later
"""Train Hydrogen H2 tiny LLM from scratch (baseline / hypercube / random_routing).

Usage (GPU0):
  HIP_VISIBLE_DEVICES=0 python train.py --data-dir data_llm --tokenizer tokenizer.json \
      --variant hypercube --tag tinyllm_hc --steps 4000 --batch-size 32 --seed 20261219
"""
import argparse
import csv
import json
import math
import os
import random
import time
from dataclasses import asdict

import torch
import torch.nn.functional as F

from model import ModelConfig, build_model, TinyLLM
from tokenizer import ByteBPE, PAD_ID, EOS_ID, BOS_ID


def load_examples(path, tok, max_seq, skip_long=True):
    exs = []
    skipped = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            prompt = ex["prompt"]
            resp = ex.get("response", ex.get("teacher_response", ""))
            if not isinstance(resp, str) or not resp:
                continue
            p_ids = tok.encode_ids(prompt)
            r_ids = tok.encode_ids(resp)
            if not r_ids:
                continue
            # causal LM: logits at position i predict token i+1; supervise only response + EOS
            full = [BOS_ID] + p_ids + r_ids + [EOS_ID]
            ids = full[:-1]
            labels = [-100] * len(p_ids) + r_ids + [EOS_ID]
            if len(ids) > max_seq:
                if skip_long:
                    skipped += 1
                    continue
                ids = ids[:max_seq]
                labels = labels[:max_seq]
            exs.append({"ids": ids, "labels": labels, "task": ex.get("task", ""), "intent": ex.get("intent", ""), "id": ex.get("id", "")})
    return exs, skipped


def collate(batch, pad_id=PAD_ID):
    L = max(len(b["ids"]) for b in batch)
    B = len(batch)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    labels = torch.full((B, L), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["ids"])
        ids[i, :n] = torch.tensor(b["ids"], dtype=torch.long)
        labels[i, :n] = torch.tensor(b["labels"], dtype=torch.long)
    return ids, labels


@torch.no_grad()
def evaluate(model, examples, batch_size, device, max_batches=None):
    model.eval()
    total_loss = 0.0
    total_tok = 0
    rng = random.Random(12345)
    order = list(range(len(examples)))
    rng.shuffle(order)
    n_batches = (len(order) + batch_size - 1) // batch_size
    if max_batches is not None:
        n_batches = min(n_batches, max_batches)
    for bi in range(n_batches):
        idx = order[bi * batch_size:(bi + 1) * batch_size]
        batch = [examples[i] for i in idx]
        ids, labels = collate(batch)
        ids = ids.to(device)
        labels = labels.to(device)
        logits = model(ids)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), labels.view(-1), ignore_index=-100, reduction="sum")
        ntok = int((labels != -100).sum().item())
        total_loss += float(loss.item())
        total_tok += ntok
    model.train()
    return total_loss / max(1, total_tok), total_tok


def build_cfg(args):
    cfg = ModelConfig(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_heads,
        head_dim=args.d_model // args.n_heads,
        ffn_dim=args.ffn_dim,
        rope_theta=args.rope_theta,
        max_seq=args.max_seq,
        norm_eps=args.norm_eps,
        tie_embeddings=True,
        use_refiner=args.variant in ("hypercube", "random_routing"),
        refiner_nodes=args.refiner_nodes,
        refiner_dim=args.refiner_dim,
        refiner_steps=args.refiner_steps,
        refiner_routing=("random" if args.variant == "random_routing" else "content"),
        refiner_tau=args.refiner_tau,
        refiner_alpha_init=args.refiner_alpha_init,
        refiner_entropy_lambda=args.entropy_lambda,
        refiner_balance_lambda=args.balance_lambda,
    )
    if args.variant == "baseline":
        # baseline = no_exec T=0: same backbone config, no refiner
        cfg.use_refiner = False
        cfg.refiner_steps = 0
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--variant", choices=["baseline", "hypercube", "random_routing"], default="baseline")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--min-lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--val-max-examples", type=int, default=0, help="0 = full val set")
    ap.add_argument("--out-dir", default="checkpoints")
    ap.add_argument("--results-dir", default="../results/llm")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--max-train-examples", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=1)
    # model dims
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--ffn-dim", type=int, default=1408)
    ap.add_argument("--rope-theta", type=float, default=10000.0)
    ap.add_argument("--norm-eps", type=float, default=1e-5)
    # refiner
    ap.add_argument("--refiner-nodes", type=int, default=8)
    ap.add_argument("--refiner-dim", type=int, default=64)
    ap.add_argument("--refiner-steps", type=int, default=4)
    ap.add_argument("--refiner-tau", type=float, default=1.0)
    ap.add_argument("--refiner-alpha-init", type=float, default=0.1)
    ap.add_argument("--entropy-lambda", type=float, default=0.01)
    ap.add_argument("--balance-lambda", type=float, default=0.01)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tok = ByteBPE.load(args.tokenizer)
    assert tok.vocab_size == args.vocab_size, (tok.vocab_size, args.vocab_size)
    train_path = os.path.join(args.data_dir, "train.jsonl")
    val_path = os.path.join(args.data_dir, "val.jsonl")
    train_exs, skip_tr = load_examples(train_path, tok, args.max_seq)
    val_exs, skip_va = load_examples(val_path, tok, args.max_seq)
    if args.max_train_examples:
        train_exs = train_exs[: args.max_train_examples]
    if args.val_max_examples:
        val_exs = val_exs[: args.val_max_examples]
    print(f"[data] train={len(train_exs)} (skipped {skip_tr} long) val={len(val_exs)} (skipped {skip_va} long)", flush=True)

    cfg = build_cfg(args)
    model = build_model(cfg, seed=args.seed).to(device)
    n_params = model.num_params()
    n_refiner = sum(p.numel() for p in model.refiner.parameters()) if model.refiner is not None else 0
    print(f"[model] variant={args.variant} params={n_params:,} refiner={n_refiner:,} cfg={cfg.to_dict()}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)

    def lr_at(step):
        if step < args.warmup:
            return (step + 1) / max(1, args.warmup)
        prog = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
        return args.min_lr / args.lr + (1.0 - args.min_lr / args.lr) * 0.5 * (1.0 + math.cos(math.pi * prog))

    use_amp = (args.dtype == "bf16" and device.type == "cuda")
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    batch_rng = random.Random(args.seed + 777)
    order = list(range(len(train_exs)))
    cursor = 0
    tokens_seen = 0
    sup_tokens = 0
    t0 = time.time()
    best_val = float("inf")
    best_step = -1
    history = []
    csv_path = os.path.join(args.results_dir, f"train_{args.tag}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "lr", "train_loss", "val_loss", "tokens_seen", "sup_tokens", "elapsed_s", "route_entropy", "load_balance"])

    def save_ckpt(path, step, val_loss):
        ck = {
            "format": "h2_ckpt_v1",
            "config": cfg.to_dict(),
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "step": step,
            "val_loss": val_loss,
            "seed": args.seed,
            "tag": args.tag,
            "variant": args.variant,
            "params": n_params,
            "refiner_params": n_refiner,
            "tokens_seen": tokens_seen,
            "sup_tokens": sup_tokens,
            "elapsed_s": time.time() - t0,
            "train_args": vars(args),
        }
        torch.save(ck, path)

    # initial val
    val_loss, val_tok = evaluate(model, val_exs, args.batch_size, device)
    print(f"[val] step=0 val_loss={val_loss:.4f} tokens={val_tok}", flush=True)
    best_val = val_loss

    model.train()
    opt.zero_grad(set_to_none=True)
    running_loss = 0.0
    running_ent = 0.0
    running_bal = 0.0
    running_n = 0
    grad_accum = max(1, args.grad_accum)
    for step in range(1, args.steps + 1):
        # cosine lr
        lr = args.lr * lr_at(step - 1)
        for g in opt.param_groups:
            g["lr"] = lr
        batch = []
        for _ in range(args.batch_size):
            if cursor >= len(order):
                batch_rng.shuffle(order)
                cursor = 0
            batch.append(train_exs[order[cursor]])
            cursor += 1
        ids, labels = collate(batch)
        ids = ids.to(device)
        labels = labels.to(device)
        ntok = int((labels != -100).sum().item())
        n_in = int((ids != PAD_ID).sum().item())
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            if model.refiner is not None:
                logits, aux = model(ids, return_aux=True)
            else:
                logits = model(ids)
                aux = {}
            loss_sum = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), labels.view(-1), ignore_index=-100, reduction="sum")
            lm_loss = loss_sum / max(1, ntok)
            loss = lm_loss
            if aux:
                loss = loss + cfg.refiner_entropy_lambda * aux["route_entropy"] + cfg.refiner_balance_lambda * aux["load_balance"]
        (loss / grad_accum).backward()
        if step % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
        tokens_seen += n_in
        sup_tokens += ntok
        running_loss += float(lm_loss.item())
        if aux:
            running_ent += float(aux["route_entropy"].item())
            running_bal += float(aux["load_balance"].item())
        running_n += 1

        if step % args.log_every == 0:
            el = time.time() - t0
            msg = (f"[train] step={step}/{args.steps} lr={lr:.2e} loss={running_loss/running_n:.4f} "
                   f"tokens={tokens_seen} elapsed={el:.1f}s tok/s={tokens_seen/el:.0f}")
            if model.refiner is not None:
                msg += f" ent={running_ent/running_n:.3f} bal={running_bal/running_n:.3f}"
            print(msg, flush=True)
            running_loss = running_ent = running_bal = 0.0
            running_n = 0

        if step % args.val_every == 0 or step == args.steps:
            val_loss, val_tok = evaluate(model, val_exs, args.batch_size, device)
            el = time.time() - t0
            print(f"[val] step={step} val_loss={val_loss:.4f} val_tokens={val_tok} elapsed={el:.1f}s", flush=True)
            history.append({"step": step, "val_loss": val_loss, "elapsed_s": el})
            with open(csv_path, "a", newline="") as f:
                csv.writer(f).writerow([step, lr, "", val_loss, tokens_seen, sup_tokens, round(el, 1), "", ""])
            if val_loss < best_val:
                best_val = val_loss
                best_step = step
                save_ckpt(os.path.join(args.out_dir, f"{args.tag}_best.pt"), step, val_loss)
            if step % args.save_every == 0:
                save_ckpt(os.path.join(args.out_dir, f"{args.tag}_step{step}.pt"), step, val_loss)
            model.train()

    save_ckpt(os.path.join(args.out_dir, f"{args.tag}_last.pt"), args.steps, val_loss)
    elapsed = time.time() - t0
    summary = {
        "tag": args.tag, "variant": args.variant, "seed": args.seed,
        "params": n_params, "backbone_params": n_params - n_refiner, "refiner_params": n_refiner,
        "steps": args.steps, "batch_size": args.batch_size, "max_seq": args.max_seq,
        "lr": args.lr, "min_lr": args.min_lr, "warmup": args.warmup, "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip, "dtype": args.dtype, "grad_accum": args.grad_accum,
        "train_examples": len(train_exs), "val_examples": len(val_exs),
        "tokens_seen": tokens_seen, "supervised_tokens": sup_tokens,
        "elapsed_s": elapsed, "tokens_per_s": tokens_seen / max(elapsed, 1e-9),
        "final_val_loss": val_loss, "best_val_loss": best_val, "best_step": best_step,
        "val_tokens": val_tok, "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "history": history,
        "config": cfg.to_dict(),
        "tokenizer": args.tokenizer,
        "train_data": train_path, "val_data": val_path,
    }
    with open(os.path.join(args.results_dir, f"train_summary_{args.tag}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[done] tag={args.tag} best_val={best_val:.4f}@{best_step} final_val={val_loss:.4f} elapsed={elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
