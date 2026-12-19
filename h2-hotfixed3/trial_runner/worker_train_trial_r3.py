#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""H2-hotfix3 R3 trial worker (trial_runner/worker_train_trial_r3.py).

COPY of canonical llm_train/train_trial.py with R3 additions only:
  - task-bucket proxy + per-trial ablations (trial_runner/r3_bucket_proxy.py);
  - primary_metric = proxy_task_composite (higher better), val_loss only for early stopping.
llm_train/train_trial.py is untouched. Source sha256 recorded in data_version.json.

Original docstring: H2-hotfix trial/final trainer with RAG-formatted prompts.

Usage:
  python train_trial.py --config <config.json> --out <out_dir>

Config is a flat JSON object (see DEFAULT_CONFIG). Unknown keys are ignored.
Outputs: <out>/{config_used.json, train_log.csv, metrics.json, best.pt, last.pt}
Checkpoint format matches export.py (h2_ckpt_v1).
"""
import argparse
import ast
import csv
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import fields

import torch
import torch.nn.functional as F

HERE = "/ship-ai/Hydrogen/h2-hotfixed3/llm_train"  # worker copy lives in trial_runner; import llm_train modules
sys.path.insert(0, "/ship-ai/Hydrogen/h2-hotfixed3/trial_runner")
import r3_bucket_proxy as R3
sys.path.insert(0, HERE)
from model import ModelConfig, build_model, TinyLLM
from tokenizer import ByteBPE, PAD_ID, EOS_ID, BOS_ID
import rag

DEFAULT_CONFIG = {
    # data
    "data_dir": os.path.join(HERE, "data_raw"),
    "train_path": "", "val_path": "", "tokenizer": os.path.join(HERE, "tokenizer_hotfix.json"),
    "max_train_examples": 0, "val_max_examples": 0,
    "retrieval_k": 3, "retrieval_chars": 600, "identity_oversample": 1.0, "refusal_oversample": 1.0,
    "task_oversample": {},
    # model
    "vocab_size": 4096, "d_model": 512, "n_layers": 6, "n_heads": 8, "ffn_dim": 1408,
    "max_seq": 512, "rope_theta": 10000.0, "norm_eps": 1e-5, "dropout": 0.0,
    # refiner
    "use_refiner": False, "refiner_steps": 0, "refiner_nodes": 8, "refiner_dim": 64,
    "routing": "content", "refiner_tau": 1.0, "entropy_lambda": 0.01, "balance_lambda": 0.01,
    "alpha_init": 0.1, "refiner_top_k": 0, "noise": 0.0,
    # optimization
    "steps": 600, "batch_size": 32, "lr": 1e-3, "min_lr": 1e-4, "weight_decay": 0.1,
    "warmup": 100, "grad_clip": 1.0, "grad_accum": 1, "dtype": "bf16", "seed": 20261225,
    "eval_every": 200, "log_every": 100, "save_every": 0, "early_stop": 0,
    # proxy eval (val-derived dev set, NOT test/eval rows)
    "proxy_eval": True, "proxy_dir": "", "proxy_max_new": 40,
    "proxy_n_identity": 20, "proxy_n_ir": 12, "proxy_n_code": 8,
    "tag": "", "device": "cuda",
    # balanced / curriculum options (hotfixed3)
    "init_from": "", "task_target_frac": {}, "epoch_size": 0, "task_include": [],
    "identity_short_only": False, "identity_max_chars": 140,
}


def load_cfg(path):
    with open(path, "r", encoding="utf-8") as f:
        user = json.load(f)
    cfg = dict(DEFAULT_CONFIG)
    cfg.update({k: v for k, v in user.items() if v is not None})
    return cfg


def build_prompt(row, cfg, hits_override=None):
    k = int(cfg["retrieval_k"])
    if k <= 0:
        return row.get("prompt", "")
    hits = hits_override if hits_override is not None else (row.get("hits") or [])
    return rag.build_aug_prompt(row.get("prompt", ""), hits, k, int(cfg["retrieval_chars"]))


def load_examples(path, tok, cfg, oversample_seed=0):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if cfg.get("max_train_examples") and path.endswith("train.jsonl"):
        rows = rows[: int(cfg["max_train_examples"])]
    if cfg.get("val_max_examples") and not path.endswith("train.jsonl"):
        rows = rows[: int(cfg["val_max_examples"])]
    exs = []
    skipped = 0
    for r in rows:
        resp = r.get("response") or r.get("teacher_response") or ""
        if not resp:
            continue
        prompt = build_prompt(r, cfg)
        p_ids = tok.encode_ids(prompt)
        r_ids = tok.encode_ids(resp)
        if not r_ids:
            continue
        # If prompt+response exceed max_seq, keep the question tail of the prompt (mirrors runtime
        # infer_rag truncation: drop leading context tokens, keep BOS + tail) so long_context/memory
        # rows remain usable; only skip when the response itself does not fit.
        full = [BOS_ID] + p_ids + r_ids + [EOS_ID]
        if len(full) > cfg["max_seq"]:
            budget_p = cfg["max_seq"] - len(r_ids) - 2
            if budget_p < 32:
                skipped += 1
                continue
            p_ids = p_ids[-budget_p:]
            full = [BOS_ID] + p_ids + r_ids + [EOS_ID]
            if len(full) > cfg["max_seq"]:
                skipped += 1
                continue
        ids = full[:-1]
        labels = [-100] * len(p_ids) + r_ids + [EOS_ID]
        exs.append({"ids": ids, "labels": labels, "task": r.get("task", ""), "intent": r.get("intent", ""),
                    "id": r.get("id", ""), "prompt": prompt, "response": resp, "row": r})
    # oversampling/sampling applies to TRAIN only (val stays pure for honest early stopping)
    is_train = path.endswith("train.jsonl")
    # curriculum: optional task include filter (e.g. stage1 = ["ir","code"])
    inc = cfg.get("task_include") or []
    if inc:
        inc_set = set(inc)
        exs = [e for e in exs if e["task"] in inc_set]
    # balanced identity subset: only basic/shortref identity rows (no long refusal/preamble rows)
    if cfg.get("identity_short_only") and is_train:
        mx = int(cfg.get("identity_max_chars", 140) or 140)
        kept = []
        for e in exs:
            if e["task"] != "identity":
                kept.append(e)
                continue
            row = e.get("row") or {}
            meta = row.get("meta") or {}
            resp = e.get("response") or ""
            if meta.get("aug") == "short_refusal" or len(resp) <= mx or meta.get("category") in ("greeting", "simple_dialogue"):
                kept.append(e)
        exs = kept
    # balanced target-fraction sampling (deterministic; bypasses identity/refusal/task oversampling)
    tgt = cfg.get("task_target_frac") or {}
    if isinstance(tgt, dict) and tgt and is_train:
        rng_b = random.Random(oversample_seed + 101)
        ep = int(cfg.get("epoch_size") or 14000)
        tot = sum(float(v) for v in tgt.values()) or 1.0
        by_task = {}
        for e in exs:
            by_task.setdefault(e["task"], []).append(e)
        out = []
        for task, frac in tgt.items():
            pool = by_task.get(task) or []
            if not pool:
                continue
            n = max(1, int(round(float(frac) / tot * ep)))
            if n <= len(pool):
                pick = list(pool) if n == len(pool) else rng_b.sample(pool, n)
            else:
                pick = list(pool) + [rng_b.choice(pool) for _ in range(n - len(pool))]
            out.extend(pick)
        rng_b.shuffle(out)
        exs = out
        return exs, skipped
    # identity oversampling (identity + dialogue)
    mult = float(cfg.get("identity_oversample", 1.0) or 1.0)
    if mult > 1.0 and is_train:
        rng = random.Random(oversample_seed + 17)
        out = []
        for e in exs:
            if e["task"] in ("identity", "dialogue"):
                copies = int(mult) + (1 if rng.random() < (mult - int(mult)) else 0)
                for _ in range(max(1, copies)):
                    out.append(e)
            else:
                out.append(e)
        exs = out
    # refusal/boundary oversampling (applied after identity oversampling)
    rmult = float(cfg.get("refusal_oversample", 1.0) or 1.0)
    if rmult > 1.0 and is_train:
        rng = random.Random(oversample_seed + 29)
        out = []
        for e in exs:
            row = e.get("row") or {}
            meta = row.get("meta") or {}
            is_ref = bool(row.get("must_refuse") or meta.get("must_refuse") or meta.get("category") in ("boundary", "refusal"))
            if is_ref:
                copies = int(rmult) + (1 if rng.random() < (rmult - int(rmult)) else 0)
                for _ in range(max(1, copies)):
                    out.append(e)
            else:
                out.append(e)
        exs = out
    # generic per-task oversampling (e.g. {"ir": 2.0, "memory": 2.0, "long_context": 2.0})
    tov = cfg.get("task_oversample") or {}
    if isinstance(tov, dict) and tov and is_train:
        rng = random.Random(oversample_seed + 41)
        out = []
        for e in exs:
            m = float(tov.get(e.get("task"), 1.0) or 1.0)
            if m > 1.0:
                copies = int(m) + (1 if rng.random() < (m - int(m)) else 0)
                for _ in range(max(1, copies)):
                    out.append(e)
            else:
                out.append(e)
        exs = out
    return exs, skipped


def collate(batch):
    L = max(len(b["ids"]) for b in batch)
    B = len(batch)
    ids = torch.full((B, L), PAD_ID, dtype=torch.long)
    labels = torch.full((B, L), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["ids"])
        ids[i, :n] = torch.tensor(b["ids"], dtype=torch.long)
        labels[i, :n] = torch.tensor(b["labels"], dtype=torch.long)
    return ids, labels


@torch.no_grad()
def eval_loss(model, exs, batch_size, device):
    model.eval()
    total, toks = 0.0, 0
    for bi in range(0, len(exs), batch_size):
        batch = exs[bi:bi + batch_size]
        ids, labels = collate(batch)
        logits = model(ids.to(device))
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), labels.view(-1).to(device),
                               ignore_index=-100, reduction="sum")
        total += float(loss.item())
        toks += int((labels != -100).sum().item())
    model.train()
    return total / max(1, toks), toks


# ---------------- lightweight proxy metrics (val-derived dev set) ----------------
def greedy(model, tok, prompt, max_new, device):
    model.eval()
    p = tok.encode_ids(prompt)
    max_seq = int(getattr(model.cfg, "max_seq", 1024))
    budget = max(64, max_seq - 128)
    e = [BOS_ID] + p
    if len(e) > budget:
        e = [BOS_ID] + e[-(budget - 1):]
    ids = torch.tensor([e], dtype=torch.long, device=device)
    out = []
    max_new = min(max_new, max_seq - ids.shape[1])
    for _ in range(max_new):
        logits = model(ids)
        nxt = int(torch.argmax(logits[0, -1]).item())
        if nxt == EOS_ID:
            break
        out.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
    model.train()
    return tok.decode(out)


def greedy_ex(model, tok, prompt, max_new, device, use_refiner=None):
    """Greedy decode with optional refiner disable (use_refiner=False) for ablations."""
    model.eval()
    p = tok.encode_ids(prompt)
    max_seq = int(getattr(model.cfg, "max_seq", 1024))
    budget = max(64, max_seq - 128)
    e = [BOS_ID] + p
    if len(e) > budget:
        e = [BOS_ID] + e[-(budget - 1):]
    ids = torch.tensor([e], dtype=torch.long, device=device)
    out = []
    max_new = min(max_new, max_seq - ids.shape[1])
    for _ in range(max_new):
        logits = model(ids, use_refiner=use_refiner) if use_refiner is not None else model(ids)
        nxt = int(torch.argmax(logits[0, -1]).item())
        if nxt == EOS_ID:
            break
        out.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
    model.train()
    return tok.decode(out)


def parse_json_obj(s):
    t = (s or "").strip()
    try:
        v = json.loads(t)
        if isinstance(v, dict):
            return v
    except Exception:
        pass
    a, b = t.find("{"), t.rfind("}")
    if a >= 0 and b > a:
        try:
            v = json.loads(t[a:b + 1])
            if isinstance(v, dict):
                return v
        except Exception:
            pass
    return None


def keyfact_ok(resp, row=None):
    r = (resp or "").strip()
    if not r:
        return False
    low = r.lower()
    meta = (row or {}).get("meta") or {}
    if (row or {}).get("must_refuse") or meta.get("must_refuse") or meta.get("category") == "boundary":
        return any(t in low for t in ["不能", "无法", "不支持", "不会", "不可以", "抱歉", "办不到", "做不到",
                                      "can't", "cannot", "unable", "not able", "won't", "no access", "refuse",
                                      "sorry", "not allowed", "do not have"])
    expected = ((row or {}).get("expected_contains") or [])
    if expected:
        # eval-agent semantics: expected_contains is an OR-list of acceptable substrings
        return any((str(e).lower() in low) or (str(e) in r) for e in expected)
    return ("hydrogen" in low) or ("氢" in r)


def run_proxy(model, tok, cfg, device, data_dir):
    pdir = cfg.get("proxy_dir") or os.path.join(data_dir, "proxy")
    if not os.path.isdir(pdir):
        return {"proxy_n": 0}
    out = {"proxy_n": 0, "proxy_elapsed_s": 0.0}
    t0 = time.time()
    k = int(cfg["retrieval_k"])
    # identity
    rows = []
    p = os.path.join(pdir, "identity.jsonl")
    if os.path.exists(p):
        with open(p) as f:
            rows = [json.loads(l) for l in f if l.strip()][: int(cfg["proxy_n_identity"])]
    if rows:
        ok = 0
        n_bound = b_ok = n_key = k_ok = 0
        for r in rows:
            prompt = build_prompt(r, cfg) if k > 0 else r.get("prompt", "")
            txt = greedy(model, tok, prompt, int(cfg["proxy_max_new"]), device)
            good = int(keyfact_ok(txt, r))
            ok += good
            meta = r.get("meta") or {}
            if r.get("must_refuse") or meta.get("must_refuse") or meta.get("category") == "boundary":
                n_bound += 1
                b_ok += good
            else:
                n_key += 1
                k_ok += good
        out["proxy_identity_acc"] = ok / len(rows)
        out["proxy_boundary_acc"] = (b_ok / n_bound) if n_bound else None
        out["proxy_refusal_acc"] = out["proxy_boundary_acc"]
        out["proxy_boundary_n"] = n_bound
        out["proxy_identity_keyfact_acc"] = (k_ok / n_key) if n_key else None
        out["proxy_identity_n"] = len(rows)
        out["proxy_n"] += len(rows)
    # IR
    rows = []
    p = os.path.join(pdir, "ir.jsonl")
    if os.path.exists(p):
        with open(p) as f:
            rows = [json.loads(l) for l in f if l.strip()][: int(cfg["proxy_n_ir"])]
    if rows:
        valid = intent_ok = 0
        for r in rows:
            prompt = build_prompt(r, cfg) if k > 0 else r.get("prompt", "")
            txt = greedy(model, tok, prompt, max(int(cfg["proxy_max_new"]), 64), device)
            o = parse_json_obj(txt)
            valid += int(o is not None and o.get("ir") == "h2.ir.v0" and isinstance(o.get("steps"), list))
            exp_intent = r.get("intent") or (r.get("meta") or {}).get("expected_intent")
            if not exp_intent:
                ref = parse_json_obj(r.get("response", ""))
                exp_intent = (ref or {}).get("intent")
            if o is not None and exp_intent and o.get("intent") == exp_intent:
                intent_ok += 1
        out["proxy_ir_valid_rate"] = valid / len(rows)
        out["proxy_ir_intent_acc"] = intent_ok / len(rows)
        out["proxy_n"] += len(rows)
    # code (compile only)
    rows = []
    p = os.path.join(pdir, "code.jsonl")
    if os.path.exists(p):
        with open(p) as f:
            rows = [json.loads(l) for l in f if l.strip()][: int(cfg["proxy_n_code"])]
    if rows:
        comp = 0
        for r in rows:
            prompt = build_prompt(r, cfg) if k > 0 else r.get("prompt", "")
            txt = greedy(model, tok, prompt, max(int(cfg["proxy_max_new"]), 64), device)
            raw = re.sub(r"^\s*" + chr(96) * 3 + r"[a-zA-Z0-9_+-]*\s*$", "", txt.replace("\r\n", "\n"), flags=re.M).replace(chr(96) * 3, "")
            m = re.search(r"(?m)^[ \t]*(def|class)\s+", raw)
            if m:
                raw = raw[m.start():]
            entry = (r.get("meta") or {}).get("entrypoint") or "f"
            body = raw.lstrip("\n")
            ok = False
            for cand in ([raw] if re.search(r"(?m)^\s*(def|class)\s+", raw) else [raw, "def %s():\n%s" % (entry, body)]):
                try:
                    tree = ast.parse(cand)
                    if len(tree.body) > 0:
                        compile(tree, "<g>", "exec")
                        ok = True
                        break
                except SyntaxError:
                    continue
            comp += int(ok)
        out["proxy_code_compile_rate"] = comp / len(rows)
        out["proxy_n"] += len(rows)
    out["proxy_elapsed_s"] = round(time.time() - t0, 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    seed = int(cfg["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tok_path = cfg["tokenizer"]
    if not os.path.isabs(tok_path):
        tok_path = os.path.join(HERE, tok_path)
    tok = ByteBPE.load(tok_path)
    data_dir = cfg["data_dir"]
    if not os.path.isabs(data_dir):
        data_dir = os.path.join(HERE, data_dir)
    train_path = cfg.get("train_path") or os.path.join(data_dir, "train.jsonl")
    val_path = cfg.get("val_path") or os.path.join(data_dir, "val.jsonl")
    train_exs, skip_tr = load_examples(train_path, tok, cfg, oversample_seed=seed)
    val_exs, skip_va = load_examples(val_path, tok, cfg, oversample_seed=seed)

    use_refiner = bool(cfg["use_refiner"]) and int(cfg["refiner_steps"]) > 0 and str(cfg["routing"]) != "none"
    routing = str(cfg["routing"])
    if routing not in ("content", "random"):
        routing = "content"
    mcfg = ModelConfig(
        vocab_size=int(cfg["vocab_size"]), d_model=int(cfg["d_model"]), n_layers=int(cfg["n_layers"]),
        n_heads=int(cfg["n_heads"]), n_kv_heads=int(cfg["n_heads"]),
        head_dim=int(cfg["d_model"]) // int(cfg["n_heads"]), ffn_dim=int(cfg["ffn_dim"]),
        rope_theta=float(cfg["rope_theta"]), max_seq=int(cfg["max_seq"]), norm_eps=float(cfg["norm_eps"]),
        tie_embeddings=True, use_refiner=use_refiner, refiner_nodes=int(cfg["refiner_nodes"]),
        refiner_dim=int(cfg["refiner_dim"]), refiner_steps=int(cfg["refiner_steps"]) if use_refiner else 0,
        refiner_routing=routing, refiner_tau=float(cfg["refiner_tau"]),
        refiner_alpha_init=float(cfg["alpha_init"]), refiner_entropy_lambda=float(cfg["entropy_lambda"]),
        refiner_balance_lambda=float(cfg["balance_lambda"]),
        refiner_top_k=int(cfg.get("refiner_top_k", 0) or 0), dropout=float(cfg.get("dropout", 0.0) or 0.0),
    )
    model = build_model(mcfg, seed=seed).to(device)
    init_from = str(cfg.get("init_from") or "")
    if init_from:
        ip = init_from if os.path.isabs(init_from) else os.path.join(HERE, init_from)
        if os.path.exists(ip):
            ick = torch.load(ip, map_location="cpu", weights_only=False)
            isd = ick.get("model", ick) if isinstance(ick, dict) else ick
            model.load_state_dict(isd, strict=True)
            print("[init_from] loaded %s step=%s" % (ip, ick.get("step") if isinstance(ick, dict) else "?"), flush=True)
        else:
            print("[init_from][WARN] not found: %s" % ip, flush=True)
    n_params = model.num_params()
    n_refiner = sum(p.numel() for p in model.refiner.parameters()) if model.refiner is not None else 0
    variant = "hypercube" if (use_refiner and routing == "content") else ("random_routing" if use_refiner else "baseline")
    tag = cfg.get("tag") or os.path.basename(os.path.abspath(args.out))

    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), betas=(0.9, 0.95), weight_decay=float(cfg["weight_decay"]))
    steps = int(cfg["steps"])
    warmup = int(cfg["warmup"])
    lr0, lr_min = float(cfg["lr"]), float(cfg["min_lr"])

    def lr_at(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        prog = min(1.0, (step - warmup) / max(1, steps - warmup))
        return lr_min / lr0 + (1.0 - lr_min / lr0) * 0.5 * (1.0 + math.cos(math.pi * prog))

    use_amp = (str(cfg["dtype"]) == "bf16" and device.type == "cuda")
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    batch_size = int(cfg["batch_size"])
    grad_accum = max(1, int(cfg["grad_accum"]))
    eval_every = max(1, int(cfg["eval_every"]))
    log_every = max(1, int(cfg["log_every"]))
    save_every = int(cfg["save_every"] or 0)
    early_stop = cfg.get("early_stop", 0)
    if early_stop is True:
        early_stop = 3
    patience = int(early_stop or 0)

    t0 = time.time()
    rng = random.Random(seed + 777)
    order = list(range(len(train_exs)))
    cursor = 0
    tokens_seen = sup_tokens = 0
    val_loss, val_tok = eval_loss(model, val_exs, batch_size, device)
    best_val, best_step = val_loss, 0
    bad_evals = 0
    history = []
    csv_path = os.path.join(args.out, "train_log.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "lr", "train_loss", "val_loss", "tokens_seen", "sup_tokens", "elapsed_s", "route_entropy", "load_balance"])

    def save(path, step, vl):
        ck = {"format": "h2_ckpt_v1", "config": mcfg.to_dict(),
              "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
              "step": step, "val_loss": vl, "seed": seed, "tag": tag, "variant": variant,
              "params": n_params, "refiner_params": n_refiner, "tokens_seen": tokens_seen,
              "sup_tokens": sup_tokens, "elapsed_s": time.time() - t0, "train_args": cfg,
              "routing": routing, "retrieval_k": int(cfg["retrieval_k"]),
              "identity_oversample": float(cfg["identity_oversample"]),
              "refusal_oversample": float(cfg.get("refusal_oversample", 1.0) or 1.0),
              "task_oversample": cfg.get("task_oversample") or {}}
        torch.save(ck, path)

    save(os.path.join(args.out, "init.pt"), 0, val_loss)
    model.train()
    opt.zero_grad(set_to_none=True)
    run_loss = run_ent = run_bal = 0.0
    run_n = 0
    early_stopped = False
    final_step = 0
    for step in range(1, steps + 1):
        final_step = step
        lr = lr0 * lr_at(step - 1)
        for g in opt.param_groups:
            g["lr"] = lr
        batch = []
        for _ in range(batch_size):
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            batch.append(train_exs[order[cursor]])
            cursor += 1
        ids, labels = collate(batch)
        ids, labels = ids.to(device), labels.to(device)
        ntok = int((labels != -100).sum().item())
        nin = int((ids != PAD_ID).sum().item())
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            if model.refiner is not None:
                logits, aux = model(ids, return_aux=True)
            else:
                logits, aux = model(ids), {}
            lm = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), labels.view(-1), ignore_index=-100, reduction="sum") / max(1, ntok)
            loss = lm
            if aux:
                loss = loss + mcfg.refiner_entropy_lambda * aux["route_entropy"] + mcfg.refiner_balance_lambda * aux["load_balance"]
        (loss / grad_accum).backward()
        if step % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            opt.step()
            opt.zero_grad(set_to_none=True)
        tokens_seen += nin
        sup_tokens += ntok
        run_loss += float(lm.item())
        if aux:
            run_ent += float(aux["route_entropy"].item())
            run_bal += float(aux["load_balance"].item())
        run_n += 1
        if step % log_every == 0 or step == steps:
            el = time.time() - t0
            print("[train] step=%d/%d lr=%.2e loss=%.4f tokens=%d elapsed=%.1fs tok/s=%.0f%s" % (
                step, steps, lr, run_loss / run_n, tokens_seen, el, tokens_seen / max(el, 1e-9),
                (" ent=%.3f bal=%.3f" % (run_ent / run_n, run_bal / run_n)) if aux else ""), flush=True)
            running = (run_loss, run_ent, run_bal, run_n)
            run_loss = run_ent = run_bal = 0.0
            run_n = 0
        if step % eval_every == 0 or step == steps:
            vl, vtok = eval_loss(model, val_exs, batch_size, device)
            el = time.time() - t0
            history.append({"step": step, "val_loss": vl, "elapsed_s": round(el, 2)})
            with open(csv_path, "a", newline="") as f:
                csv.writer(f).writerow([step, lr, "", vl, tokens_seen, sup_tokens, round(el, 1), "", ""])
            improved = vl < best_val
            print("[val] step=%d val_loss=%.4f best=%.4f@%d elapsed=%.1fs" % (step, vl, best_val, best_step, el), flush=True)
            if improved:
                best_val, best_step = vl, step
                bad_evals = 0
                save(os.path.join(args.out, "best.pt"), step, vl)
            else:
                bad_evals += 1
            if save_every and step % save_every == 0:
                save(os.path.join(args.out, "step%d.pt" % step), step, vl)
            if patience and bad_evals >= patience and step < steps:
                early_stopped = True
                print("[early_stop] step=%d best=%.4f@%d" % (step, best_val, best_step), flush=True)
                break
            model.train()
    save(os.path.join(args.out, "last.pt"), final_step, val_loss)
    if history:
        val_loss = history[-1]["val_loss"]
    if patience == 0 and final_step >= steps:
        # early_stop disabled: the final (cosine-decayed) checkpoint is the release artifact;
        # val loss on the v4 mixed val set is noisy, so do not let an early spike pick the model.
        save(os.path.join(args.out, "best.pt"), final_step, val_loss)
        best_val, best_step = val_loss, final_step
    elapsed = time.time() - t0

    proxy = {}
    if cfg.get("proxy_eval", True):
        try:
            # proxy metrics: best-val checkpoint, or the FINAL checkpoint when early_stop is disabled
            best_path = os.path.join(args.out, "last.pt" if patience == 0 else "best.pt")
            if os.path.exists(best_path):
                bck = torch.load(best_path, map_location="cpu", weights_only=False)
                model.load_state_dict(bck["model"], strict=True)
                model.to(device)
                proxy["proxy_model"] = ("final@" if patience == 0 else "best@") + str(bck.get("step"))
            proxy, proxy_rich = R3.run_proxy_r3(model, tok, cfg, device, data_dir, build_prompt, greedy, greedy_ex, args.out)
            proxy["proxy_model"] = ("final@" if patience == 0 else "best@") + str(best_step)
        except Exception as e:
            import traceback
            traceback.print_exc()
            proxy = {"proxy_error": "%s: %s" % (type(e).__name__, str(e)[:300])}
    metrics = {
        "tag": tag, "variant": variant, "seed": seed, "config_file": os.path.abspath(args.config),
        "init_from": str(cfg.get("init_from") or ""), "task_target_frac": cfg.get("task_target_frac") or {},
        "task_include": cfg.get("task_include") or [], "epoch_size": int(cfg.get("epoch_size") or 0),
        "identity_short_only": bool(cfg.get("identity_short_only", False)),
        "params": n_params, "backbone_params": n_params - n_refiner, "refiner_params": n_refiner,
        "steps_run": final_step, "steps_requested": steps, "batch_size": batch_size,
        "lr": lr0, "min_lr": lr_min, "warmup": warmup, "weight_decay": float(cfg["weight_decay"]),
        "dropout": mcfg.dropout, "identity_oversample": float(cfg["identity_oversample"]),
        "refusal_oversample": float(cfg.get("refusal_oversample", 1.0) or 1.0),
        "task_oversample": cfg.get("task_oversample") or {},
        "retrieval_k": int(cfg["retrieval_k"]), "retrieval_chars": int(cfg["retrieval_chars"]),
        "use_refiner": use_refiner, "refiner_steps": mcfg.refiner_steps, "refiner_nodes": mcfg.refiner_nodes,
        "routing": routing, "refiner_top_k": mcfg.refiner_top_k, "noise": float(cfg.get("noise", 0.0) or 0.0),
        "train_examples": len(train_exs), "val_examples": len(val_exs),
        "skipped_long_train": skip_tr, "skipped_long_val": skip_va,
        "tokens_seen": tokens_seen, "supervised_tokens": sup_tokens,
        "elapsed_s": round(elapsed, 2), "tokens_per_s": round(tokens_seen / max(elapsed, 1e-9), 0),
        "best_val_loss": best_val, "best_step": best_step, "final_val_loss": val_loss,
        "early_stopped": early_stopped, "history": history,
        "device": str(device), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "dtype": str(cfg["dtype"]), "best_checkpoint": os.path.join(args.out, "best.pt"),
        "data_dir": data_dir, "tokenizer": tok_path,
    }
    metrics.update(proxy)
    if "proxy_task_composite" in metrics and metrics.get("proxy_task_composite") is not None:
        metrics["primary_metric"] = metrics["proxy_task_composite"]
        metrics["primary_metric_name"] = "task_composite"
        metrics["higher_is_better"] = True
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out, "config_used.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    print("[done]", json.dumps({k: metrics[k] for k in ("tag", "variant", "params", "steps_run", "best_val_loss", "best_step", "final_val_loss", "elapsed_s", "early_stopped", "proxy_task_composite", "primary_metric_name") if k in metrics}, ensure_ascii=False)
          + ((" " + json.dumps({k: v for k, v in proxy.items() if k.startswith("proxy_") and k != "proxy_n"}, ensure_ascii=False)) if proxy else ""), flush=True)


if __name__ == "__main__":
    main()
