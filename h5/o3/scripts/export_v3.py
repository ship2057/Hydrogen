#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Export an H5-O v3 checkpoint to a self-describing H2M1 .h2m for the unmodified Go runtime.

Layout matches H3/H5-O v2: 64B header | UTF-8 JSON manifest (config, tokenizer, tensor table,
hashes, provenance) | float32 weights | 32B sha256 trailer. No H3/H4 weights are read or written.
"""
import argparse
import datetime
import hashlib
import json
import os
import struct
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from model import ModelConfig, TinyLLM
from tokenizer import ByteBPE

MAGIC = b"H2M1"
VERSION = 1
DTYPE_F32 = 0


def resolve(p):
    if not p:
        return p
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(ROOT, p))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def export_tensor_list(model):
    sd = model.state_dict()
    out = [("tok_emb", sd["tok_emb.weight"])]
    for i in range(model.cfg.n_layers):
        p = "layers.%d." % i
        out += [
            (p + "attn_norm", sd[p + "attn_norm"]),
            (p + "wq", sd[p + "attn.wq.weight"]),
            (p + "wk", sd[p + "attn.wk.weight"]),
            (p + "wv", sd[p + "attn.wv.weight"]),
            (p + "wo", sd[p + "attn.wo.weight"]),
            (p + "ffn_norm", sd[p + "ffn_norm"]),
            (p + "w_gate", sd[p + "ffn.w_gate.weight"]),
            (p + "w_up", sd[p + "ffn.w_up.weight"]),
            (p + "w_down", sd[p + "ffn.w_down.weight"]),
        ]
    out.append(("norm", sd["norm"]))
    if model.refiner is not None:
        r = "refiner."
        out += [
            (r + "node_init", sd[r + "node_init"]),
            (r + "w_v", sd[r + "w_v.weight"]),
            (r + "w_r", sd[r + "w_r.weight"]),
            (r + "w_a", sd[r + "w_a.weight"]),
            (r + "w_g", sd[r + "w_g.weight"]),
            (r + "w_m", sd[r + "w_m.weight"]),
            (r + "w_up", sd[r + "w_up.weight"]),
            (r + "w_o", sd[r + "w_o.weight"]),
            (r + "alpha", sd[r + "alpha"]),
            (r + "rand_route", sd[r + "rand_route"]),
        ]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "runs", "h5_o_v3", "best.pt"))
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "data", "tokenizer_v3.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "h5_o_v3.h2m"))
    ap.add_argument("--name", default="h5_o_v3")
    ap.add_argument("--variant-label", default="h5_o_state_formatter_from_scratch")
    ap.add_argument("--train-data", default=os.path.join(ROOT, "data", "train.jsonl"))
    args = ap.parse_args()
    ckpt = args.ckpt if os.path.isabs(args.ckpt) else os.path.abspath(args.ckpt)
    tok_path = args.tokenizer if os.path.isabs(args.tokenizer) else os.path.abspath(args.tokenizer)
    out_path = args.out if os.path.isabs(args.out) else os.path.abspath(args.out)
    train_data = args.train_data if os.path.isabs(args.train_data) else os.path.abspath(args.train_data)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ck["config"])
    model = TinyLLM(cfg)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    assert not cfg.use_refiner, "H5-O v3 must be a plain 3-layer decoder (no refiner)"
    tok = ByteBPE.load(tok_path)
    assert tok.vocab_size == cfg.vocab_size, (tok.vocab_size, cfg.vocab_size)
    tensors = export_tensor_list(model)
    blob = bytearray()
    tmeta = []
    for name, t in tensors:
        t = t.detach().to(torch.float32).contiguous().cpu()
        raw = t.numpy().tobytes()
        off = len(blob)
        blob += raw
        tmeta.append({"name": name, "shape": list(t.shape), "dtype": "f32", "offset": off,
                      "numel": int(t.numel()), "nbytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
    weights = bytes(blob)
    name = args.name
    model_params = model.num_params()
    refiner_params = sum(p.numel() for p in model.refiner.parameters()) if model.refiner is not None else 0
    train_sha = sha256_file(train_data) if os.path.exists(train_data) else ""
    if not train_sha:
        bstat = os.path.join(ROOT, "data", "build_stats.json")
        if os.path.exists(bstat):
            try:
                train_sha = json.load(open(bstat, encoding="utf-8")).get("train_sha256", "")
            except Exception:
                train_sha = ""
    tr_args = ck.get("train_args") or {}
    manifest = {
        "format": "H2M1",
        "version": VERSION,
        "model_name": name,
        "variant": args.variant_label,
        "family": "Hydrogen-H5-O-tinyllm",
        "license": "AGPL-3.0-or-later",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_checkpoint": os.path.basename(ckpt),
        "h5_provenance": {
            "new_weights_from_scratch": True, "init_from": "", "h3_h4_weights_loaded": False,
            "h3_lite_checkpoint_reuse": False, "teacher_distillation": False,
            "role": "state->text formatter (not an answer engine): verbalizes [STATE]{json}[/STATE] only",
            "train_data": "data/train.jsonl", "train_data_sha256": train_sha,
            "train_pool_rows": ck.get("train_pool_rows"), "samples_seen": ck.get("samples_seen"),
            "train_steps": tr_args.get("steps", 1600), "seed": ck.get("seed"),
            "note": "H5-O v3 clean-room state formatter; synthetic state->text rows + small state-chat; no H3/H4 weights or H3-Lite fallback",
        },
        "checkpoint_step": ck.get("step"),
        "checkpoint_val_loss": ck.get("val_loss"),
        "seed": ck.get("seed"),
        "params": int(model_params),
        "backbone_params": int(model_params - refiner_params),
        "refiner_params": int(refiner_params),
        "config": {
            "vocab_size": cfg.vocab_size, "d_model": cfg.d_model, "n_layers": cfg.n_layers,
            "n_heads": cfg.n_heads, "n_kv_heads": cfg.n_kv_heads, "head_dim": cfg.head_dim,
            "ffn_dim": cfg.ffn_dim, "rope_theta": cfg.rope_theta, "max_seq": cfg.max_seq,
            "norm_eps": cfg.norm_eps, "tie_embeddings": cfg.tie_embeddings, "qkv_bias": False,
            "rope_style": "half", "swiglu": "gate_up", "attention_scale": "1/sqrt(head_dim)",
            "norm": "rmsnorm", "use_refiner": cfg.use_refiner, "refiner_nodes": cfg.refiner_nodes,
            "refiner_dim": cfg.refiner_dim, "refiner_steps": cfg.refiner_steps,
            "refiner_routing": cfg.refiner_routing, "refiner_tau": cfg.refiner_tau,
            "refiner_alpha_init": cfg.refiner_alpha_init,
            "hypercube_edges": "Q_k: node n neighbors n^(1<<b) for b in 0..k-1",
        },
        "tokenizer": tok.to_dict(),
        "tensors": tmeta,
        "weights_len": len(weights),
        "weights_sha256": hashlib.sha256(weights).hexdigest(),
        "inference": {
            "prepend_bos": True, "bos_id": 1, "eos_id": 2, "pad_id": 0, "stop_on_eos": True,
            "default_greedy": True, "default_max_new_tokens": 128,
            "prompt_format": "[STATE]{\"task\":...}[/STATE]\\n{user question} (plain UTF-8 tokens; no runtime change); output verbalizes only the state, stops at EOS.",
        },
    }
    manifest_bytes = json.dumps(manifest, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    weights_len = len(weights)
    manifest_len = len(manifest_bytes)
    total_len = 64 + manifest_len + weights_len + 32
    header = MAGIC + struct.pack("<IIIII", VERSION, manifest_len, weights_len, total_len, DTYPE_F32) + b"\x00" * 40
    assert len(header) == 64
    trailer = hashlib.sha256(header + manifest_bytes + weights).digest()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header)
        f.write(manifest_bytes)
        f.write(weights)
        f.write(trailer)
    info = {"out": out_path, "model_name": name, "variant": manifest["variant"], "params": model_params,
            "backbone_params": manifest["backbone_params"], "refiner_params": refiner_params,
            "tensors": len(tmeta), "manifest_bytes": manifest_len, "weights_bytes": weights_len,
            "total_bytes": total_len, "weights_sha256": manifest["weights_sha256"],
            "content_sha256": trailer.hex(), "file_sha256": sha256_file(out_path)}
    with open(os.path.join(ROOT, "results", "export_manifest.json"), "w", encoding="utf-8") as f:
        os.makedirs(os.path.dirname(os.path.join(ROOT, "results", "export_manifest.json")), exist_ok=True)
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
