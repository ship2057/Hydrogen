# SPDX-License-Identifier: AGPL-3.0-or-later
"""Export a Hydrogen H2 tiny-LLM checkpoint to a self-describing .h2m (H2M1).

Binary layout (all little-endian):
  64B header: magic 'H2M1' | version u32=1 | manifest_len u32 | weights_len u32 |
              total_len u32 | dtype u32 (0=f32) | reserved[40] = 0
  manifest  : UTF-8 JSON (config, tokenizer, tensor table, hashes, semantics)
  weights   : concatenated float32 row-major tensors at byte offsets from manifest
  trailer   : 32B sha256(header || manifest || weights)
"""
import argparse
import datetime
import hashlib
import json
import os
import struct

import torch

from model import ModelConfig, TinyLLM

MAGIC = b"H2M1"
VERSION = 1
DTYPE_F32 = 0


def export_tensor_list(model):
    """Ordered (export_name, tensor) pairs matching SPEC.md / Go tensor names."""
    sd = model.state_dict()
    out = []
    out.append(("tok_emb", sd["tok_emb.weight"]))
    for i in range(model.cfg.n_layers):
        p = f"layers.{i}."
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
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default=None, help="tokenizer.json (default: from ckpt train_args)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--no-refiner", action="store_true", help="export backbone only (T=0 no_exec ablation of this checkpoint)")
    ap.add_argument("--variant-label", default=None)
    args = ap.parse_args()

    from tokenizer import ByteBPE
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ck["config"])
    model = TinyLLM(cfg)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    if args.no_refiner:
        # no_exec T=0 ablation: same trained backbone, refiner execution disabled
        model.refiner = None
        cfg.use_refiner = False
        cfg.refiner_steps = 0
        cfg.refiner_routing = "content"
    tok_path = args.tokenizer or ck.get("train_args", {}).get("tokenizer")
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
        tmeta.append({
            "name": name,
            "shape": list(t.shape),
            "dtype": "f32",
            "offset": off,
            "numel": int(t.numel()),
            "nbytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        })
    weights = bytes(blob)
    name = args.name or os.path.splitext(os.path.basename(args.out))[0]
    model_params = model.num_params()
    refiner_params = sum(p.numel() for p in model.refiner.parameters()) if model.refiner is not None else 0
    manifest = {
        "format": "H2M1",
        "version": VERSION,
        "model_name": name,
        "variant": args.variant_label or "h5_o_chat_from_scratch",
        "family": "Hydrogen-H5-O-tinyllm",
        "license": "AGPL-3.0-or-later",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_checkpoint": os.path.basename(args.ckpt),
        "h5_provenance": {"new_weights_from_scratch": True, "init_from": "", "h3_h4_weights_loaded": False, "h3_lite_checkpoint_reuse": False, "train_data": "/ship-ai/Hydrogen/h5/o/data/train.jsonl", "train_data_sha256": "084b25cce11b6c4a774c777afdee819fdc067b77a9d32e67f1c922da407a8327", "train_steps": 1600, "seed": 20261226, "note": "H5-O clean-room decoder; H3 identity/dialogue/IR rows used as DATA only + fresh Qwen-teacher chat rows"},
        "checkpoint_step": ck.get("step"),
        "checkpoint_val_loss": ck.get("val_loss"),
        "seed": ck.get("seed"),
        "params": int(model_params),
        "backbone_params": int(model_params - refiner_params),
        "refiner_params": int(refiner_params),
        "config": {
            "vocab_size": cfg.vocab_size,
            "d_model": cfg.d_model,
            "n_layers": cfg.n_layers,
            "n_heads": cfg.n_heads,
            "n_kv_heads": cfg.n_kv_heads,
            "head_dim": cfg.head_dim,
            "ffn_dim": cfg.ffn_dim,
            "rope_theta": cfg.rope_theta,
            "max_seq": cfg.max_seq,
            "norm_eps": cfg.norm_eps,
            "tie_embeddings": cfg.tie_embeddings,
            "qkv_bias": False,
            "rope_style": "half",
            "swiglu": "gate_up",
            "attention_scale": "1/sqrt(head_dim)",
            "norm": "rmsnorm",
            "use_refiner": cfg.use_refiner,
            "refiner_nodes": cfg.refiner_nodes,
            "refiner_dim": cfg.refiner_dim,
            "refiner_steps": cfg.refiner_steps,
            "refiner_routing": cfg.refiner_routing,
            "refiner_tau": cfg.refiner_tau,
            "refiner_alpha_init": cfg.refiner_alpha_init,
            "hypercube_edges": "Q_k: node n neighbors n^(1<<b) for b in 0..k-1",
        },
        "tokenizer": tok.to_dict(),
        "tensors": tmeta,
        "weights_len": len(weights),
        "weights_sha256": hashlib.sha256(weights).hexdigest(),
        "inference": {
            "prepend_bos": True,
            "bos_id": 1,
            "eos_id": 2,
            "pad_id": 0,
            "stop_on_eos": True,
            "default_greedy": True,
            "default_max_new_tokens": 256,
            "prompt_format": "prompt text is UTF-8 encoded with the manifest tokenizer; BOS is prepended; generation stops at EOS or max_new_tokens; decoded text excludes special tokens.",
        },
    }
    manifest_bytes = json.dumps(manifest, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    weights_len = len(weights)
    manifest_len = len(manifest_bytes)
    total_len = 64 + manifest_len + weights_len + 32
    header = MAGIC + struct.pack("<IIIII", VERSION, manifest_len, weights_len, total_len, DTYPE_F32) + b"\x00" * 40
    assert len(header) == 64
    trailer = hashlib.sha256(header + manifest_bytes + weights).digest()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(header)
        f.write(manifest_bytes)
        f.write(weights)
        f.write(trailer)
    print(json.dumps({
        "out": args.out, "variant": manifest["variant"], "params": model_params,
        "backbone_params": manifest["backbone_params"], "refiner_params": refiner_params,
        "tensors": len(tmeta), "manifest_bytes": manifest_len, "weights_bytes": weights_len,
        "total_bytes": total_len, "weights_sha256": manifest["weights_sha256"],
        "file_sha256": hashlib.sha256(open(args.out, "rb").read()).hexdigest(),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
