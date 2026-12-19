#!/usr/bin/env python3
"""Export a Hydrogen H1 PyTorch checkpoint to the self-describing .h1m format.

Format (little-endian):
  64B header: magic[4]="H1M1", u32 version=1, u32 manifest_len, u32 vocab_len,
              u64 weights_len, u64 total_len, u32 flags, u32 reserved, 24B zero
  manifest JSON (utf-8), vocab JSON (utf-8), float32 weights (canonical order),
  32B trailer = SHA256(header || manifest || vocab || weights)
content hash == trailer; file hash == SHA256(entire file).
"""
from __future__ import annotations
import argparse
import hashlib
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from model import H1Model, default_config

FLAGS = {"full": 0, "no_mem": 1, "no_comp": 2, "mlp_only": 4}


def map_tensors(sd, cfg):
    """Map PyTorch state_dict keys to canonical manifest tensor names."""
    out = []
    def add(name, key):
        t = sd[key].detach().cpu().float().contiguous()
        out.append((name, t))
    add("text.emb", "emb.weight")
    add("text.pos", "pos")
    for i in range(cfg["n_layers"]):
        add(f"text.layers.{i}.ln1.w", f"ln1w.{i}")
        add(f"text.layers.{i}.ln1.b", f"ln1b.{i}")
        add(f"text.layers.{i}.qkv", f"qkv.{i}.weight")
        add(f"text.layers.{i}.qkv.bias", f"qkv.{i}.bias")
        add(f"text.layers.{i}.proj", f"proj.{i}.weight")
        add(f"text.layers.{i}.proj.bias", f"proj.{i}.bias")
        add(f"text.layers.{i}.ln2.w", f"ln2w.{i}")
        add(f"text.layers.{i}.ln2.b", f"ln2b.{i}")
        add(f"text.layers.{i}.fc1", f"fc1.{i}.weight")
        add(f"text.layers.{i}.fc1.bias", f"fc1.{i}.bias")
        add(f"text.layers.{i}.fc2", f"fc2.{i}.weight")
        add(f"text.layers.{i}.fc2.bias", f"fc2.{i}.bias")
    add("text.ln_f.w", "ln_f_w"); add("text.ln_f.b", "ln_f_b")
    add("text.pool_query", "pool_query")
    add("text.q_proj", "q_proj.weight"); add("text.q_proj.bias", "q_proj.bias")
    add("pair.obj", "pair_obj.weight"); add("pair.obj.bias", "pair_obj.bias")
    add("pair.bg", "pair_bg.weight"); add("pair.bg.bias", "pair_bg.bias")
    add("layout", "layout_head.weight"); add("layout.bias", "layout_head.bias")
    add("mem.keys", "mem_keys"); add("mem.values", "mem_values")
    if cfg["use_compress"]:
        add("compress.fc1", "compress_fc1.weight"); add("compress.fc1.bias", "compress_fc1.bias")
        add("compress.fc2", "compress_fc2.weight"); add("compress.fc2.bias", "compress_fc2.bias")
    add("init.ctx", "init_ctx.weight"); add("init.ctx.bias", "init_ctx.bias")
    add("init.c", "init_c.weight"); add("init.c.bias", "init_c.bias")
    add("init.fc1", "init_fc1.weight"); add("init.fc1.bias", "init_fc1.bias")
    add("init.fc2", "init_fc2.weight"); add("init.fc2.bias", "init_fc2.bias")
    add("route.fc1", "route_fc1.weight"); add("route.fc1.bias", "route_fc1.bias")
    add("route.fc2", "route_fc2.weight"); add("route.fc2.bias", "route_fc2.bias")
    add("film.fc1", "film_fc1.weight"); add("film.fc1.bias", "film_fc1.bias")
    add("film.fc2", "film_fc2.weight"); add("film.fc2.bias", "film_fc2.bias")
    add("hyper.w_msg", "w_msg.weight")
    add("hyper.ln.w", "hln_w"); add("hyper.ln.b", "hln_b")
    add("hyper.fc1", "h_fc1.weight"); add("hyper.fc1.bias", "h_fc1.bias")
    add("hyper.fc2", "h_fc2.weight"); add("hyper.fc2.bias", "h_fc2.bias")
    add("hyper.alpha", "alpha")
    add("dec.ctx", "dec_ctx.weight"); add("dec.ctx.bias", "dec_ctx.bias")
    add("dec.c", "dec_c.weight"); add("dec.c.bias", "dec_c.bias")
    add("dec.fc1", "dec_fc1.weight"); add("dec.fc1.bias", "dec_fc1.bias")
    add("dec.fc2", "dec_fc2.weight"); add("dec.fc2.bias", "dec_fc2.bias")
    add("dec.fc3", "dec_fc3.weight"); add("dec.fc3.bias", "dec_fc3.bias")
    return out


def export(ckpt_path, out_path, model_name=None, asset_manifest_merge=True):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]; vocab = ck["vocab"]; sd = ck["state_dict"]
    V = len(vocab["tokens"])
    model = H1Model(cfg, V)
    model.load_state_dict(sd)
    model.eval()
    tensors = map_tensors(sd, cfg)
    # flatten weights
    blobs = []
    meta = []
    off = 0
    total_params = 0
    for name, t in tensors:
        arr = t.numpy().astype("<f4", copy=False)
        n = int(arr.size)
        meta.append({"name": name, "shape": list(t.shape), "offset": off, "numel": n})
        blobs.append(arr.tobytes())
        off += n
        total_params += n
    weights = b"".join(blobs)
    vocab_bytes = (json.dumps(vocab, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    vocab_sha = hashlib.sha256(vocab_bytes).hexdigest()
    weights_sha = hashlib.sha256(weights).hexdigest()
    variant = cfg["variant"]
    manifest = {
        "format": "H1M1",
        "model": "H1-MemHyper",
        "model_name": model_name or cfg.get("tag", ""),
        "variant": variant,
        "exported_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": cfg,
        "num_params": total_params,
        "weights_len": len(weights),
        "weights_sha256": weights_sha,
        "vocab_len": len(vocab_bytes),
        "vocab_sha256": vocab_sha,
        "tensors": meta,
        "state_accounting": {
            "memory_bytes": 48 * (64 + 4 * 8 * 8) * 4,
            "compressed_bytes": (cfg["z_dim"] * 4 + 11 * 8 * 8 * 4) if cfg["use_compress"] else (cfg["raw_dim"] * 4 + 11 * 8 * 8 * 4),
            "raw_bytes": cfg["raw_dim"] * 4 + 11 * 8 * 8 * 4,
            "z_dim": cfg["z_dim"] if cfg["use_compress"] else 0,
            "canvas_floats": 704, "raw_floats": cfg["raw_dim"],
        },
        "source_checkpoint": Path(ckpt_path).name,
        "source_checkpoint_sha256": hashlib.sha256(Path(ckpt_path).read_bytes()).hexdigest(),
        "source_step": ck.get("step", -1),
        "val": ck.get("val", {}),
    }
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    total_len = 64 + len(manifest_bytes) + len(vocab_bytes) + len(weights) + 32
    header = struct.pack("<4sII I QQ II", b"H1M1", 1, len(manifest_bytes), len(vocab_bytes),
                         len(weights), total_len, FLAGS.get(variant, 0), 0)
    header = header + b"\x00" * (64 - len(header))
    assert len(header) == 64
    content = header + manifest_bytes + vocab_bytes + weights
    trailer = hashlib.sha256(content).digest()
    blob = content + trailer
    assert len(blob) == total_len
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    file_sha = hashlib.sha256(blob).hexdigest()
    content_sha = trailer.hex()
    print(f"[export] {out_path} bytes={len(blob)} params={total_params} variant={variant} content_sha256={content_sha} file_sha256={file_sha}")
    return {"name": model_name or out_path.stem, "file": out_path.name, "size": cfg["res"],
            "file_sha256": file_sha, "content_sha256": content_sha, "bytes": len(blob),
            "params": total_params, "variant": variant, "tensors": meta,
            "vocab_sha256": vocab_sha, "weights_sha256": weights_sha,
            "config": cfg}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--assets-manifest", default="")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    info = export(args.ckpt, args.out, args.name or None)
    if args.assets_manifest:
        p = Path(args.assets_manifest); p.parent.mkdir(parents=True, exist_ok=True)
        cur = {"schema": "hydrogen_h1_assets_v1", "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "vocab_sha256": "", "models": []}
        if p.exists() and args.merge:
            cur = json.loads(p.read_text())
        entry = {k: info[k] for k in ("name", "file", "size", "file_sha256", "content_sha256", "bytes", "params", "variant")}
        cur["vocab_sha256"] = info["vocab_sha256"]
        cur["models"] = [m for m in cur.get("models", []) if m.get("name") != entry["name"]] + [entry]
        cur["models"].sort(key=lambda m: m.get("size", 0))
        cur["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        p.write_text(json.dumps(cur, ensure_ascii=False, indent=1) + "\n")
        print(f"[export] assets manifest -> {p}")


if __name__ == "__main__":
    main()
