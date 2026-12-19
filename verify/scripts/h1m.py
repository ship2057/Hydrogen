#!/usr/bin/env python3
"""Loader for Hydrogen H1 .h1m model files -> canonical state-dict param dict for h1_ref.

Tensor name mapping follows exported manifest names (export.py canonical names) -> model.py state_dict names.
Does not import lead code.
"""
import json, struct
import numpy as np

NAME_MAP = {
    "text.emb": "emb.weight", "text.pos": "pos",
    "text.ln_f.w": "ln_f_w", "text.ln_f.b": "ln_f_b", "text.pool_query": "pool_query",
    "text.q_proj": "q_proj.weight", "text.q_proj.bias": "q_proj.bias",
    "pair.obj": "pair_obj.weight", "pair.obj.bias": "pair_obj.bias",
    "pair.bg": "pair_bg.weight", "pair.bg.bias": "pair_bg.bias",
    "layout": "layout_head.weight", "layout.bias": "layout_head.bias",
    "mem.keys": "mem_keys", "mem.values": "mem_values",
    "compress.fc1": "compress_fc1.weight", "compress.fc1.bias": "compress_fc1.bias",
    "compress.fc2": "compress_fc2.weight", "compress.fc2.bias": "compress_fc2.bias",
    "init.ctx": "init_ctx.weight", "init.ctx.bias": "init_ctx.bias",
    "init.c": "init_c.weight", "init.c.bias": "init_c.bias",
    "init.fc1": "init_fc1.weight", "init.fc1.bias": "init_fc1.bias",
    "init.fc2": "init_fc2.weight", "init.fc2.bias": "init_fc2.bias",
    "route.fc1": "route_fc1.weight", "route.fc1.bias": "route_fc1.bias",
    "route.fc2": "route_fc2.weight", "route.fc2.bias": "route_fc2.bias",
    "film.fc1": "film_fc1.weight", "film.fc1.bias": "film_fc1.bias",
    "film.fc2": "film_fc2.weight", "film.fc2.bias": "film_fc2.bias",
    "hyper.w_msg": "w_msg.weight", "hyper.ln.w": "hln_w", "hyper.ln.b": "hln_b",
    "hyper.fc1": "h_fc1.weight", "hyper.fc1.bias": "h_fc1.bias",
    "hyper.fc2": "h_fc2.weight", "hyper.fc2.bias": "h_fc2.bias",
    "hyper.alpha": "alpha",
    "dec.ctx": "dec_ctx.weight", "dec.ctx.bias": "dec_ctx.bias",
    "dec.c": "dec_c.weight", "dec.c.bias": "dec_c.bias",
    "dec.fc1": "dec_fc1.weight", "dec.fc1.bias": "dec_fc1.bias",
    "dec.fc2": "dec_fc2.weight", "dec.fc2.bias": "dec_fc2.bias",
    "dec.fc3": "dec_fc3.weight", "dec.fc3.bias": "dec_fc3.bias",
}

def map_name(name):
    if name in NAME_MAP:
        return NAME_MAP[name]
    # text.layers.{i}.*
    if name.startswith("text.layers."):
        rest = name[len("text.layers."):]
        i = rest.split(".", 1)[0]
        tail = rest.split(".", 1)[1]
        m = {
            "ln1.w": f"ln1w.{i}", "ln1.b": f"ln1b.{i}", "ln2.w": f"ln2w.{i}", "ln2.b": f"ln2b.{i}",
            "qkv": f"qkv.{i}.weight", "qkv.bias": f"qkv.{i}.bias",
            "proj": f"proj.{i}.weight", "proj.bias": f"proj.{i}.bias",
            "fc1": f"fc1.{i}.weight", "fc1.bias": f"fc1.{i}.bias",
            "fc2": f"fc2.{i}.weight", "fc2.bias": f"fc2.{i}.bias",
        }
        if tail in m:
            return m[tail]
    raise KeyError(f"unmapped manifest tensor name: {name}")

def read_h1m(path):
    b = open(path, "rb").read()
    magic = b[:4]
    if magic != b"H1M1":
        raise ValueError(f"bad magic {magic!r}")
    version, ml, vl = struct.unpack_from("<III", b, 4)
    wl, tl = struct.unpack_from("<QQ", b, 16)
    flags, reserved = struct.unpack_from("<II", b, 32)
    assert version == 1, version
    assert len(b) == tl == 64 + ml + vl + wl + 32, (len(b), tl)
    man = json.loads(b[64:64 + ml])
    voc = json.loads(b[64 + ml:64 + ml + vl])
    W = np.frombuffer(b[64 + ml + vl:64 + ml + vl + wl], dtype="<f4")
    return {"bytes": b, "manifest": man, "vocab": voc, "weights": W, "header": {"version": version, "manifest_len": ml, "vocab_len": vl, "weights_len": wl, "total_len": tl, "flags": flags, "reserved": reserved}}

def load_canonical(path, dtype=np.float64):
    d = read_h1m(path)
    man = d["manifest"]; W = d["weights"]
    params = {}
    for t in man["tensors"]:
        cn = map_name(t["name"])
        arr = np.asarray(W[t["offset"]:t["offset"] + t["numel"]], dtype=dtype)
        shape = t["shape"]
        if len(shape) == 0 or shape == [1] and t["name"] == "hyper.alpha":
            params[cn] = float(arr.reshape(-1)[0])
        else:
            params[cn] = arr.reshape(shape)
    return d, params
