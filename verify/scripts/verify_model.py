#!/usr/bin/env python3
"""Independent H1 model-file format / hash / manifest / weight audit (no lead code imported)."""
import hashlib, json, math, os, struct, sys, time
import numpy as np

MAGIC = b"H1M1"
ROOT = "/home/ship-2057/dsh-space/tai/hydrogen_h1"
OUT = os.path.join(ROOT, "verify/out")

def sha256(b):
    return hashlib.sha256(b).hexdigest()

def parse_h1m(path):
    b = open(path, "rb").read()
    res = {"path": path, "file_bytes": len(b), "file_sha256": sha256(b), "issues": []}
    hdr = b[:64]
    magic = hdr[0:4]; version = struct.unpack_from("<I", hdr, 4)[0]
    manifest_len = struct.unpack_from("<I", hdr, 8)[0]
    vocab_len = struct.unpack_from("<I", hdr, 12)[0]
    weights_len = struct.unpack_from("<Q", hdr, 16)[0]
    total_len = struct.unpack_from("<Q", hdr, 24)[0]
    flags = struct.unpack_from("<I", hdr, 32)[0]
    reserved = struct.unpack_from("<I", hdr, 36)[0]
    pad = hdr[40:64]
    res.update({"magic": magic.decode("latin1"), "version": version, "manifest_len": manifest_len,
                "vocab_len": vocab_len, "weights_len": weights_len, "total_len": total_len,
                "flags": flags, "reserved": reserved, "header_pad_zero": all(x == 0 for x in pad)})
    if magic != MAGIC: res["issues"].append(f"bad magic {magic!r}")
    if version != 1: res["issues"].append(f"version {version}")
    if not res["header_pad_zero"]: res["issues"].append("header bytes 40..63 not zero")
    if reserved != 0: res["issues"].append(f"reserved={reserved}")
    # flags encodes variant: full=0, no_mem=1, no_comp=2, mlp_only=4 (export.py FLAGS)
    res["flags_raw"] = flags
    expect_total = 64 + manifest_len + vocab_len + weights_len + 32
    res["expected_total_len"] = expect_total
    if total_len != expect_total: res["issues"].append(f"total_len {total_len} != 64+m+v+w+32={expect_total}")
    if len(b) != total_len: res["issues"].append(f"file size {len(b)} != header total_len {total_len}")
    if weights_len % 4 != 0: res["issues"].append("weights_len not multiple of 4")
    mo = 64; vo = mo + manifest_len; wo = vo + vocab_len; to = wo + weights_len
    if to + 32 != len(b): res["issues"].append("sections do not fill file exactly")
    mbytes = b[mo:vo]; vbytes = b[vo:wo]; wbytes = b[wo:to]; trailer = b[to:to + 32]
    res["trailer_hex"] = trailer.hex()
    res["content_sha256_calc"] = sha256(b[:to])
    res["trailer_matches_content"] = (trailer.hex() == res["content_sha256_calc"])
    if not res["trailer_matches_content"]: res["issues"].append("trailer != SHA256(header||manifest||vocab||weights)")
    res["manifest_sha256"] = sha256(mbytes); res["vocab_sha256_bytes"] = sha256(vbytes); res["weights_sha256_bytes"] = sha256(wbytes)
    manifest = json.loads(mbytes); vocab = json.loads(vbytes)
    W = np.frombuffer(wbytes, dtype="<f4")
    res["weights_numel"] = int(W.size)
    res["weights_finite"] = bool(np.isfinite(W).all())
    if not res["weights_finite"]:
        bad = int((~np.isfinite(W)).sum()); res["issues"].append(f"{bad} non-finite weights")
    res["manifest"] = manifest; res["vocab_tokens"] = len(vocab["tokens"])
    return res, manifest, vocab, W, mbytes, vbytes


def expected_tensor_shapes(cfg, V):
    """Independent expected tensor name->shape table derived from DESIGN v1.2 + model equations."""
    d = int(cfg["d_model"]); ffn = int(cfg["ffn"]); nlay = int(cfg["n_layers"]); T = int(cfg["T"]); D = int(cfg["D"])
    dh = int(cfg["d_h"]); dk = int(cfg["d_key"]); K = int(cfg["n_slots"]); z = int(cfg["z_dim"]); raw = int(cfg["raw_dim"])
    init_h = int(cfg["init_hidden"]); dec_h = int(cfg["dec_hidden"]); mlp_h = int(cfg["mlp_hidden"]); patch = int(cfg["patch"])
    ctx = z if cfg.get("use_compress", True) else raw
    e = {"text.emb": [V, d], "text.pos": [int(cfg["max_tokens"]), d]}
    for i in range(nlay):
        p = f"text.layers.{i}."
        e.update({p + "ln1.w": [d], p + "ln1.b": [d], p + "qkv": [3 * d, d], p + "qkv.bias": [3 * d],
                  p + "proj": [d, d], p + "proj.bias": [d], p + "ln2.w": [d], p + "ln2.b": [d],
                  p + "fc1": [ffn, d], p + "fc1.bias": [ffn], p + "fc2": [d, ffn], p + "fc2.bias": [d]})
    e.update({"text.ln_f.w": [d], "text.ln_f.b": [d], "text.pool_query": [d],
              "text.q_proj": [dk, d], "text.q_proj.bias": [dk],
              "pair.obj": [2, d], "pair.obj.bias": [2], "pair.bg": [2, d], "pair.bg.bias": [2],
              "layout": [5, d], "layout.bias": [5],
              "mem.keys": [K, dk], "mem.values": [K, 4, 8, 8]})
    if cfg.get("use_compress", True):
        e.update({"compress.fc1": [256, raw], "compress.fc1.bias": [256], "compress.fc2": [z, 256], "compress.fc2.bias": [z]})
    e.update({"init.ctx": [dh, ctx], "init.ctx.bias": [dh], "init.c": [dh, d], "init.c.bias": [dh],
              "init.fc1": [init_h, 11 + 2 * dh + 8], "init.fc1.bias": [init_h], "init.fc2": [dh, init_h], "init.fc2.bias": [dh],
              "route.fc1": [128, ctx], "route.fc1.bias": [128], "route.fc2": [T * 2 * D, 128], "route.fc2.bias": [T * 2 * D],
              "film.fc1": [128, ctx], "film.fc1.bias": [128], "film.fc2": [T * 2 * dh, 128], "film.fc2.bias": [T * 2 * dh],
              "hyper.w_msg": [dh, dh], "hyper.ln.w": [dh], "hyper.ln.b": [dh],
              "hyper.fc1": [mlp_h, dh], "hyper.fc1.bias": [mlp_h], "hyper.fc2": [dh, mlp_h], "hyper.fc2.bias": [dh],
              "hyper.alpha": [],
              "dec.ctx": [dh, ctx], "dec.ctx.bias": [dh], "dec.c": [dh, d], "dec.c.bias": [dh],
              "dec.fc1": [dec_h, 3 * dh + 8 + 11], "dec.fc1.bias": [dec_h], "dec.fc2": [dec_h, dec_h], "dec.fc2.bias": [dec_h],
              "dec.fc3": [patch * patch * 3, dec_h], "dec.fc3.bias": [patch * patch * 3]})
    return e

def audit(path, checkpoint_dirs=()):
    res, man, vocab, W, mbytes, vbytes = parse_h1m(path)
    cfg = man.get("config", {})
    res["config"] = cfg
    res["manifest_keys"] = sorted(man.keys())
    res["manifest_scalars"] = {k: man[k] for k in man if k not in ("tensors", "config", "vocab", "vocab_tokens")}
    tensors = man.get("tensors", [])
    res["n_tensors"] = len(tensors)
    # tensor offset/numel continuity and overlap check
    order = sorted(tensors, key=lambda t: t["offset"])
    issues = res["issues"]
    cur = 0; total_numel = 0; overlaps = 0; gaps = 0
    seen_names = set()
    for t in order:
        n = t["name"]
        if n in seen_names: issues.append(f"duplicate tensor name {n}")
        seen_names.add(n)
        numel = int(t["numel"])
        prod = 1
        for s in t["shape"]: prod *= int(s)
        if prod != numel: issues.append(f"tensor {n}: shape product {prod} != numel {numel}")
        if int(t["offset"]) != cur:
            if int(t["offset"]) < cur: overlaps += 1
            else: gaps += 1
            issues.append(f"tensor {n}: offset {t['offset']} != contiguous {cur}")
        cur = int(t["offset"]) + numel
        total_numel += numel
    res["offset_noncontiguous"] = overlaps + gaps
    res["sum_numel"] = total_numel
    res["weights_len_numel"] = res["weights_len"] // 4
    res["num_params_manifest"] = man.get("num_params")
    if total_numel != res["weights_len"] // 4: issues.append(f"sum numel {total_numel} != weights_len/4 {res['weights_len']//4}")
    if man.get("num_params") != total_numel: issues.append(f"manifest num_params {man.get('num_params')} != sum numel {total_numel}")
    res["model_bytes_manifest"] = man.get("model_bytes")
    if "model_bytes" in man and man.get("model_bytes") != res["file_bytes"]:
        issues.append(f"manifest model_bytes {man.get('model_bytes')} != file bytes {res['file_bytes']}")
    if "model_bytes" not in man:
        res["observations"] = res.get("observations", []) + ["manifest has no model_bytes field; DESIGN v1.1 manifest list does not require it (CLI reports model_bytes)"]
    # hash fields
    res["manifest_vocab_sha256"] = man.get("vocab_sha256")
    res["manifest_weights_sha256"] = man.get("weights_sha256")
    res["vocab_sha256_ok"] = (man.get("vocab_sha256") == res["vocab_sha256_bytes"])
    res["weights_sha256_ok"] = (man.get("weights_sha256") == res["weights_sha256_bytes"])
    if not res["vocab_sha256_ok"]: issues.append("manifest vocab_sha256 mismatch")
    if not res["weights_sha256_ok"]: issues.append("manifest weights_sha256 mismatch")
    # source checkpoint
    sc = man.get("source_checkpoint_sha256")
    res["source_checkpoint_sha256"] = sc
    res["source_checkpoint_match"] = None
    if sc:
        for d in checkpoint_dirs:
            if not os.path.isdir(d): continue
            for fn in os.listdir(d):
                fp = os.path.join(d, fn)
                if os.path.isfile(fp) and sha256(open(fp, "rb").read()) == sc:
                    res["source_checkpoint_match"] = fp
        if res["source_checkpoint_match"] is None and checkpoint_dirs:
            # check metadata listing in checkpoint dir
            for d in checkpoint_dirs:
                if not os.path.isdir(d): continue
                for fn in os.listdir(d):
                    if fn.endswith(".sha256") or fn.endswith("export_meta.json"):
                        res.setdefault("checkpoint_meta_files", []).append(os.path.join(d, fn))
    # config vs DESIGN
    c = cfg
    exp = {"res": None, "cells": None, "patch": 8, "d_model": 128, "n_layers": 4, "n_heads": 4, "ffn": 256,
           "max_tokens": 16, "d_key": 64, "d_h": 48, "z_dim": 256, "raw_dim": 4096, "n_slots": 48,
           "n_queries": 8, "topk": 2, "T": 4, "ret_tau": 0.1, "route_tau": 1.0,
           "init_hidden": 96, "dec_hidden": 96, "mlp_hidden": 96}
    res["config_issues"] = []
    for k, v in exp.items():
        if k in ("res", "cells"): continue
        if c.get(k) != v: res["config_issues"].append(f"config {k}={c.get(k)} expected {v}")
    r = c.get("res"); cells = c.get("cells")
    if r not in (128, 256): res["config_issues"].append(f"res {r}")
    else:
        if cells != r // 8: res["config_issues"].append(f"cells {cells} != res/8")
        if c.get("D") != int(math.log2(cells * cells)): res["config_issues"].append(f"D {c.get('D')} != log2(cells^2)")
    ld = c.get("local_dims")
    exp_ld = [0, 1, 4, 5] if cells == 16 else [0, 1, 5, 6]
    res["local_dims"] = ld
    if ld is not None and list(ld) != exp_ld:
        res["config_issues"].append(f"local_dims {ld} != {exp_ld}")
    if ld is None:
        res["config_issues"].append("config missing local_dims (v1.3 contract)")
    variant = man.get("variant", cfg.get("variant"))
    res["variant"] = variant
    exp_flags = {"full": 0, "no_mem": 1, "no_comp": 2, "mlp_only": 4}.get(variant)
    res["expected_flags"] = exp_flags
    if exp_flags is not None and res["flags_raw"] != exp_flags: issues.append(f"flags={res['flags_raw']} != expected {exp_flags} for variant {variant}")
    exp_use = {"full": (True, True, True), "no_mem": (False, True, True), "no_comp": (True, False, True), "mlp_only": (True, True, False)}
    if variant in exp_use:
        got = (bool(c.get("use_memory")), bool(c.get("use_compress")), bool(c.get("use_hypercube")))
        if got != exp_use[variant]: res["config_issues"].append(f"variant {variant} flags {got}")
    for x in res["config_issues"]: issues.append("CONFIG: " + x)
    # tensor set checks
    tmap = {t["name"]: t for t in tensors}
    def expect(name, shape):
        if name not in tmap: issues.append(f"missing tensor {name}"); return
        if list(tmap[name]["shape"]) != list(shape): issues.append(f"tensor {name} shape {tmap[name]['shape']} != {shape}")
    # exact tensor name/shape set (independent expected table)
    exp_shapes = expected_tensor_shapes(c, len(toks)) if "toks" in dir() else None
    try:
        exp_shapes = expected_tensor_shapes(c, len(vocab["tokens"]))
        missing = sorted(set(exp_shapes) - set(tmap)); extra = sorted(set(tmap) - set(exp_shapes))
        shape_bad = [n for n in exp_shapes if n in tmap and list(tmap[n]["shape"]) != exp_shapes[n]]
        exp_numel = sum(int(np.prod(s)) if s else 1 for s in exp_shapes.values())
        res["tensor_set"] = {"n_expected": len(exp_shapes), "n_actual": len(tmap), "missing": missing, "extra": extra, "shape_mismatch": shape_bad,
                             "expected_total_params": exp_numel}
        if exp_numel != total_numel: issues.append(f"expected total params from shapes {exp_numel} != actual {total_numel}")
        for x in missing: issues.append(f"missing expected tensor {x}")
        for x in extra: issues.append(f"unexpected tensor {x}")
        for x in shape_bad: issues.append(f"tensor {x} shape {tmap[x]['shape']} != expected {exp_shapes[x]}")
    except Exception as ex:
        issues.append(f"expected tensor table failed: {ex}")
    # memory bank
    mem_keys = mem_val = None
    for n, t in tmap.items():
        if n in ("mem.keys", "mem_keys", "memory.keys") or n.endswith("mem_keys"):
            mem_keys = t
        if n in ("mem.values", "mem_values", "memory.values") or n.endswith("mem_values"):
            mem_val = t
    if mem_keys is None or mem_val is None:
        # discover by shape
        for t in tensors:
            if t["shape"] == [48, 64] and mem_keys is None and "key" in t["name"].lower(): mem_keys = t
            if t["shape"] == [48, 4, 8, 8] and mem_val is None: mem_val = t
    res["mem_keys"] = mem_keys["name"] if mem_keys else None
    res["mem_values"] = mem_val["name"] if mem_val else None
    if mem_keys:
        res["mem_keys_numel"] = mem_keys["numel"]
        res["mem_keys_bytes"] = mem_keys["numel"] * 4
    if mem_val:
        res["mem_values_numel"] = mem_val["numel"]
        res["mem_values_bytes"] = mem_val["numel"] * 4
    res["memory_bank_bytes"] = (res.get("mem_keys_bytes", 0) + res.get("mem_values_bytes", 0))
    res["memory_bank_expected_bytes"] = 48 * (64 + 256) * 4
    if res["memory_bank_bytes"] != res["memory_bank_expected_bytes"]:
        issues.append(f"memory bank bytes {res['memory_bank_bytes']} != {res['memory_bank_expected_bytes']}")
    # weight stats per tensor; also check semantic stats for memory
    res["tensor_stats"] = []
    if mem_keys and mem_val:
        mk = W[mem_keys["offset"]:mem_keys["offset"] + mem_keys["numel"]].reshape(mem_keys["shape"])
        mv = W[mem_val["offset"]:mem_val["offset"] + mem_val["numel"]].reshape(mem_val["shape"])
        res["mem_keys_norm_range"] = [float(np.linalg.norm(mk, axis=-1).min()), float(np.linalg.norm(mk, axis=-1).max())]
        res["mem_values_shape_slot_mask_mean"] = [float(mv[i, 0].mean()) for i in range(13)]
        res["mem_values_spare_slot_absmax"] = float(np.abs(mv[45:48]).max()) if mv.shape[0] >= 48 else None
        res["mem_values_slot_norms"] = [round(float(np.linalg.norm(mv[i])), 4) for i in range(mv.shape[0])]
        res["tensor_stats"].append({"name": mem_keys["name"], "mean": float(mk.mean()), "std": float(mk.std()), "absmax": float(np.abs(mk).max())})
        res["tensor_stats"].append({"name": mem_val["name"], "mean": float(mv.mean()), "std": float(mv.std()), "absmax": float(np.abs(mv).max())})
    # param breakdown
    def numel_of(names):
        return sum(int(tmap[n]["numel"]) for n in names if n in tmap)
    text_names = [n for n in tmap if n.startswith("text.") or n.startswith("pair.")]
    res["text_encoder_params_guess"] = numel_of(text_names)
    res["text_encoder_param_names"] = sorted(text_names)
    res["params_by_group"] = {
        "text+pairs": numel_of([n for n in tmap if n.startswith(("text.", "pair."))]),
        "memory": numel_of([n for n in tmap if n.startswith("mem.")]),
        "compress": numel_of([n for n in tmap if n.startswith("compress.")]),
        "init": numel_of([n for n in tmap if n.startswith("init.")]),
        "route+film": numel_of([n for n in tmap if n.startswith(("route.", "film."))]),
        "hyper": numel_of([n for n in tmap if n.startswith("hyper.")]),
        "decoder": numel_of([n for n in tmap if n.startswith("dec.")]),
    }
    res["total_params_verified"] = total_numel
    res["params_limit_10M_ok"] = total_numel <= 10_000_000
    if total_numel > 10_000_000: issues.append(f"param count {total_numel} > 10M")
    # state accounting (independent formula; compare to CLI later)
    T = c.get("T", 4); D = c.get("D"); NQ = c.get("n_queries", 8); z = c.get("z_dim", 256)
    canvas_bytes = 11 * 8 * 8 * 4
    route_bytes = T * 2 * D * 4
    pair_bytes = NQ * 2 * 2 * 4
    raw_bytes = c.get("raw_dim", 4096) * 4
    res["state_compressed_formula"] = {"z": z * 4, "canvas": canvas_bytes, "total_z_plus_canvas": z * 4 + canvas_bytes,
                                       "extra_routing": route_bytes, "extra_pairing": pair_bytes}
    res["state_raw_formula"] = {"raw_context": raw_bytes, "canvas": canvas_bytes, "total_raw_plus_canvas": raw_bytes + canvas_bytes,
                                "extra_routing": route_bytes, "extra_pairing": pair_bytes}
    res["exec_state_X_bytes"] = cells * cells * c.get("d_h", 48) * 4 if cells else None
    res["exec_state_X_floats"] = cells * cells * c.get("d_h", 48) if cells else None
    res["manifest_state_accounting"] = man.get("state_accounting")
    sa = man.get("state_accounting") or {}
    if sa:
        exp_sa = {"memory_bytes": 48 * (64 + 4 * 8 * 8) * 4,
                  "compressed_bytes": (z * 4 + canvas_bytes) if c.get("use_compress", True) else (raw_bytes + canvas_bytes),
                  "raw_bytes": raw_bytes + canvas_bytes}
        for k, v in exp_sa.items():
            if sa.get(k) != v: issues.append(f"manifest state_accounting.{k}={sa.get(k)} expected {v}")
    # vocab checks
    toks = vocab["tokens"]; text2id = {t["text"]: i for i, t in enumerate(toks)}
    res["vocab"] = {"n": len(toks), "kinds": {k: sum(1 for t in toks if t["kind"] == k) for k in ("pad", "unk", "shape", "color", "func")},
                    "max_tokens": vocab.get("max_tokens"), "slot_bases": {k: vocab.get(k) for k in ("shape_slot_base", "objcolor_slot_base", "bgcolor_slot_base", "num_slots")}}
    emb = [t for t in tensors if t["name"] in ("text.emb.weight", "emb.weight", "text.emb") or t["shape"] == [len(toks), int(cfg.get("d_model", 128))]]
    res["emb_tensor"] = emb[0]["name"] if emb else None
    dm = int(cfg.get("d_model", 128))
    if not emb: issues.append(f"no embedding tensor with shape [V,{dm}]")
    elif emb[0]["shape"] != [len(toks), dm]: issues.append(f"emb shape {emb[0]['shape']} != [{len(toks)},{dm}]")
    res["tensor_names"] = sorted(tmap.keys())
    res["issues"] = issues
    return res

if __name__ == "__main__":
    paths = sys.argv[1:]
    if not paths:
        import glob
        paths = sorted(glob.glob(os.path.join(ROOT, "infer_go/models/*.h1m")))
    allres = []
    for p in paths:
        r = audit(p, checkpoint_dirs=[os.path.join(ROOT, "train_export/checkpoints")])
        allres.append(r)
        print("=" * 100)
        print(p)
        for k in ("file_bytes", "file_sha256", "total_len", "manifest_len", "vocab_len", "weights_len", "trailer_hex",
                  "content_sha256_calc", "trailer_matches_content", "manifest_sha256", "vocab_sha256_ok", "weights_sha256_ok",
                  "weights_finite", "n_tensors", "sum_numel", "num_params_manifest", "model_bytes_manifest", "variant",
                  "memory_bank_bytes", "memory_bank_expected_bytes", "text_encoder_params_guess", "params_limit_10M_ok",
                  "state_compressed_formula", "state_raw_formula", "exec_state_X_bytes", "memory_bank_expected_bytes",
                  "source_checkpoint_match", "vocab", "issues"):
            print(f"{k}: {r.get(k)}")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "model_audit.json"), "w") as f:
        json.dump(allres, f, indent=2, ensure_ascii=False)
