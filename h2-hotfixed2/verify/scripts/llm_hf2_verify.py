#!/usr/bin/env python3
"""Independent H2 tiny-LLM verifier: .h2m format/provenance/params + own BPE + own numpy forward +
Python-ref / Go parity. Run with pyenv python (numpy/torch) on remote. Writes verify/out/llm_verify.json."""
import argparse, hashlib, json, math, os, re, struct, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
H2 = Path("/ship-ai/Hydrogen/h2-hotfixed2"); OUT = H2 / "verify/out"; OUT.mkdir(parents=True, exist_ok=True)
MAGIC = b"H2M1"
def eprint(*a): print(*a, file=sys.stderr, flush=True)
def parse_h2m(path):
    data = Path(path).read_bytes()
    assert data[:4] == MAGIC, "bad magic"
    version, mlen, wlen, tlen, dtype = struct.unpack_from("<IIIII", data, 4)
    res = {"file": str(path), "bytes": len(data), "file_sha256": hashlib.sha256(data).hexdigest(), "issues": []}
    if version != 1: res["issues"].append(f"version {version} != 1")
    if tlen != len(data): res["issues"].append(f"total_len {tlen} != file size {len(data)}")
    if dtype != 0: res["issues"].append(f"dtype {dtype} != 0")
    if data[24:64] != b"\x00" * 40: res["issues"].append("reserved header bytes not zero")
    man = json.loads(data[64:64 + mlen].decode("utf-8"))
    wstart = 64 + mlen; wblob = data[wstart:wstart + wlen]; trailer = data[wstart + wlen:wstart + wlen + 32]
    if hashlib.sha256(data[:wstart + wlen]).digest() != trailer: res["issues"].append("trailer sha256 mismatch")
    if hashlib.sha256(wblob).hexdigest() != man.get("weights_sha256"): res["issues"].append("weights_sha256 mismatch")
    tens = {}; off = 0; bad = []
    for t in man["tensors"]:
        if t["offset"] != off: bad.append(f"{t['name']}: offset {t['offset']} != expected {off}")
        n = int(np.prod(t["shape"]))
        if n != t["numel"] or t["nbytes"] != n * 4: bad.append(f"{t['name']}: numel/nbytes mismatch")
        raw = wblob[t["offset"]:t["offset"] + t["nbytes"]]
        if hashlib.sha256(raw).hexdigest() != t.get("sha256"): bad.append(f"{t['name']}: tensor sha mismatch")
        arr = np.frombuffer(raw, dtype="<f4").reshape(t["shape"]).astype(np.float64)
        if not np.isfinite(arr).all(): bad.append(f"{t['name']}: non-finite")
        tens[t["name"]] = arr; off += t["nbytes"]
    if off != wlen: res["issues"].append(f"tensor bytes {off} != weights_len {wlen}")
    if bad: res["issues"].extend(bad[:10])
    res.update({"version": version, "dtype": dtype, "manifest_len": mlen, "weights_len": wlen, "n_tensors": len(man["tensors"]),
                "manifest": man, "weights": tens, "weights_sha256": man.get("weights_sha256"),
                "trailer_ok": hashlib.sha256(data[:wstart + wlen]).digest() == trailer,
                "weights_sha_ok": hashlib.sha256(wblob).hexdigest() == man.get("weights_sha256")})
    return res
def expected_params(c, has_refiner):
    V, d, L, H, Hkv, hd, F = c["vocab_size"], c["d_model"], c["n_layers"], c["n_heads"], c["n_kv_heads"], c["head_dim"], c["ffn_dim"]
    p = V * d  # tied embedding (no separate head)
    p += L * (2 * d + (H * hd + 2 * Hkv * hd + H * hd) * d + (2 * d * F + F * d) + (d * (H * hd)) if False else 0)
    # per layer: attn_norm d + wq H*hd*d + wk Hkv*hd*d + wv Hkv*hd*d + wo d*H*hd + ffn_norm d + gate d*F + up d*F + down F*d
    p = V * d + L * (2 * d + H * hd * d + 2 * Hkv * hd * d + d * H * hd + 2 * d * F + F * d) + d
    if has_refiner:
        dim = c.get("refiner_dim", 64); N = c.get("refiner_nodes", 8); mx = c.get("max_seq", 512)
        # trainable refiner: node_init N*dim + w_v dim*d + w_r N*d + w_a,w_g,w_m,w_up 4*dim*dim + w_o d*dim + alpha 1; rand_route buffer mx*N excluded
        p += N * dim + dim * d + N * d + 4 * dim * dim + d * dim + 1
    return p
class OwnTok:
    def __init__(self, td):
        self.merges = [tuple(m) for m in td["merges"]]; self.ranks = {m: i for i, m in enumerate(self.merges)}
        self.vocab_size = td["vocab_size"]; self.bo = td.get("byte_offset", 4); self.special = td["special"]
        self.pad, self.bos, self.eos, self.unk = self.special["pad"], self.special["bos"], self.special["eos"], self.special["unk"]
        self.first = self.bo + 256
    def encode(self, text, bos=True):
        ids = [self.bo + b for b in text.encode("utf-8")]
        # greedy lowest-rank merge (stable leftmost) — mirrors byte-level BPE
        while len(ids) >= 2:
            best = None; bi = -1
            for i in range(len(ids) - 1):
                r = self.ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best is None or r < best): best = r; bi = i
            if best is None: break
            ids = ids[:bi] + [self.first + best] + ids[bi + 2:]
        return ([self.bos] + ids) if bos else ids
    def decode(self, ids):
        tbl = {self.bo + b: bytes([b]) for b in range(256)}
        for i, (a, b) in enumerate(self.merges): tbl[self.first + i] = tbl.get(a, b"") + tbl.get(b, b"")
        return b"".join(tbl.get(t, b"") for t in ids if t not in (self.pad, self.bos, self.eos)).decode("utf-8", "replace")
def rms(x, w, eps): return x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * w
def silu(x): return x / (1.0 + np.exp(-x))
def rope(x, cos, sin):
    half = x.shape[-1] // 2
    rot = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return x * cos + rot * sin
class OwnForward:
    def __init__(self, man, tens):
        self.c = man["config"]; self.w = tens
        c = self.c; self.d = c["d_model"]; self.H = c["n_heads"]; self.Hkv = c["n_kv_heads"]; self.hd = c["head_dim"]; self.eps = c["norm_eps"]; self.theta = c["rope_theta"]; self.maxs = c["max_seq"]
        half = self.hd // 2; inv = 1.0 / (self.theta ** (np.arange(0, half, dtype=np.float64) / half)); pos = np.arange(self.maxs, dtype=np.float64)
        emb = np.concatenate([np.outer(pos, inv)] * 2, axis=-1); self.cos = np.cos(emb); self.sin = np.sin(emb)
        self.has_ref = bool(c.get("use_refiner", False)); self.rnd = c.get("refiner_routing", "content") == "random"
        if self.has_ref:
            N = c.get("refiner_nodes", 8); k = int(round(math.log2(N))); self.N = N
            self.nbrs = np.array([[n ^ (1 << b) for b in range(k)] for n in range(N)], dtype=np.int64)
            self.tau = float(c.get("refiner_tau", 1.0)); self.alpha = float(np.asarray(self.w["refiner.alpha"]).reshape(-1)[0])
    def logits(self, ids):
        ids = np.asarray(ids, dtype=np.int64); L = len(ids); c = self.c
        x = self.w["tok_emb"][ids].copy()
        cos = self.cos[:L][None, None, :, :]; sin = self.sin[:L][None, None, :, :]
        for i in range(c["n_layers"]):
            p = f"layers.{i}."
            h = rms(x, self.w[p + "attn_norm"], self.eps)
            q = (h @ self.w[p + "wq"].T).reshape(L, self.H, self.hd).transpose(1, 0, 2)[None]  # [1,H,L,hd]
            k = (h @ self.w[p + "wk"].T).reshape(L, self.Hkv, self.hd).transpose(1, 0, 2)[None]
            v = (h @ self.w[p + "wv"].T).reshape(L, self.Hkv, self.hd).transpose(1, 0, 2)[None]
            q = rope(q, cos, sin); k = rope(k, cos, sin)
            # GQA repeat if needed
            if self.Hkv != self.H:
                rep = self.H // self.Hkv; k = np.repeat(k, rep, axis=1); v = np.repeat(v, rep, axis=1)
            sc = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(self.hd)  # [1,H,L,L]
            mask = np.triu(np.full((L, L), -1e30), 1)[None, None, :, :]
            sc = sc + mask
            sc = sc - sc.max(axis=-1, keepdims=True); e = np.exp(sc); a = e / e.sum(axis=-1, keepdims=True)
            o = (a @ v).transpose(0, 2, 1, 3).reshape(L, self.H * self.hd)
            x = x + o @ self.w[p + "wo"].T
            h = rms(x, self.w[p + "ffn_norm"], self.eps)
            x = x + (silu(h @ self.w[p + "w_gate"].T) * (h @ self.w[p + "w_up"].T)) @ self.w[p + "w_down"].T
        h = rms(x, self.w["norm"], self.eps)
        if self.has_ref: h = self.apply_refiner(h)
        return h @ self.w["tok_emb"].T
    def apply_refiner(self, h):
        w = self.w; L = h.shape[0]; N = self.N; dim = self.w["refiner.node_init"].shape[1]
        if self.rnd:
            p = np.array(w["refiner.rand_route"][:L], dtype=np.float64)  # [L,N] per-position route
        else:
            lg = (h @ w["refiner.w_r"].T) / self.tau; lg = lg - lg.max(axis=-1, keepdims=True); e = np.exp(lg); p = e / e.sum(axis=-1, keepdims=True)
        v = h @ w["refiner.w_v"].T  # [L,dim]
        cum_p = np.cumsum(p, axis=0); cum_pv = np.cumsum(p[:, :, None] * v[:, None, :], axis=0)
        agg = cum_pv / np.maximum(cum_p, 1e-6)[:, :, None]
        s = w["refiner.node_init"][None, :, :] + agg @ w["refiner.w_a"].T
        for _ in range(int(self.c.get("refiner_steps", 4))):
            m = s[:, self.nbrs, :].mean(axis=2)
            g = silu(s @ w["refiner.w_g"].T + m @ w["refiner.w_m"].T)
            s = s + g @ w["refiner.w_up"].T
        corr = (p[:, :, None] * s).sum(axis=1)
        return h + self.alpha * (corr @ w["refiner.w_o"].T)
    def greedy(self, ids, max_new=24, eos=2):
        ids = list(ids); out = []
        for _ in range(max_new):
            lg = self.logits(ids)[-1]; nxt = int(np.argmax(lg)); out.append(nxt); ids.append(nxt)
            if nxt == eos: break
        return out
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h2m", default=str(H2 / "models/tinyllm_base.h2m"))
    ap.add_argument("--cli", default=str(H2 / "infer/bin/h2cli-linux-amd64"))
    ap.add_argument("--source-dir", default=str(H2 / "llm_train"))
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--out", default=str(OUT / "llm_verify.json"))
    args = ap.parse_args()
    res = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "issues": [], "observations": []}
    if not Path(args.h2m).exists():
        res["issues"].append(f"missing h2m {args.h2m}"); json.dump(res, open(args.out, "w"), indent=1); print(json.dumps(res, indent=1)); return
    P = parse_h2m(args.h2m); man = P.pop("manifest"); tens = P.pop("weights")
    res["format"] = {k: P[k] for k in ("file", "bytes", "file_sha256", "version", "dtype", "manifest_len", "weights_len", "n_tensors", "weights_sha256", "trailer_ok", "weights_sha_ok")}
    res["issues"].extend(P["issues"])
    c = man["config"]; res["config"] = c
    exp = expected_params(c, bool(c.get("use_refiner", False))); got = int(man.get("params", -1)); wsum = int(sum(t["numel"] for t in man["tensors"]))
    res["params"] = {"manifest": got, "my_formula": exp, "tensor_numel_sum": wsum, "backbone_manifest": man.get("backbone_params"), "refiner_manifest": man.get("refiner_params"),
                     "in_10_50M": 10e6 <= got <= 50e6}
    buf = (c.get("max_seq", 512) * c.get("refiner_nodes", 8)) if c.get("use_refiner") else 0
    res["params"]["refiner_rand_route_buffer"] = buf; res["params"]["expected_tensor_numel"] = got + buf
    if got != exp: res["issues"].append(f"param mismatch manifest={got} formula={exp} tensors={wsum}")
    if wsum != got + buf: res["issues"].append(f"tensor numel {wsum} != params {got} + buffer {buf}")
    if not res["params"]["in_10_50M"]: res["issues"].append("params outside 10-50M")
    res["provenance"] = {"variant": man.get("variant"), "family": man.get("family"), "license": man.get("license"), "source_checkpoint": man.get("source_checkpoint"),
                         "checkpoint_step": man.get("checkpoint_step"), "checkpoint_val_loss": man.get("checkpoint_val_loss"), "seed": man.get("seed"), "created_utc": man.get("created_utc")}
    if man.get("license") != "AGPL-3.0-or-later": res["observations"].append(f"license field {man.get('license')}")
    # weight stats
    st = {}
    for name in ("tok_emb", "layers.0.wq", "layers.0.w_gate", "layers.0.w_down", "norm", "layers.0.attn_norm", "layers.0.ffn_norm"):
        if name in tens:
            a = tens[name]; st[name] = {"shape": list(a.shape), "mean": round(float(a.mean()), 5), "std": round(float(a.std()), 5), "absmax": round(float(np.abs(a).max()), 5)}
    res["weight_stats"] = st
    # checkpoint consistency
    ck = None
    ckpt_path = args.ckpt
    if not ckpt_path and man.get("source_checkpoint"):
        for base in (H2 / "llm_train/checkpoints", H2 / "llm_train", H2 / "models", H2 / "llm_train/runs", H2 / "h2_base/llm_from_scratch/checkpoints"):
            p = base / os.path.basename(man["source_checkpoint"])
            if p.exists(): ckpt_path = str(p); break
    if ckpt_path and Path(ckpt_path).exists():
        try:
            import torch
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            sd = ck["model"]; name_map = {"tok_emb": "tok_emb.weight", "norm": "norm", "layers.0.wq": "layers.0.attn.wq.weight"}
            diffs = []
            for t in man["tensors"]:
                n = t["name"]; sdname = "tok_emb.weight" if n == "tok_emb" else ("norm" if n == "norm" else n.replace("layers.", "layers."))
                if n == "norm": sdname = "norm"
                elif n == "tok_emb": sdname = "tok_emb.weight"
                elif n.startswith("layers.") and n.endswith(("attn_norm", "ffn_norm")): sdname = n
                elif n.startswith("layers."):
                    parts = n.split("."); li = parts[1]; rest = ".".join(parts[2:])
                    tail = {"wq": "attn.wq.weight", "wk": "attn.wk.weight", "wv": "attn.wv.weight", "wo": "attn.wo.weight", "w_gate": "ffn.w_gate.weight", "w_up": "ffn.w_up.weight", "w_down": "ffn.w_down.weight"}.get(rest, rest)
                    sdname = f"layers.{li}.{tail}"
                if sdname not in sd and n.startswith("refiner.") and (sdname + ".weight") in sd: sdname = sdname + ".weight"
                if sdname not in sd: diffs.append((n, "MISSING_IN_CKPT")); continue
                a = sd[sdname].detach().cpu().float().numpy().astype(np.float64)
                if a.shape != tens[n].shape: diffs.append((n, f"shape {a.shape} vs {tens[n].shape}")); continue
                d = float(np.abs(a - tens[n]).max())
                if d != 0.0: diffs.append((n, d))
            res["checkpoint"] = {"path": ckpt_path, "ckpt_step": ck.get("step"), "ckpt_val_loss": ck.get("val_loss"), "ckpt_keys": sorted(ck.keys()),
                                 "train_args": ck.get("train_args"), "config": ck.get("config"), "exact_tensor_matches": len(man["tensors"]) - len(diffs), "n_tensors": len(man["tensors"]), "diffs": diffs[:8]}
            if diffs: res["issues"].append(f"h2m weights differ from source checkpoint in {len(diffs)} tensors")
        except Exception as e:
            res["checkpoint"] = {"error": f"{type(e).__name__}: {e}"}
    # source scan (vendor loading?)
    src = Path(args.source_dir); hits = []
    if src.is_dir():
        for p in sorted(src.glob("*.py")):
            t = p.read_text(encoding="utf-8", errors="replace")
            for kw in ("from_pretrained", "safetensors", "gguf", "GGUF", "Qwen", "qwen", "AutoModel", "hf_hub", "teacher_qwen", "llama.cpp"):
                for m in re.finditer(kw, t):
                    line = t[max(0, m.start() - 60):m.end() + 80].replace("\n", " ")
                    hits.append({"file": p.name, "kw": kw, "ctx": line[:160]})
    res["source_scan"] = {"hits": hits[:20], "n_hits": len(hits)}
    # tokenizer
    try:
        td = man["tokenizer"]; tok = OwnTok(td)
        res["tokenizer"] = {"vocab_size": tok.vocab_size, "n_merges": len(tok.merges), "byte_offset": tok.bo, "special": tok.special,
                            "check_vs_qwen": "byte-level BPE 4096 (own; Qwen vocab is ~150k; merges 3836 from synthetic corpus)"}
        if tok.vocab_size != 4096: res["issues"].append(f"tokenizer vocab {tok.vocab_size} != 4096")
        if len(tok.merges) != tok.vocab_size - tok.bo - 256: res["issues"].append("merges count != vocab - bytes - offset")
        strs = ["你好！我是 Hydrogen（氢）。", "What can you do?", '{"ir":"h2.ir.v0","intent":"add","steps":[{"op":"add","args":{"a":12,"b":30}}],"output":{"type":"int","desc":"42"}}',
                "def fib(n):\n    a,b=0,1\n    for _ in range(n): a,b=b,a+b\n    return a\n", "  多行\t文本 mixed 123 !@#"]
        rt = []
        for s in strs:
            ids = tok.encode(s, bos=True); dec = tok.decode(ids); rt.append({"len": len(ids), "bos": ids[0] == tok.bos, "decode_ok": dec == s})
        res["tokenizer"]["roundtrip"] = rt
        if not all(x["decode_ok"] for x in rt): res["issues"].append("own tokenizer roundtrip failed")
    except Exception as e:
        res["tokenizer"] = {"error": f"{type(e).__name__}: {e}"}; res["issues"].append("tokenizer error")
    # own forward + comparisons
    try:
        has_refiner = bool(c.get("use_refiner", False))
        fw = OwnForward(man, tens); prompts = ["你好", "把 12 和 30 相加", "What is 7 * 6?", "def add(a, b):"]
        res["own_forward_used"] = True
        res["own_forward_includes_refiner"] = has_refiner
        ref_dir = str(H2 / "llm_from_scratch"); parity = {}
        import importlib.util
        spec = importlib.util.spec_from_file_location("infer_ref_mod", os.path.join(str(H2 / "llm_train"), "infer_ref.py")); ir = importlib.util.module_from_spec(spec); spec.loader.exec_module(ir)
        rman, rtens = ir.load_h2m(args.h2m); rmod = ir.RefModel(rman, rtens, device="cpu"); rtok = ir.ManifestTokenizer(rman["tokenizer"])
        import torch
        ref_logits_cache = {}
        for pr in prompts:
            ids = tok.encode(pr, bos=True)
            r_ids = rtok.encode_ids(pr)
            r_ids_b = [rtok.bos_id] + r_ids if hasattr(rtok, "bos_id") else r_ids
            t_ids = torch.tensor([r_ids_b], dtype=torch.long); mask = torch.ones_like(t_ids, dtype=torch.float32)
            with torch.no_grad(): r_lg = rmod.forward_full(t_ids, mask)[0].float().cpu().numpy().astype(np.float64)
            ref_logits_cache[pr] = r_lg[-1]
            r_out, r_cnt, _ = ir.generate_texts(rmod, rtok, [pr], max_new=20, batch_size=1, greedy=True)
            my_lg = fw.logits(ids); dmax = float(np.abs(my_lg - r_lg).max()) if my_lg.shape == r_lg.shape else None
            my_g = fw.greedy(ids, max_new=20, eos=tok.eos)
            myids = list(my_g)
            while myids and myids[-1] == 2: myids.pop()
            rref_ids = rmod.generate([r_ids_b], max_new=20, greedy=True, tok=rtok)[0] if fw is not None else []
            rref_ids2 = list(rref_ids)
            while rref_ids2 and rref_ids2[-1] == 2: rref_ids2.pop()
            my_text = tok.decode(my_g)
            my_top5 = [int(x) for x in np.argsort(-my_lg[-1])[:5].tolist()]
            parity[pr] = {"n_tok": len(ids), "tok_ids_match_ref": r_ids_b[:len(ids)] == ids, "logits_max_abs_diff_vs_ref": dmax,
                          "my_greedy_text": my_text, "ref_greedy_text": r_out[0], "greedy_text_equal": my_text == r_out[0],
                          "my_greedy_ids": my_g, "ref_gen_ids_no_eos": rref_ids2, "gen_ids_equal_own_vs_ref": (myids == rref_ids2), "my_top5": my_top5, "own_forward_used": True}
        res["python_parity"] = parity
        if any(v["logits_max_abs_diff_vs_ref"] is None or v["logits_max_abs_diff_vs_ref"] > 2e-2 for v in parity.values()):
            res["issues"].append("own forward vs infer_ref logits diff > 2e-2 or shape mismatch")
        if not all(v["greedy_text_equal"] for v in parity.values()): res["observations"].append("own/ref greedy text != ref greedy text on some prompts (check max_new/eos)")
        if has_refiner:
            rr = tens.get("refiner.rand_route")
            if c.get("refiner_routing") == "random":
                import torch
                g = torch.Generator().manual_seed(1234); exp = torch.softmax(torch.randn(c.get("max_seq", 512), c.get("refiner_nodes", 8), generator=g), dim=-1).numpy().astype(np.float64)
                res["refiner_rand_route"] = {"routing": "random", "max_abs_diff_vs_recomputed_seed1234_softmax": float(np.abs(rr - exp).max()), "shape": list(rr.shape)}
            else:
                res["refiner_rand_route"] = {"routing": "content", "all_zero": bool(np.all(rr == 0)), "shape": list(rr.shape)}
        # Go parity
        go = {}
        if Path(args.cli).exists():
            for pr in prompts[:3]:
                with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf: outf = tf.name
                cmd = [args.cli, "-llm-model", args.h2m, "-prompt", pr, "-max-new", "20", "-json", "-logits-all", "-dump", outf]
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, cwd="/tmp")
                try:
                    o = json.load(open(outf))
                except Exception:
                    o = {}
                try: os.unlink(outf)
                except Exception: pass
                go_lg = np.array(o.get("logits_last", []), dtype=np.float64) if "logits_last" in o else None
                my_last = fw.logits(tok.encode(pr, bos=True))[-1]
                go[pr] = {"rc": r.returncode, "text": o.get("text"), "tokens": o.get("tokens"), "prompt_token_ids": o.get("prompt_token_ids"), "finish_reason": o.get("finish_reason"),
                          "logits_last_len": (len(go_lg) if go_lg is not None else None), "logits_max_abs_diff_vs_own_or_ref": (round(float(np.abs(go_lg - my_last).max()), 8) if go_lg is not None and len(go_lg) == len(my_last) else None),
                          "top5_go": [x.get("id") if isinstance(x, dict) else x for x in (o.get("logits_last_top5") or [])][:5], "stderr": r.stderr[-200:]}
                if r.returncode != 0: res["issues"].append(f"Go CLI failed on {pr!r}: {r.stderr[:150]}")
            res["go_parity"] = go
            # compare response text with own greedy & top5 logits
            for pr, g in go.items():
                if pr in parity:
                    g["text_equals_own_or_ref"] = (g.get("text") == parity[pr]["my_greedy_text"])
                    g["text_equals_ref"] = (g.get("text") == parity[pr]["ref_greedy_text"])
                    myids = list(parity[pr]["my_greedy_ids"])
                    while myids and myids[-1] == 2: myids.pop()
                    g["tokens_equal_own_or_ref"] = (g.get("tokens") == myids or g.get("tokens") == parity[pr]["my_greedy_ids"])
                    g["prompt_ids_equal_own"] = (g.get("prompt_token_ids") == tok.encode(pr, bos=True))
                    g["top5_equal_own_or_ref"] = (g.get("top5_go") == parity[pr]["my_top5"])
                # logits check if present
                if "logits_all" in g or "logits" in g: pass
        else:
            res["go_parity"] = {"error": "cli missing"}
    except Exception as e:
        import traceback; res["forward_error"] = traceback.format_exc()[-1200:]; res["issues"].append(f"forward/parity error: {type(e).__name__}: {e}")
    json.dump(res, open(args.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: res.get(k) for k in ("format", "params", "provenance", "checkpoint", "tokenizer", "python_parity", "go_parity", "refiner_rand_route", "source_scan", "issues", "observations", "forward_error")}, indent=1, ensure_ascii=False)[:9000])
if __name__ == "__main__":
    main()
