#!/usr/bin/env python3
"""Independent Python reference for Hydrogen H1 inference.

Written from DESIGN_H1.md + exported manifest/config + the Go/PyTorch spec (model.py, forward.go).
Does NOT import or call lead's model/train/infer code. Numeric core: numpy float64 + scipy erf.

semantics="go"    : mirrors the delivered Go shell (delivered reference), incl. SplitMix64
                    deterministic ablations (random_routing/fixed_routing/sparse/random_retrieval/
                    permute_memory), random_retrieval weight recomputation, Q-length shuffled_pair,
                    and zero-padded unused query evidence (configurable via pad_evidence).
semantics="model" : mirrors model.py training forward (padded queries use H[0] evidence;
                    random_retrieval keeps top_w; shuffled_pair rolls 8 slots).
"""
from __future__ import annotations
import math
import numpy as np
from scipy.special import erf

DEFAULT_OBJ = 0.08
DEFAULT_BG = 0.90
MASK64 = (1 << 64) - 1

class SplitMix:
    def __init__(self, seed):
        self.s = int(seed) & MASK64
    def next(self):
        self.s = (self.s + 0x9e3779b97f4a7c15) & MASK64
        z = self.s
        z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & MASK64
        return (z ^ (z >> 31)) & MASK64
    def f64(self):
        return (self.next() >> 11) / float(1 << 53)

def gelu(x):
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))

def softmax(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def linear(x, W, b=None):
    y = x @ W.T
    if b is not None:
        y = y + b
    return y

def layernorm(x, w, b, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b

def bilinear_upsample(x, out_h, out_w):
    C, ih, iw = x.shape
    if ih == out_h and iw == out_w:
        return x.copy()
    def src_idx(o, i, out):
        s = (i + 0.5) * (o / out) - 0.5
        return 0.0 if s < 0 else s
    ys = [src_idx(ih, j, out_h) for j in range(out_h)]
    xs = [src_idx(iw, i, out_w) for i in range(out_w)]
    y0 = np.floor(ys).astype(int); y1 = np.minimum(y0 + 1, ih - 1); wy = np.array(ys) - y0
    x0 = np.floor(xs).astype(int); x1 = np.minimum(x0 + 1, iw - 1); wx = np.array(xs) - x0
    out = np.zeros((C, out_h, out_w), dtype=x.dtype)
    for j in range(out_h):
        for i in range(out_w):
            v00 = x[:, y0[j], x0[i]]; v01 = x[:, y0[j], x1[i]]
            v10 = x[:, y1[j], x0[i]]; v11 = x[:, y1[j], x1[i]]
            out[:, j, i] = (1 - wy[j]) * ((1 - wx[i]) * v00 + wx[i] * v01) + wy[j] * ((1 - wx[i]) * v10 + wx[i] * v11)
    return out

def coord_features(cells):
    lin = np.linspace(-1 + 1.0 / cells, 1 - 1.0 / cells, cells)
    ys, xs = np.meshgrid(lin, lin, indexing="ij")
    x = xs.reshape(-1); y = ys.reshape(-1)
    return np.stack([x, y, x * y, x * x - y * y,
                     np.sin(math.pi * x), np.cos(math.pi * x),
                     np.sin(math.pi * y), np.cos(math.pi * y)], axis=-1)

def go_topk(cos, k):
    """Insertion top-k descending exactly like Go forward.go (ties: earlier slot wins)."""
    best = []
    for s, c in enumerate(cos):
        if len(best) < k:
            best.append([s, c])
            a = len(best) - 1
            while a > 0 and best[a][1] > best[a - 1][1]:
                best[a], best[a - 1] = best[a - 1], best[a]; a -= 1
        elif c > best[k - 1][1]:
            best[k - 1] = [s, c]
            a = k - 1
            while a > 0 and best[a][1] > best[a - 1][1]:
                best[a], best[a - 1] = best[a - 1], best[a]; a -= 1
    return best

def go_top2(x):
    a = b = -1
    for i, v in enumerate(x):
        if a < 0 or v > x[a]:
            b = a; a = i
        elif b < 0 or v > x[b]:
            b = i
    return [i for i in (a, b) if i >= 0]

class Tokenizer:
    def __init__(self, vocab):
        self.tokens = vocab["tokens"]
        self.text_to_id = {t["text"]: i for i, t in enumerate(self.tokens)}
        self.max_tokens = int(vocab.get("max_tokens", 16))
        self.pad_id = self.text_to_id["<pad>"]
        self.unk_id = self.text_to_id["<unk>"]
        self.zh_keys = sorted([t["text"] for t in self.tokens if any("\u4e00" <= c <= "\u9fff" for c in t["text"])],
                              key=lambda s: (-len(s), s))
        self.en_keys = {t["text"] for t in self.tokens if t["text"].isascii() and t["text"].isalpha()}
        self.content_ids = {i for i, t in enumerate(self.tokens) if t["kind"] in ("shape", "color")}
        self.shape_ids = {i for i, t in enumerate(self.tokens) if t["kind"] == "shape"}
        self.id_kind = {i: (0 if t["kind"] == "shape" else 1) for i, t in enumerate(self.tokens) if t["kind"] in ("shape", "color")}

    def tokenize(self, text):
        s = "".join(chr(ord(c) - 0xFEE0) if 0xFF01 <= ord(c) <= 0xFF5E else (" " if ord(c) == 0x3000 else c) for c in text).lower()
        ids = []; i = 0; n = len(s)
        while i < n and len(ids) < self.max_tokens:
            ch = s[i]
            if ch.isascii() and ch.isalnum():
                j = i
                while j < n and s[j].isascii() and s[j].isalnum(): j += 1
                w = s[i:j]
                if w.isdigit(): ids.append(self.text_to_id.get(w, self.unk_id))
                elif w in self.en_keys: ids.append(self.text_to_id[w])
                elif w.endswith("es") and w[:-2] in self.en_keys: ids.append(self.text_to_id[w[:-2]])
                elif w.endswith("s") and w[:-1] in self.en_keys: ids.append(self.text_to_id[w[:-1]])
                else: ids.append(self.unk_id)
                i = j; continue
            matched = None
            for k in self.zh_keys:
                if s.startswith(k, i): matched = k; break
            if matched is not None:
                ids.append(self.text_to_id[matched]); i += len(matched); continue
            if ch.isspace() or not ch.isalnum(): i += 1; continue
            if "\u4e00" <= ch <= "\u9fff": ids.append(self.unk_id)
            i += 1
        return ids[:self.max_tokens]

    def validate_prompt(self, prompt):
        if not prompt.strip():
            return None, "empty prompt"
        ids = self.tokenize(prompt)
        n_content = sum(1 for i in ids if i in self.content_ids)
        has_shape = any(i in self.shape_ids for i in ids)
        if n_content == 0:
            return None, "no known content word in prompt"
        if not has_shape:
            return None, "no known shape word in prompt"
        return ids, None

class H1Ref:
    def __init__(self, params, cfg, vocab, dtype=np.float64):
        self.dt = dtype
        self.cfg = cfg
        self.tok = Tokenizer(vocab)
        self.p = {k: np.asarray(v, dtype=dtype) for k, v in params.items()}
        self.res = int(cfg["res"]); self.cells = int(cfg["cells"]); self.n_cells = self.cells * self.cells
        self.patch = int(cfg["patch"]); self.D = int(cfg["D"]); self.d = int(cfg["d_model"])
        self.H = int(cfg["n_heads"]); self.hd = self.d // self.H; self.T = int(cfg["T"])
        self.d_h = int(cfg["d_h"]); self.d_key = int(cfg.get("d_key", 64))
        self.mlp_hidden = int(cfg.get("mlp_hidden", 96)); self.init_hidden = int(cfg.get("init_hidden", 96))
        self.dec_hidden = int(cfg.get("dec_hidden", 64)); self.n_layers = int(cfg["n_layers"])
        self.fnn = int(cfg["ffn"]); self.maxT = int(cfg.get("max_tokens", 16))
        self.use_memory = bool(cfg.get("use_memory", True))
        self.use_compress = bool(cfg.get("use_compress", True))
        self.use_hypercube = bool(cfg.get("use_hypercube", True))
        self.z_dim = int(cfg.get("z_dim", 256)); self.raw_dim = int(cfg.get("raw_dim", self.maxT * self.d + 8 * 256))
        self.ctx_dim = self.z_dim if self.use_compress else self.raw_dim
        self.ret_tau = float(cfg.get("ret_tau", 0.1)); self.route_tau = float(cfg.get("route_tau", 1.0))
        self.NQ = int(cfg.get("n_queries", 8)); self.K = int(cfg.get("n_slots", 48)); self.topk = int(cfg.get("topk", 2))
        self.has_layout = "layout_head.weight" in self.p
        self.local_dims = cfg.get("local_dims") or ([0, 1, 4, 5] if self.cells == 16 else [0, 1, 5, 6])
        self.local_set = set(self.local_dims)
        self.vertical_dims = [4, 5] if self.cells == 16 else [5, 6]
        self.coords = coord_features(self.cells).astype(dtype)
        self.xor_idx = [np.arange(self.n_cells) ^ (1 << e) for e in range(self.D)]

    def _lin(self, x, name, bias=True):
        return linear(x, self.p[name + ".weight"], self.p.get(name + ".bias") if bias else None)

    def encode_text(self, ids):
        d = self.d; L = len(ids)
        x = self.p["emb.weight"][np.array(ids)] + self.p["pos"][:L]
        pad = np.array([t == 0 for t in ids])
        attn_mask = np.broadcast_to(pad[None, None, :], (self.H, L, L))
        for i in range(self.n_layers):
            h = layernorm(x, self.p[f"ln1w.{i}"], self.p[f"ln1b.{i}"])
            qkv = self._lin(h, f"qkv.{i}").reshape(L, 3, self.H, self.hd)
            q = qkv[:, 0].transpose(1, 0, 2); k = qkv[:, 1].transpose(1, 0, 2); v = qkv[:, 2].transpose(1, 0, 2)
            scores = np.einsum("hld,hmd->hlm", q, k) / math.sqrt(self.hd)
            scores = np.where(attn_mask, -1e9, scores)
            p = softmax(scores, axis=-1)
            o = np.einsum("hlm,hmd->hld", p, v).transpose(1, 0, 2).reshape(L, d)
            x = x + self._lin(o, f"proj.{i}")
            h = layernorm(x, self.p[f"ln2w.{i}"], self.p[f"ln2b.{i}"])
            x = x + self._lin(gelu(self._lin(h, f"fc1.{i}")), f"fc2.{i}")
        Hh = layernorm(x, self.p["ln_f_w"], self.p["ln_f_b"])
        sc = (Hh @ self.p["pool_query"]) / math.sqrt(d)
        sc = np.where(pad, -1e9, sc)
        pw = softmax(sc, axis=-1)
        c = (pw[:, None] * Hh).sum(axis=0)
        return Hh, c, pad

    def _retrieve(self, Hq, keys, vals, ablate, seed, Q):
        q = self._lin(Hq, "q_proj")
        qn = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
        kn = keys / np.maximum(np.linalg.norm(keys, axis=-1, keepdims=True), 1e-8)
        cos_all = qn @ kn.T
        NQq = Hq.shape[0]
        sinks = [{"slot": [], "cos": [], "weight": []} for _ in range(NQq)]
        evidence = np.zeros((NQq, 256), dtype=self.dt)
        wv_all = np.zeros((NQq, 4, 8, 8), dtype=self.dt)
        k = self.topk
        for qi in range(NQq):
            cos = cos_all[qi]
            best = go_topk(cos, k)
            if ablate == "random_retrieval":
                rng = SplitMix(seed ^ 0xA11CE ^ (qi * 131 + 7))
                for j in range(k):
                    ns = int(rng.next() % self.K)
                    best[j] = [ns, float(cos[ns])]
            lgs = [best[j][1] / self.ret_tau for j in range(k)]
            w = softmax(np.array(lgs, dtype=np.float64), axis=-1)
            wv = np.zeros((4, 8, 8), dtype=self.dt)
            for j in range(k):
                wv = wv + (w[j] * vals[best[j][0]].reshape(4, 8, 8))
            wv_all[qi] = wv
            evidence[qi] = wv.reshape(-1)
            sinks[qi] = {"slot": [b[0] for b in best], "cos": [float(b[1]) for b in best], "weight": [float(x) for x in w]}
        return {"q": q, "cos": cos_all, "evidence": evidence, "wv": wv_all, "sinks": sinks}

    def build_canvas(self, wv, kind, obj_sel, bg_sel, layout=0):
        mask_sum = [np.zeros((8, 8), dtype=self.dt), np.zeros((8, 8), dtype=self.dt)]
        col_sum = [[], [], []]
        for qi in range(len(kind)):
            k = int(kind[qi])
            if k < 0: continue
            if k == 0:
                oi = int(obj_sel[qi]); mask_sum[oi] = mask_sum[oi] + wv[qi, 0]
            else:
                if bool(bg_sel[qi]): col_sum[2].append(wv[qi, 1:4])
                else: col_sum[int(obj_sel[qi])].append(wv[qi, 1:4])
        def avg_or(lst, default):
            if not lst: return np.full((3, 8, 8), default, dtype=self.dt)
            return np.stack(lst, 0).mean(0)
        obj0 = avg_or(col_sum[0], DEFAULT_OBJ); obj1 = avg_or(col_sum[1], DEFAULT_OBJ); bgc = avg_or(col_sum[2], DEFAULT_BG)
        # Layout-aware placement (layout: 0 center, 1 left, 2 right, 3 pair, 4 count-two).
        # Go mirror: shift the raw mask sums, then clamp when writing canvas, then premultiply
        # object RGB by the (clamped, shifted) mask; obj RGB is 0 outside the mask.
        def shift(m, dx):
            out = np.zeros_like(m)
            if dx == 0: return m
            if dx > 0: out[:, dx:] = m[:, : 8 - dx]
            else: out[:, : 8 + dx] = m[:, -dx:]
            return out
        m0 = mask_sum[0]; m1 = mask_sum[1]
        if layout == 1:
            m0 = shift(m0, -1)
        elif layout == 2:
            m0 = shift(m0, 2)
        elif layout == 3:
            m0 = shift(m0, -1); m1 = shift(m1, 2)
        elif layout == 4:
            m0 = shift(m0, -1) + shift(m0, 2); m1 = np.zeros_like(m1)
        m0 = np.clip(m0, 0, 1); m1 = np.clip(m1, 0, 1)
        obj0 = obj0 * m0[None]; obj1 = obj1 * m1[None]
        return np.concatenate([obj0, m0[None], obj1, m1[None], bgc], axis=0)

    def default_canvas(self):
        c = np.zeros((11, 8, 8), dtype=self.dt)
        c[0:3] = DEFAULT_OBJ; c[4:7] = DEFAULT_OBJ; c[8:11] = DEFAULT_BG
        return c

    def circular_route(self, qw, rw):
        eff = np.zeros_like(qw)
        for d in range(self.D):
            for s in range(self.D):
                eff[:, (d + s) % self.D] += qw[:, d] * rw[:, s]
        return eff

    def forward(self, prompt, ablate=None, random_slots=None, pairing_override=None, token_ids=None,
                seed=0, semantics="go", pad_evidence=None, pair_mode=None, exec_mode="sync"):
        if ablate in (None, "", "none"): ablate = None
        dt = self.dt
        if semantics == "model":
            if pad_evidence is None: pad_evidence = "model"
            if pair_mode is None: pair_mode = "model"
        else:
            if pad_evidence is None: pad_evidence = "zero"
            if pair_mode is None: pair_mode = "go"
        ids = self.tok.tokenize(prompt) if token_ids is None else list(token_ids)
        content_pos = [i for i, tid in enumerate(ids) if tid in self.tok.content_ids][:self.NQ]
        Q = len(content_pos)
        cpos = np.array(content_pos + [0] * (self.NQ - Q), dtype=int)
        kind_all = np.full(self.NQ, -1, dtype=int)
        for qi, pos in enumerate(content_pos): kind_all[qi] = self.tok.id_kind[ids[pos]]
        ids_pad = (ids + [0] * self.maxT)[:self.maxT]
        H, c, pad = self.encode_text(ids_pad)
        layout_logits = self._lin(c, "layout_head") if self.has_layout else None
        layout = int(layout_logits.argmax()) if self.has_layout else 0
        full_pad = (pad_evidence == "model")
        nq_eval = self.NQ if full_pad else Q
        cpos_eval = cpos if full_pad else cpos[:Q]
        Hq = H[cpos_eval]
        pair_obj_logits = self._lin(Hq, "pair_obj"); pair_bg_logits = self._lin(Hq, "pair_bg")
        obj_sel = pair_obj_logits.argmax(-1).astype(int)
        bg_raw = (pair_bg_logits.argmax(-1) == 1)
        bg_sel = (bg_raw & (kind_all[:nq_eval] == 1)) if semantics == "go" else bg_raw
        ret = None; canvas = None
        evidence = np.zeros((self.NQ, 256), dtype=dt)
        use_mem = self.use_memory and ablate != "no_memory"
        if use_mem:
            keys = self.p["mem_keys"]; vals = self.p["mem_values"]
            if ablate == "permute_memory":
                perm = list(range(self.K))
                rng = SplitMix(seed ^ 0x5EED1234)
                for i in range(self.K - 1, 0, -1):
                    j = int(rng.next() % (i + 1))
                    perm[i], perm[j] = perm[j], perm[i]
                keys = keys[perm]; vals = vals[perm]
            ret = self._retrieve(Hq, keys, vals, (ablate if semantics == "go" else None), seed, Q)
            evidence = np.zeros((self.NQ, 256), dtype=dt)
            evidence[:nq_eval] = ret["evidence"]
            if ablate == "random_retrieval" and random_slots is not None and semantics == "model":
                # model.py semantics: replace top_idx only, keep original top_w (slots from torch RNG)
                rnd = np.asarray(random_slots, dtype=int)
                topw = np.array([s["weight"] for s in ret["sinks"]], dtype=dt)
                vals2 = self.p["mem_values"][rnd]
                wv2 = (vals2 * topw[:, :, None, None, None]).sum(axis=1)
                ret = dict(ret); ret["wv"] = wv2; ret["slots_override"] = rnd
                evidence[:] = wv2.reshape(wv2.shape[0], -1)
                for qi in range(len(ret["sinks"])):
                    ret["sinks"][qi] = {"slot": list(rnd[qi]), "cos": ret["sinks"][qi]["cos"], "weight": ret["sinks"][qi]["weight"]}
            # effective pairing
            if pairing_override is not None:
                obj_e, bg_e = pairing_override
            elif ablate == "no_pair":
                obj_e = np.zeros(nq_eval, dtype=int); bg_e = np.zeros(nq_eval, dtype=bool)
            elif ablate == "shuffled_pair":
                if pair_mode == "go":
                    if Q > 1:
                        obj_e = np.array([obj_sel[(i + 1) % Q] for i in range(Q)] + list(obj_sel[Q:]))
                        bg_e = np.array([bg_sel[(i + 1) % Q] for i in range(Q)] + list(bg_sel[Q:]))
                    else:
                        obj_e, bg_e = obj_sel.copy(), bg_sel.copy()
                else:
                    obj_e = np.roll(obj_sel, 1); bg_e = np.roll(bg_sel, 1)
            elif ablate == "fixed_pair":
                obj_e = obj_sel.copy(); bg_e = bg_sel.copy()
                sh = co = 0
                for qi in range(min(Q, nq_eval)):
                    k = int(kind_all[qi])
                    if k == 0:
                        obj_e[qi] = 0 if sh == 0 else 1; sh += 1; bg_e[qi] = False
                    elif k == 1:
                        obj_e[qi] = 0 if co == 0 else 1; co += 1; bg_e[qi] = False
            else:
                obj_e, bg_e = obj_sel, bg_sel
            wv_eff = ret["wv"]
            if full_pad:
                canvas = self.build_canvas(wv_eff, kind_all, obj_e, bg_e, layout)
            else:
                canvas = self.build_canvas(wv_eff, kind_all[:Q], obj_e, bg_e, layout)
        else:
            canvas = self.default_canvas()
        H_raw = H * (~pad).astype(dt)[:, None]
        raw = np.concatenate([H_raw.reshape(-1), evidence.reshape(-1)])
        ctx = self._lin(gelu(self._lin(raw, "compress_fc1")), "compress_fc2") if self.use_compress else raw
        if ablate == "broken_compress":
            ctx = np.zeros_like(ctx)
        if ablate == "no_memory":
            canvas = self.default_canvas()
            raw = np.concatenate([H_raw.reshape(-1), np.zeros(self.NQ * 256, dtype=dt)])
            ctx = self._lin(gelu(self._lin(raw, "compress_fc1")), "compress_fc2") if self.use_compress else raw
        ctx_init = self._lin(ctx, "init_ctx"); c_init = self._lin(c, "init_c")
        ctx_dec = self._lin(ctx, "dec_ctx"); c_dec = self._lin(c, "dec_c")
        cn = self.coords
        cu = bilinear_upsample(canvas, self.cells, self.cells).transpose(1, 2, 0).reshape(self.n_cells, 11)
        x0_in = np.concatenate([cu, np.broadcast_to(ctx_init, (self.n_cells, self.d_h)),
                                np.broadcast_to(c_init, (self.n_cells, self.d_h)), cn], axis=-1)
        X = self._lin(gelu(self._lin(x0_in, "init_fc1")), "init_fc2")
        rout = self._lin(gelu(self._lin(ctx, "route_fc1")), "route_fc2").reshape(self.T, 2, self.D)
        qw = np.zeros((self.T, self.D), dtype=dt); rw = np.zeros((self.T, self.D), dtype=dt)
        # v1.4 layout-conditioned wiring: pair/two layouts use vertical local dims + identity r;
        # other layouts use all local dims. random/fixed ablations use the full local set.
        if layout in (3, 4):
            qdims = self.vertical_dims; rdims = [0]
        else:
            qdims = self.local_dims; rdims = self.local_dims
        qset = set(qdims); rset = set(rdims)
        for t in range(self.T):
            if ablate == "random_routing":
                # final Go semantics: exponential random q/r over full D (debug only);
                # execution replaces message source by a random cell permutation.
                rng = SplitMix(seed ^ 0xBADF00D ^ (t * 7919 + 17))
                ql = np.empty(self.D); rl = np.empty(self.D)
                for d in range(self.D):
                    ql[d] = -math.log(rng.f64() + 1e-12)
                    rl[d] = -math.log(rng.f64() + 1e-12)
                qw[t] = softmax(ql, axis=-1); rw[t] = softmax(rl, axis=-1)
            elif ablate == "fixed_routing":
                # final Go semantics: global q=onehot(t mod D), r=onehot(0) over full D
                ql = np.full(self.D, -1e9); rl = np.full(self.D, -1e9)
                ql[t % self.D] = 0.0
                rl[0] = 0.0
                qw[t] = softmax(ql, axis=-1); rw[t] = softmax(rl, axis=-1)
            else:
                ql = rout[t, 0, :].astype(np.float64) / self.route_tau
                rl = rout[t, 1, :].astype(np.float64) / self.route_tau
                for d in range(self.D):
                    if d not in qset: ql[d] = -1e9
                    if d not in rset: rl[d] = -1e9
                qw[t] = softmax(ql, axis=-1); rw[t] = softmax(rl, axis=-1)
        eff = self.circular_route(qw, rw)
        if ablate == "sparse":
            for t in range(self.T):
                idx = go_top2(eff[t])
                nw = np.zeros(self.D, dtype=dt)
                s = float(sum(eff[t, j] for j in idx))
                if s == 0: s = 1.0
                for j in idx: nw[j] = eff[t, j] / s
                eff[t] = nw
        film = self._lin(gelu(self._lin(ctx, "film_fc1")), "film_fc2").reshape(self.T, 2, self.d_h)
        gamma = film[:, 0, :]; beta = film[:, 1, :]
        if ablate != "no_exec":
            if exec_mode == "async":
                # Simulates in-place sequential (Gauss-Seidel) cell update: reads neighbours
                # from the partially updated X (used only to diagnose Go forward.go behaviour).
                for t in range(self.T):
                    for i in range(self.n_cells):
                        if self.use_hypercube:
                            agg = np.zeros(self.d_h, dtype=dt)
                            for e in range(self.D):
                                agg = agg + eff[t, e] * X[self.xor_idx[e][i]]
                            m = linear(agg, self.p["w_msg.weight"])
                        else:
                            m = np.zeros(self.d_h, dtype=dt)
                        h = layernorm(X[i] + m, self.p["hln_w"], self.p["hln_b"])
                        h = h * (1.0 + gamma[t]) + beta[t]
                        X[i] = X[i] + self.p["alpha"] * self._lin(gelu(self._lin(h, "h_fc1")), "h_fc2")
            else:
                for t in range(self.T):
                    if self.use_hypercube:
                        if ablate == "random_routing":
                            # random cell-pairing permutation used as message source per step
                            perm = np.arange(self.n_cells)
                            rng = SplitMix(seed ^ 0xBADF00D ^ (t * 7919 + 17))
                            for i in range(self.n_cells - 1, 0, -1):
                                j = int(rng.next() % (i + 1))
                                perm[i], perm[j] = perm[j], perm[i]
                            agg = X[perm]
                        else:
                            agg = np.zeros_like(X)
                            for e in range(self.D):
                                agg = agg + eff[t, e] * X[self.xor_idx[e]]
                        m = linear(agg, self.p["w_msg.weight"])
                    else:
                        m = np.zeros_like(X)
                    h = layernorm(X + m, self.p["hln_w"], self.p["hln_b"])
                    h = h * (1.0 + gamma[t]) + beta[t]
                    X = X + self.p["alpha"] * self._lin(gelu(self._lin(h, "h_fc1")), "h_fc2")
        # v1.5: decoder also receives local memory-canvas skip (11 channels)
        dec_in = np.concatenate([X, cn, np.broadcast_to(c_dec, (self.n_cells, self.d_h)),
                                 np.broadcast_to(ctx_dec, (self.n_cells, self.d_h)), cu], axis=-1)
        pat = sigmoid(self._lin(gelu(self._lin(gelu(self._lin(dec_in, "dec_fc1")), "dec_fc2")), "dec_fc3"))
        pat = pat.reshape(self.cells, self.cells, self.patch, self.patch, 3)
        img = pat.transpose(4, 0, 2, 1, 3).reshape(3, self.res, self.res)
        out = {"image": img, "tokens": [self.tok.tokens[i]["text"] for i in ids], "token_ids": ids,
               "content_pos": content_pos, "kind": kind_all[:Q].tolist(), "Q": Q,
               "pair_obj_logits": pair_obj_logits, "pair_bg_logits": pair_bg_logits,
               "obj_sel": obj_sel, "bg_sel": bg_sel, "qw": qw, "rw": rw, "eff": eff,
               "canvas": canvas, "H": H, "c": c, "raw": raw, "ctx": ctx, "X": X,
               "layout": layout, "layout_logits": layout_logits}
        if ret is not None:
            out["ret"] = ret
        return out

    def canvas_sha256(self, canvas):
        import hashlib
        arr = np.ascontiguousarray(canvas.astype("<f4"))
        return hashlib.sha256(arr.tobytes()).hexdigest()
