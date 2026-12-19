#!/usr/bin/env python3
"""Hydrogen H1 model (PyTorch reference for training/export).

Four layers:
  L2 text encoder / pairing / router (small paired model)
  L1 vector memory (48 slots, keys + 4x8x8 visual cards, content retrieval)
  L3 context compression (fixed z) vs raw-context variant
  L4 hypercube execution (routed XOR-neighbour message passing, O(n*D))
  decoder: per-cell 8x8 patch MLP
"""
from __future__ import annotations
import math
import random
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GELU = F.gelu

SHAPE_NAMES = ["circle", "ring", "square", "triangle", "diamond", "star", "heart",
               "cross", "plus", "hexagon", "stripes", "checker", "dots"]
COLOR_NAMES = ["red", "blue", "green", "yellow", "purple", "orange", "cyan", "pink", "white", "black"]
PALETTE = {
    "red": (216, 52, 48), "blue": (40, 96, 208), "green": (46, 156, 82),
    "yellow": (244, 198, 48), "purple": (132, 70, 188), "orange": (236, 128, 42),
    "cyan": (38, 176, 196), "pink": (236, 118, 168), "white": (242, 242, 242),
    "black": (30, 30, 34),
}
DEFAULT_OBJ = (0.08, 0.08, 0.08)
DEFAULT_BG = (0.90, 0.90, 0.90)
N_SLOTS = 48
SHAPE_SLOT_BASE = 0
OBJCOLOR_SLOT_BASE = 16
BGCOLOR_SLOT_BASE = 32
D_KEY = 64
D_H = 48
Z_DIM = 256
D_MODEL = 128
N_LAYERS = 4
N_HEADS = 4
FFN = 256
RAW_DIM = 16 * D_MODEL + 8 * 256  # flatten(H) + 8 query weighted values = 4096
N_QUERIES = 8
TOPK = 2
PATCH = 8
T_STEPS = 4
INIT_HIDDEN = 96
DEC_HIDDEN = 96
MLP_HIDDEN = 96
ROUTE_TAU = 1.0
RET_TAU = 0.1
ROUTE_ENTROPY_LAMBDA = 0.02


def default_config(res=128, variant="full"):
    cells = res // PATCH
    D = int(round(math.log2(cells * cells)))
    assert (1 << D) == cells * cells
    # Sparse local wiring: only the low 2 column bits and low 2 row bits of the
    # hypercube are active (128: dims 0,1,4,5; 256: dims 0,1,5,6). This avoids
    # global half-image mixing that otherwise blends multi-object colours.
    local_dims = [0, 1, 4, 5] if cells == 16 else [0, 1, 5, 6]
    return {
        "model": "H1-MemHyper", "variant": variant, "res": res, "cells": cells, "patch": PATCH,
        "D": D, "d_model": D_MODEL, "n_layers": N_LAYERS, "n_heads": N_HEADS, "ffn": FFN, "max_tokens": 16,
        "d_key": D_KEY, "d_h": D_H, "z_dim": Z_DIM, "raw_dim": RAW_DIM, "n_slots": N_SLOTS,
        "n_queries": N_QUERIES, "topk": TOPK, "T": T_STEPS, "mlp_hidden": MLP_HIDDEN,
        "init_hidden": INIT_HIDDEN, "dec_hidden": DEC_HIDDEN, "patch": PATCH,
        "use_memory": variant != "no_mem", "use_compress": variant != "no_comp",
        "use_hypercube": variant != "mlp_only", "route_entropy_lambda": ROUTE_ENTROPY_LAMBDA,
        "ret_tau": RET_TAU, "route_tau": ROUTE_TAU, "local_dims": local_dims,
    }


def init_memory_values(res=128):
    """Canonical 8x8 memory cards: shape masks (slot 0..12) and color constants (16.., 32..)."""
    from PIL import Image, ImageDraw
    def mask8(shape):
        S = 64
        m = Image.new("L", (S, S), 0)
        d = ImageDraw.Draw(m)
        cx, cy, r = S / 2, S / 2, S * 0.27
        if shape == "circle":
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
        elif shape == "ring":
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
            d.ellipse([cx - 0.56 * r, cy - 0.56 * r, cx + 0.56 * r, cy + 0.56 * r], fill=0)
        elif shape == "square":
            d.rounded_rectangle([cx - r, cy - r, cx + r, cy + r], radius=0.16 * r, fill=255)
        elif shape == "triangle":
            d.polygon([(cx, cy - r), (cx - 0.88 * r, cy + 0.72 * r), (cx + 0.88 * r, cy + 0.72 * r)], fill=255)
        elif shape == "diamond":
            d.polygon([(cx, cy - r), (cx + 0.82 * r, cy), (cx, cy + r), (cx - 0.82 * r, cy)], fill=255)
        elif shape == "star":
            pts = []
            for k in range(10):
                ang = -math.pi / 2 + k * math.pi / 5
                rad = r if k % 2 == 0 else r * 0.45
                pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
            d.polygon(pts, fill=255)
        elif shape == "heart":
            pts = []
            for k in range(64):
                t = 2 * math.pi * k / 64
                x = 16 * math.sin(t) ** 3
                y = -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))
                pts.append((cx + x / 17.0 * r, cy + (y + 2.0) / 17.0 * r))
            d.polygon(pts, fill=255)
        elif shape == "cross":
            for sign in (-1, 1):
                w = 0.26 * r; L = 0.95 * r
                dx, dy = math.cos(math.pi / 4) * L, math.sin(math.pi / 4) * L * sign
                nx, ny = -math.sin(math.pi / 4) * w * sign, math.cos(math.pi / 4) * w
                d.polygon([(cx - dx - nx, cy - dy - ny), (cx - dx + nx, cy - dy + ny),
                           (cx + dx + nx, cy + dy + ny), (cx + dx - nx, cy + dy - ny)], fill=255)
        elif shape == "plus":
            w = 0.29 * r; L = 0.92 * r
            d.rectangle([cx - L, cy - w, cx + L, cy + w], fill=255)
            d.rectangle([cx - w, cy - L, cx + w, cy + L], fill=255)
        elif shape == "hexagon":
            d.polygon([(cx + r * math.cos(math.pi / 6 + k * math.pi / 3), cy + r * math.sin(math.pi / 6 + k * math.pi / 3)) for k in range(6)], fill=255)
        elif shape == "stripes":
            d.rounded_rectangle([cx - r, cy - r, cx + r, cy + r], radius=0.16 * r, fill=255)
        elif shape == "checker":
            d.rounded_rectangle([cx - r, cy - r, cx + r, cy + r], radius=0.16 * r, fill=255)
        elif shape == "dots":
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
        return np.asarray(m.resize((8, 8), Image.BILINEAR), dtype=np.float32) / 255.0

    vals = np.zeros((N_SLOTS, 4, 8, 8), dtype=np.float32)
    for i, sh in enumerate(SHAPE_NAMES):
        vals[i, 0] = mask8(sh)
        vals[i, 1:] = 0.5
    for i, c in enumerate(COLOR_NAMES):
        rgb = np.array(PALETTE[c], dtype=np.float32) / 255.0
        vals[OBJCOLOR_SLOT_BASE + i, 0] = 1.0
        vals[OBJCOLOR_SLOT_BASE + i, 1:4] = rgb[:, None, None]
        vals[BGCOLOR_SLOT_BASE + i, 0] = 1.0
        vals[BGCOLOR_SLOT_BASE + i, 1:4] = rgb[:, None, None]
    return vals


def coord_features(cells):
    """[n,8]: x,y,xy,x2-y2,sin(pi x),cos(pi x),sin(pi y),cos(pi y) in [-1,1]."""
    ys, xs = torch.meshgrid(torch.linspace(-1 + 1 / cells, 1 - 1 / cells, cells),
                            torch.linspace(-1 + 1 / cells, 1 - 1 / cells, cells), indexing="ij")
    x = xs.reshape(-1); y = ys.reshape(-1)
    return torch.stack([x, y, x * y, x * x - y * y,
                        torch.sin(math.pi * x), torch.cos(math.pi * x),
                        torch.sin(math.pi * y), torch.cos(math.pi * y)], dim=-1)


def ln(x, w, b, eps=1e-5):
    mu = x.mean(dim=-1, keepdim=True)
    var = ((x - mu) ** 2).mean(dim=-1, keepdim=True)
    return (x - mu) / torch.sqrt(var + eps) * w + b


def linear(x, w, b=None):
    return F.linear(x, w, b)


class H1Model(nn.Module):
    def __init__(self, cfg: Dict, vocab_size: int):
        super().__init__()
        self.cfg = cfg
        d = cfg["d_model"]; K = cfg["n_slots"]; self.T = cfg["T"]; self.D = cfg["D"]
        self.cells = cfg["cells"]; self.n_cells = self.cells * self.cells
        self.use_memory = cfg["use_memory"]; self.use_compress = cfg["use_compress"]
        self.use_hypercube = cfg["use_hypercube"]
        self.ctx_dim = cfg["z_dim"] if self.use_compress else cfg["raw_dim"]
        # text encoder
        self.emb = nn.Embedding(vocab_size, d)
        self.pos = nn.Parameter(torch.randn(cfg["max_tokens"], d) * 0.02)
        self.qkv = nn.ModuleList([nn.Linear(d, 3 * d) for _ in range(cfg["n_layers"])])
        self.proj = nn.ModuleList([nn.Linear(d, d) for _ in range(cfg["n_layers"])])
        self.fc1 = nn.ModuleList([nn.Linear(d, cfg["ffn"]) for _ in range(cfg["n_layers"])])
        self.fc2 = nn.ModuleList([nn.Linear(cfg["ffn"], d) for _ in range(cfg["n_layers"])])
        self.ln1w = nn.ParameterList([nn.Parameter(torch.ones(d)) for _ in range(cfg["n_layers"])])
        self.ln1b = nn.ParameterList([nn.Parameter(torch.zeros(d)) for _ in range(cfg["n_layers"])])
        self.ln2w = nn.ParameterList([nn.Parameter(torch.ones(d)) for _ in range(cfg["n_layers"])])
        self.ln2b = nn.ParameterList([nn.Parameter(torch.zeros(d)) for _ in range(cfg["n_layers"])])
        self.ln_f_w = nn.Parameter(torch.ones(d)); self.ln_f_b = nn.Parameter(torch.zeros(d))
        self.pool_query = nn.Parameter(torch.randn(d) * 0.02)
        self.q_proj = nn.Linear(d, D_KEY)
        self.pair_obj = nn.Linear(d, 2)
        self.pair_bg = nn.Linear(d, 2)
        self.layout_head = nn.Linear(d, 5)
        # memory
        self.mem_keys = nn.Parameter(torch.randn(K, D_KEY) * 0.08)
        mem_init = init_memory_values()
        self.mem_values = nn.Parameter(torch.from_numpy(mem_init))
        # compression
        if self.use_compress:
            self.compress_fc1 = nn.Linear(cfg["raw_dim"], 256)
            self.compress_fc2 = nn.Linear(256, cfg["z_dim"])
        # conditioning
        self.init_ctx = nn.Linear(self.ctx_dim, D_H)
        self.init_c = nn.Linear(d, D_H)
        self.init_fc1 = nn.Linear(11 + D_H + D_H + 8, cfg["init_hidden"])
        self.init_fc2 = nn.Linear(cfg["init_hidden"], D_H)
        self.route_fc1 = nn.Linear(self.ctx_dim, 128)
        self.route_fc2 = nn.Linear(128, self.T * 2 * self.D)
        self.film_fc1 = nn.Linear(self.ctx_dim, 128)
        self.film_fc2 = nn.Linear(128, self.T * 2 * D_H)
        # hypercube
        self.w_msg = nn.Linear(D_H, D_H, bias=False)
        self.hln_w = nn.Parameter(torch.ones(D_H)); self.hln_b = nn.Parameter(torch.zeros(D_H))
        self.h_fc1 = nn.Linear(D_H, cfg["mlp_hidden"]); self.h_fc2 = nn.Linear(cfg["mlp_hidden"], D_H)
        self.alpha = nn.Parameter(torch.tensor(0.3))
        # decoder
        self.dec_ctx = nn.Linear(self.ctx_dim, D_H)
        self.dec_c = nn.Linear(d, D_H)
        self.dec_fc1 = nn.Linear(D_H + 8 + D_H + D_H + 11, cfg["dec_hidden"])
        self.dec_fc2 = nn.Linear(cfg["dec_hidden"], cfg["dec_hidden"])
        self.dec_fc3 = nn.Linear(cfg["dec_hidden"], PATCH * PATCH * 3)
        self._coords = coord_features(self.cells)
        self._xor_idx = [torch.arange(self.n_cells) ^ (1 << e) for e in range(self.D)]
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.04)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.emb.weight, 0.0, 0.04)
        nn.init.normal_(self.pool_query, 0.0, 0.04)
        nn.init.normal_(self.route_fc2.weight, 0.0, 0.05)
        nn.init.normal_(self.film_fc2.weight, 0.0, 0.02)
        nn.init.normal_(self.route_fc1.weight, 0.0, 0.04)
        nn.init.normal_(self.film_fc1.weight, 0.0, 0.04)
        # zero-init residual output of hypercube MLP
        nn.init.zeros_(self.h_fc2.weight); nn.init.zeros_(self.h_fc2.bias)

    # ---------------- text / pairing / retrieval ----------------
    def encode_text(self, token_ids):
        B, L = token_ids.shape
        d = self.cfg["d_model"]; H = self.cfg["n_heads"]; hd = d // H
        x = self.emb(token_ids) + self.pos[:L][None]
        pad = (token_ids == 0)
        attn_mask = pad[:, None, None, :]  # [B,1,1,L]
        for i in range(self.cfg["n_layers"]):
            h = ln(x, self.ln1w[i], self.ln1b[i])
            qkv = self.qkv[i](h).view(B, L, 3, H, hd)
            q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
            q = q.transpose(1, 2); k = k.transpose(1, 2); v = v.transpose(1, 2)  # [B,H,L,hd]
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
            scores = scores.masked_fill(attn_mask, -1e9)
            p = torch.softmax(scores, dim=-1)
            o = (p @ v).transpose(1, 2).reshape(B, L, d)
            x = x + self.proj[i](o)
            h = ln(x, self.ln2w[i], self.ln2b[i])
            x = x + self.fc2[i](GELU(self.fc1[i](h)))
        Hh = ln(x, self.ln_f_w, self.ln_f_b)
        sc = (Hh @ self.pool_query) / math.sqrt(d)
        sc = sc.masked_fill(pad, -1e9)
        pw = torch.softmax(sc, dim=-1)
        c = (pw[..., None] * Hh).sum(dim=1)
        return Hh, c

    def retrieval(self, Hq, kind):
        """Hq [B,Q,d]; returns dict with q, cos, top_idx, top_w, wv, evidence, logits, mask info."""
        B, Q, _ = Hq.shape
        q = self.q_proj(Hq)  # [B,Q,64]
        qn = F.normalize(q, dim=-1, eps=1e-8)
        kn = F.normalize(self.mem_keys, dim=-1, eps=1e-8)
        cos = torch.einsum("bqd,kd->bqk", qn, kn)  # [B,Q,K]
        logits = cos / self.cfg["ret_tau"]
        top_cos, top_idx = torch.topk(logits, k=TOPK, dim=-1)  # [B,Q,2]
        top_w = torch.softmax(top_cos, dim=-1)
        vals = self.mem_values[top_idx]  # [B,Q,2,4,8,8]
        wv = (vals * top_w[..., None, None, None]).sum(dim=2)  # [B,Q,4,8,8]
        evidence = wv.reshape(B, Q, -1)  # [B,Q,256]
        return {"q": q, "cos": cos, "logits": logits, "top_idx": top_idx, "top_w": top_w, "wv": wv, "evidence": evidence}

    def build_canvas(self, wv, kind, obj_sel, bg_sel, layout=0):
        """wv [B,8,4,8,8]; kind [B,8] 0 shape 1 color -1 pad; obj_sel/bg_sel [B,8] hard assignments."""
        B = wv.shape[0]
        dev = wv.device
        out = []
        for b in range(B):
            mask_sum = [torch.zeros(8, 8, device=dev), torch.zeros(8, 8, device=dev)]
            col_sum = [[], [], []]  # obj0, obj1, bg
            for qi in range(N_QUERIES):
                k = int(kind[b, qi].item())
                if k < 0:
                    continue
                if k == 0:
                    oi = int(obj_sel[b, qi].item())
                    mask_sum[oi] = mask_sum[oi] + wv[b, qi, 0]
                else:
                    if bool(bg_sel[b, qi].item()):
                        col_sum[2].append(wv[b, qi, 1:4])
                    else:
                        oi = int(obj_sel[b, qi].item())
                        col_sum[oi].append(wv[b, qi, 1:4])
            def avg_or(lst, default):
                if not lst:
                    return torch.full((3, 8, 8), default, device=dev)
                return torch.stack(lst, 0).mean(0)
            obj0 = avg_or(col_sum[0], DEFAULT_OBJ[0])
            obj1 = avg_or(col_sum[1], DEFAULT_OBJ[0])
            bgc = avg_or(col_sum[2], DEFAULT_BG[0])
            m0 = mask_sum[0].clamp(0, 1)
            m1 = mask_sum[1].clamp(0, 1)
            # Layout-aware placement on the 8x8 memory canvas:
            # 0 center, 1 left, 2 right, 3 pair (obj0 left, obj1 right), 4 count-two (dup obj0 left+right).
            def shift(m, dx):
                out = torch.zeros_like(m)
                if dx == 0:
                    return m
                if dx > 0:
                    out[:, dx:] = m[:, : 8 - dx]
                else:
                    out[:, : 8 + dx] = m[:, -dx:]
                return out
            if layout == 1:
                m0 = shift(m0, -1)
            elif layout == 2:
                m0 = shift(m0, 2)
            elif layout == 3:
                m0 = shift(m0, -1); m1 = shift(m1, 2)
            elif layout == 4:
                m0 = (shift(m0, -1) + shift(m0, 2)).clamp(0, 1); m1 = torch.zeros_like(m1)
            # premultiplied object layers: object RGB only where its mask is present
            # (prevents red/blue blending on multi-object / colored-background prompts)
            obj0 = obj0 * m0[None]
            obj1 = obj1 * m1[None]
            canvas = torch.cat([obj0, m0[None], obj1, m1[None], bgc], dim=0)  # [11,8,8]
            out.append(canvas)
        return torch.stack(out, 0)

    def default_canvas(self, B, dev):
        c = torch.zeros(B, 11, 8, 8, device=dev)
        c[:, 0:3] = DEFAULT_OBJ[0]; c[:, 4:7] = DEFAULT_OBJ[0]; c[:, 8:11] = DEFAULT_BG[0]
        return c

    def circular_route(self, q, r):
        """q,r [B,T,D] -> effective [B,T,D] = sum_{d+s=e mod D} q_d r_s."""
        B, T, D = q.shape
        eff = torch.zeros_like(q)
        for d in range(D):
            for s in range(D):
                eff[..., (d + s) % D] = eff[..., (d + s) % D] + q[..., d] * r[..., s]
        return eff

    def forward(self, batch, pairing_override=None, ablate=None):
        """batch: token_ids [B,L], content_pos [B,8], content_mask [B,8], query_kind [B,8],
        target_slot [B,8], target_obj [B,8], target_is_bg [B,8], images [B,3,N,N] (optional)."""
        cfg = self.cfg; B = batch["token_ids"].shape[0]; dev = batch["token_ids"].device
        token_ids = batch["token_ids"]
        H, c = self.encode_text(token_ids)
        pos = batch["content_pos"].clamp(min=0)
        Hq = torch.gather(H, 1, pos[..., None].expand(B, N_QUERIES, cfg["d_model"]))
        qmask = batch["content_mask"].bool()
        kind = batch["query_kind"].clone()
        kind[~qmask] = -1
        pair_obj_logits = self.pair_obj(Hq)  # [B,8,2]
        pair_bg_logits = self.pair_bg(Hq)    # [B,8,2]
        layout_logits = self.layout_head(c)  # [B,5]
        layout = int(layout_logits.argmax(-1)[0].item()) if not self.training else None
        layout_pred = layout_logits.argmax(-1)
        if self.training and "layout" in batch and pairing_override is None and ablate is None:
            layout_use = batch["layout"]
        else:
            layout_use = layout_pred
        obj_sel = pair_obj_logits.argmax(-1)
        bg_sel = pair_bg_logits.argmax(-1)
        # For padding tokens: obj_sel 0; not used.
        ret = None
        canvas = None
        evidence = torch.zeros(B, N_QUERIES, 256, device=dev)
        if self.use_memory:
            ret = self.retrieval(Hq, kind)
            evidence = ret["evidence"]
            if pairing_override is not None:
                obj_sel, bg_sel = pairing_override
            elif ablate == "no_pair":
                obj_sel = torch.zeros_like(obj_sel); bg_sel = torch.zeros_like(bg_sel)
            elif ablate == "shuffled_pair":
                # deterministic rotation of pairing assignments among content queries
                shift = 1
                obj_sel = torch.roll(obj_sel, shifts=shift, dims=1)
                bg_sel = torch.roll(bg_sel, shifts=shift, dims=1)
            elif ablate == "fixed_pair":
                # fixed positional rule: shapes in order -> obj0,obj1; colors in order -> obj0,obj1; never bg
                for b in range(B):
                    sh = 0; co = 0
                    for qi in range(N_QUERIES):
                        k = int(kind[b, qi].item())
                        if k == 0:
                            obj_sel[b, qi] = 0 if sh == 0 else 1; sh += 1
                        elif k == 1:
                            obj_sel[b, qi] = 0 if co == 0 else 1; co += 1
                            bg_sel[b, qi] = 0
                ablate = "no_pair"  # marks bg never; canvas built with these assignments below
            # canvas assignments: teacher forcing in training when targets available
            if self.training and "target_obj" in batch and pairing_override is None and ablate is None:
                t_obj = batch["target_obj"]
                t_bg = batch["target_is_bg"]
                obj_c = torch.where(t_obj >= 0, t_obj, obj_sel)
                bg_c = torch.where(t_bg >= 0, t_bg, bg_sel)
            else:
                obj_c, bg_c = obj_sel, bg_sel
            layout_b = layout_use
            # build per-sample canvases with per-sample layout
            canv_list = []
            for b in range(B):
                wvb = ret["wv"][b:b+1]
                canv_list.append(self.build_canvas(wvb, kind[b:b+1], obj_c[b:b+1], bg_c[b:b+1], int(layout_b[b].item()))[0])
            canvas = torch.stack(canv_list, 0)
            # random retrieval ablation: replace top slots by pseudo-random slots, keep weights
            if ablate == "random_retrieval":
                g = torch.Generator(device="cpu"); g.manual_seed(12345)
                rnd = torch.randint(0, N_SLOTS, ret["top_idx"].shape, generator=g).to(dev)
                vals = self.mem_values[rnd]
                wv2 = (vals * ret["top_w"][..., None, None, None]).sum(2)
                evidence = wv2.reshape(B, N_QUERIES, -1)
                # rebuild canvas from random values using same assignments
                canv_list = []
                for b in range(B):
                    canv_list.append(self.build_canvas(wv2[b:b+1], kind[b:b+1], obj_c[b:b+1], bg_c[b:b+1], int(layout_b[b].item()))[0])
                canvas = torch.stack(canv_list, 0)
                ret = dict(ret); ret["top_idx"] = rnd
        else:
            canvas = self.default_canvas(B, dev)
        # raw context r = flatten(H padded positions zeroed) + evidence
        H_raw = H * (token_ids != 0).float()[..., None]
        raw = torch.cat([H_raw.reshape(B, -1), evidence.reshape(B, -1)], dim=1)  # [B,5120]
        if self.use_compress:
            ctx = self.compress_fc2(GELU(self.compress_fc1(raw)))
        else:
            ctx = raw
        if ablate == "broken_compress":
            ctx = torch.zeros_like(ctx)
        # no_memory ablation at inference on full model: zero memory evidence and canvas
        if ablate == "no_memory":
            canvas = self.default_canvas(B, dev)
            raw = torch.cat([H_raw.reshape(B, -1), torch.zeros(B, N_QUERIES * 256, device=dev)], dim=1)
            ctx = self.compress_fc2(GELU(self.compress_fc1(raw))) if self.use_compress else raw
        # conditioning
        ctx_init = self.init_ctx(ctx)   # [B,64]
        c_init = self.init_c(c)         # [B,64]
        ctx_dec = self.dec_ctx(ctx)     # [B,64]
        c_dec = self.dec_c(c)           # [B,64]
        cn = self._coords.to(dev)       # [n,8]
        # initial canvas upsampled to cell grid
        cu = F.interpolate(canvas, size=(self.cells, self.cells), mode="bilinear", align_corners=False)
        cu = cu.permute(0, 2, 3, 1).reshape(B, self.n_cells, 11)  # [B,n,11]
        z_b = ctx_init[:, None, :].expand(B, self.n_cells, D_H)
        c_b = c_init[:, None, :].expand(B, self.n_cells, D_H)
        coord_b = cn[None].expand(B, -1, -1)
        x0_in = torch.cat([cu, z_b, c_b, coord_b], dim=-1)  # [B,n,147]
        X = self.init_fc2(GELU(self.init_fc1(x0_in)))  # [B,n,64]
        # routing / film
        rout = self.route_fc2(GELU(self.route_fc1(ctx))).view(B, self.T, 2, self.D)
        qlog = rout[:, :, 0, :] / self.cfg["route_tau"]
        rlog = rout[:, :, 1, :] / self.cfg["route_tau"]
        local = self.cfg.get("local_dims") or ([0, 1, 4, 5] if self.cells == 16 else [0, 1, 5, 6])
        vertical = [4, 5] if self.cells == 16 else [5, 6]
        qmask = torch.zeros(B, self.D, dtype=torch.bool, device=ctx.device)
        rmask = torch.zeros(B, self.D, dtype=torch.bool, device=ctx.device)
        for b in range(B):
            if int(layout_use[b].item()) in (3, 4):
                qmask[b, vertical] = True
                rmask[b, 0] = True
            else:
                qmask[b, local] = True
                rmask[b, local] = True
        qlog = qlog.masked_fill(~qmask[:, None, :], -1e9)
        rlog = rlog.masked_fill(~rmask[:, None, :], -1e9)
        qw = torch.softmax(qlog, dim=-1)
        rw = torch.softmax(rlog, dim=-1)
        eff = self.circular_route(qw, rw)  # [B,T,D]
        film = self.film_fc2(GELU(self.film_fc1(ctx))).view(B, self.T, 2, D_H)
        gamma = film[:, :, 0, :]
        beta = film[:, :, 1, :]
        # execution (no_exec skips the whole execution layer: decode X0 directly)
        if ablate != "no_exec":
            for t in range(self.T):
                if self.use_hypercube:
                    agg = torch.zeros_like(X)
                    for e in range(self.D):
                        agg = agg + eff[:, t, e][:, None, None] * X[:, self._xor_idx[e]]
                    m = self.w_msg(agg)
                else:
                    m = torch.zeros_like(X)
                h = ln(X + m, self.hln_w, self.hln_b)
                h = h * (1.0 + gamma[:, t][:, None, :]) + beta[:, t][:, None, :]
                X = X + self.alpha * self.h_fc2(GELU(self.h_fc1(h)))
        # decode
        # decoder gets a local memory-canvas skip (11 channels) so that multi-object
        # colours are read from the local canvas rather than only from global context.
        dec_in = torch.cat([X, coord_b, c_dec[:, None, :].expand(B, self.n_cells, D_H),
                            ctx_dec[:, None, :].expand(B, self.n_cells, D_H), cu], dim=-1)
        pat = torch.sigmoid(self.dec_fc3(GELU(self.dec_fc2(GELU(self.dec_fc1(dec_in))))))
        pat = pat.view(B, self.cells, self.cells, PATCH, PATCH, 3)
        img = pat.permute(0, 5, 1, 3, 2, 4).reshape(B, 3, self.cells * PATCH, self.cells * PATCH)
        return {"image": img, "H": H, "c": c, "raw": raw, "ctx": ctx, "canvas": canvas,
                "ret": ret, "pair_obj_logits": pair_obj_logits, "pair_bg_logits": pair_bg_logits,
                "layout_logits": layout_logits, "layout": layout_logits.argmax(-1),
                "obj_sel": obj_sel, "bg_sel": bg_sel, "q": qw, "r": rw, "eff": eff,
                "kind": kind, "qmask": qmask, "x0_norm": X.pow(2).mean().sqrt().detach()}


def make_batch(samples, device="cpu"):
    """Collate list of dataset items (dicts) into model batch."""
    B = len(samples)
    tok = torch.zeros(B, 16, dtype=torch.long)
    cpos = torch.zeros(B, N_QUERIES, dtype=torch.long)
    cmask = torch.zeros(B, N_QUERIES, dtype=torch.bool)
    qkind = torch.full((B, N_QUERIES), -1, dtype=torch.long)
    tslot = torch.full((B, N_QUERIES), -1, dtype=torch.long)
    tobj = torch.full((B, N_QUERIES), -1, dtype=torch.long)
    tbg = torch.full((B, N_QUERIES), -1, dtype=torch.long)
    imgs = []
    layouts = []
    for b, s in enumerate(samples):
        ids = s["token_ids"][:16]
        tok[b, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        for qi, t in enumerate(s["token_targets"][:N_QUERIES]):
            cpos[b, qi] = t["index"]; cmask[b, qi] = True
            qkind[b, qi] = 0 if t["kind"] == "shape" else 1
            tslot[b, qi] = t["slot"]
            if t["kind"] == "shape":
                tobj[b, qi] = t["obj_slot"]; tbg[b, qi] = -1
            else:
                if t["role"] == "bgcolor":
                    tobj[b, qi] = -1; tbg[b, qi] = 1
                else:
                    tobj[b, qi] = t["obj_slot"]; tbg[b, qi] = 0
        if "image" in s:
            imgs.append(s["image"])
        layouts.append(int(s.get("layout", 0)))
    batch = {"token_ids": tok, "content_pos": cpos, "content_mask": cmask, "query_kind": qkind,
             "target_slot": tslot, "target_obj": tobj, "target_is_bg": tbg,
             "layout": torch.tensor(layouts, dtype=torch.long)}
    if imgs:
        batch["images"] = torch.stack(imgs, 0)
    return batch
