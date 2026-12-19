#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Hydrogen H2 hypercube model (PyTorch reference; dev-machine only, not end-side).

H2 changes vs H1-MemHyper (see README):
  (a) fixed-address content memory: keys = learned content_keys + fixed address rows
      (addr_key), values = learned content_values + fixed address rows (addr_val).
      Address rows are non-learnable buffers and are NEVER permuted;
      `permute_memory` permutes only the learned payload across fixed addresses.
  (b) content/cell-conditioned hypercube routing: per-cell, per-step q/r logits are
      produced from compressed ctx + current cell state X + coord + layout embedding,
      masked to allowed dims, softmaxed; entropy band + batch/cell load-balance losses
      prevent one-hot collapse and prompt-independent routing. Effective weights are
      computed by circular convolution of q and r, then applied per destination cell.
  (c) same ablation surface as H1 (no_exec/no_mem/no_comp/no_pair/random_retrieval/...)
      plus permute_memory, sparse, random_routing, fixed_routing.
"""
from __future__ import annotations
import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GELU = F.gelu
SHAPE_NAMES = ['circle', 'ring', 'square', 'triangle', 'diamond', 'star', 'heart',
               'cross', 'plus', 'hexagon', 'stripes', 'checker', 'dots']
COLOR_NAMES = ['red', 'blue', 'green', 'yellow', 'purple', 'orange', 'cyan', 'pink', 'white', 'black']
PALETTE = {
    'red': (216, 52, 48), 'blue': (40, 96, 208), 'green': (46, 156, 82),
    'yellow': (244, 198, 48), 'purple': (132, 70, 188), 'orange': (236, 128, 42),
    'cyan': (38, 176, 196), 'pink': (236, 118, 168), 'white': (242, 242, 242),
    'black': (30, 30, 34),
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
RAW_DIM = 16 * D_MODEL + 8 * 256  # 4096
N_QUERIES = 8
TOPK = 2
PATCH = 8
T_STEPS = 4
INIT_HIDDEN = 96
DEC_HIDDEN = 96
MLP_HIDDEN = 96
ROUTE_TAU = 1.0
RET_TAU = 0.1


def default_config(res=128, variant='full'):
    cells = res // PATCH
    D = int(round(math.log2(cells * cells)))
    assert (1 << D) == cells * cells
    local_dims = [0, 1, 4, 5] if cells == 16 else [0, 1, 5, 6]
    vertical_dims = [4, 5] if cells == 16 else [5, 6]
    return {
        'model': 'H2-MemHyper', 'variant': variant, 'res': res, 'cells': cells, 'patch': PATCH,
        'D': D, 'd_model': D_MODEL, 'n_layers': N_LAYERS, 'n_heads': N_HEADS, 'ffn': FFN,
        'max_tokens': 16, 'd_key': D_KEY, 'd_h': D_H, 'z_dim': Z_DIM, 'raw_dim': RAW_DIM,
        'n_slots': N_SLOTS, 'n_queries': N_QUERIES, 'topk': TOPK, 'T': T_STEPS,
        'mlp_hidden': MLP_HIDDEN, 'init_hidden': INIT_HIDDEN, 'dec_hidden': DEC_HIDDEN,
        'use_memory': variant != 'no_mem', 'use_compress': variant != 'no_comp',
        'use_hypercube': variant != 'mlp_only',
        'ret_tau': RET_TAU, 'route_tau': ROUTE_TAU,
        'local_dims': local_dims, 'vertical_dims': vertical_dims,
        # fixed-address content memory
        'mem_addr_key_scale': 0.08, 'mem_addr_val_scale': 0.25, 'mem_addr_seed': 20261219,
        'mem_perm_seed': 0x5EED1234,
        # routing
        'route_ctx_dim': 32, 'route_hidden': 64, 'layout_emb_dim': 8, 'route_seed': 12345,
        'route_ent_floor': 0.55, 'route_ent_ceil': 0.85,
        'route_ent_lambda': 0.5, 'route_lb_lambda': 0.5, 'route_cell_lambda': 0.5,
        'route_ent_slack': 0.02,
    }


def init_memory_values(res=128):
    """Canonical 8x8 memory cards: shape masks (0..12) and colour constants (16.., 32..)."""
    from PIL import Image, ImageDraw
    def mask8(shape):
        S = 64
        m = Image.new('L', (S, S), 0)
        d = ImageDraw.Draw(m)
        cx, cy, r = S / 2, S / 2, S * 0.27
        if shape == 'circle':
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
        elif shape == 'ring':
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
            d.ellipse([cx - 0.56 * r, cy - 0.56 * r, cx + 0.56 * r, cy + 0.56 * r], fill=0)
        elif shape == 'square':
            d.rounded_rectangle([cx - r, cy - r, cx + r, cy + r], radius=0.16 * r, fill=255)
        elif shape == 'triangle':
            d.polygon([(cx, cy - r), (cx - 0.88 * r, cy + 0.72 * r), (cx + 0.88 * r, cy + 0.72 * r)], fill=255)
        elif shape == 'diamond':
            d.polygon([(cx, cy - r), (cx + 0.82 * r, cy), (cx, cy + r), (cx - 0.82 * r, cy)], fill=255)
        elif shape == 'star':
            pts = []
            for k in range(10):
                ang = -math.pi / 2 + k * math.pi / 5
                rad = r if k % 2 == 0 else r * 0.45
                pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
            d.polygon(pts, fill=255)
        elif shape == 'heart':
            pts = []
            for k in range(64):
                t = 2 * math.pi * k / 64
                x = 16 * math.sin(t) ** 3
                y = -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))
                pts.append((cx + x / 17.0 * r, cy + (y + 2.0) / 17.0 * r))
            d.polygon(pts, fill=255)
        elif shape == 'cross':
            for sign in (-1, 1):
                w = 0.26 * r; L = 0.95 * r
                dx, dy = math.cos(math.pi / 4) * L, math.sin(math.pi / 4) * L * sign
                nx, ny = -math.sin(math.pi / 4) * w * sign, math.cos(math.pi / 4) * w
                d.polygon([(cx - dx - nx, cy - dy - ny), (cx - dx + nx, cy - dy + ny),
                           (cx + dx + nx, cy + dy + ny), (cx + dx - nx, cy + dy - ny)], fill=255)
        elif shape == 'plus':
            w = 0.29 * r; L = 0.92 * r
            d.rectangle([cx - L, cy - w, cx + L, cy + w], fill=255)
            d.rectangle([cx - w, cy - L, cx + w, cy + L], fill=255)
        elif shape == 'hexagon':
            d.polygon([(cx + r * math.cos(math.pi / 6 + k * math.pi / 3), cy + r * math.sin(math.pi / 6 + k * math.pi / 3)) for k in range(6)], fill=255)
        elif shape in ('stripes', 'checker'):
            d.rounded_rectangle([cx - r, cy - r, cx + r, cy + r], radius=0.16 * r, fill=255)
        elif shape == 'dots':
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


def make_address_embeddings(seed=20261219, key_scale=0.08, val_scale=0.25, K=N_SLOTS, d_key=D_KEY):
    """Deterministic fixed address rows (non-learnable, never permuted)."""
    rng = np.random.default_rng(seed)
    addr_key = rng.normal(0.0, key_scale, size=(K, d_key)).astype(np.float32)
    addr_val = rng.normal(0.0, val_scale, size=(K, 4, 8, 8)).astype(np.float32)
    return addr_key, addr_val


def splitmix64_permutation(n, seed):
    """Fisher-Yates using SplitMix64 (same construction as H1 reference).
    Returns list perm where new[i] = old[perm[i]]."""
    mask = (1 << 64) - 1
    state = (seed & mask)
    def nxt():
        nonlocal state
        state = (state + 0x9E3779B97F4A7C15) & mask
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return z ^ (z >> 31)
    perm = list(range(n))
    for i in range(n - 1, 0, -1):
        j = nxt() % (i + 1)
        perm[i], perm[j] = perm[j], perm[i]
    return perm


def coord_features(cells):
    """[n,8]: x,y,xy,x2-y2,sin(pi x),cos(pi x),sin(pi y),cos(pi y) in [-1,1]."""
    ys, xs = torch.meshgrid(torch.linspace(-1 + 1 / cells, 1 - 1 / cells, cells),
                            torch.linspace(-1 + 1 / cells, 1 - 1 / cells, cells), indexing='ij')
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


class H2Model(nn.Module):
    def __init__(self, cfg: Dict, vocab_size: int):
        super().__init__()
        self.cfg = cfg
        d = cfg['d_model']; K = cfg['n_slots']; self.T = cfg['T']; self.D = cfg['D']
        self.cells = cfg['cells']; self.n_cells = self.cells * self.cells
        self.use_memory = cfg['use_memory']; self.use_compress = cfg['use_compress']
        self.use_hypercube = cfg['use_hypercube']
        self.ctx_dim = cfg['z_dim'] if self.use_compress else cfg['raw_dim']
        # ---- text encoder / pairing / layout (same topology as H1) ----
        self.emb = nn.Embedding(vocab_size, d)
        self.pos = nn.Parameter(torch.randn(cfg['max_tokens'], d) * 0.02)
        self.qkv = nn.ModuleList([nn.Linear(d, 3 * d) for _ in range(cfg['n_layers'])])
        self.proj = nn.ModuleList([nn.Linear(d, d) for _ in range(cfg['n_layers'])])
        self.fc1 = nn.ModuleList([nn.Linear(d, cfg['ffn']) for _ in range(cfg['n_layers'])])
        self.fc2 = nn.ModuleList([nn.Linear(cfg['ffn'], d) for _ in range(cfg['n_layers'])])
        self.ln1w = nn.ParameterList([nn.Parameter(torch.ones(d)) for _ in range(cfg['n_layers'])])
        self.ln1b = nn.ParameterList([nn.Parameter(torch.zeros(d)) for _ in range(cfg['n_layers'])])
        self.ln2w = nn.ParameterList([nn.Parameter(torch.ones(d)) for _ in range(cfg['n_layers'])])
        self.ln2b = nn.ParameterList([nn.Parameter(torch.zeros(d)) for _ in range(cfg['n_layers'])])
        self.ln_f_w = nn.Parameter(torch.ones(d)); self.ln_f_b = nn.Parameter(torch.zeros(d))
        self.pool_query = nn.Parameter(torch.randn(d) * 0.02)
        self.q_proj = nn.Linear(d, D_KEY)
        self.pair_obj = nn.Linear(d, 2)
        self.pair_bg = nn.Linear(d, 2)
        self.layout_head = nn.Linear(d, 5)
        # ---- fixed-address content memory ----
        cards = init_memory_values()
        addr_key_np, addr_val_np = make_address_embeddings(
            seed=cfg['mem_addr_seed'], key_scale=cfg['mem_addr_key_scale'],
            val_scale=cfg['mem_addr_val_scale'], K=K, d_key=D_KEY)
        self.register_buffer('addr_key', torch.from_numpy(addr_key_np))
        self.register_buffer('addr_val', torch.from_numpy(addr_val_np))
        self.content_keys = nn.Parameter(torch.randn(K, D_KEY) * 0.08)
        # address-compensated init: effective bank at init equals canonical cards
        self.content_values = nn.Parameter(torch.from_numpy(cards - addr_val_np))
        perm = splitmix64_permutation(K, cfg['mem_perm_seed'])
        self.register_buffer('mem_perm', torch.tensor(perm, dtype=torch.long))
        # ---- context compression ----
        if self.use_compress:
            self.compress_fc1 = nn.Linear(cfg['raw_dim'], 256)
            self.compress_fc2 = nn.Linear(256, cfg['z_dim'])
        # ---- conditioning ----
        self.init_ctx = nn.Linear(self.ctx_dim, D_H)
        self.init_c = nn.Linear(d, D_H)
        self.init_fc1 = nn.Linear(11 + D_H + D_H + 8, cfg['init_hidden'])
        self.init_fc2 = nn.Linear(cfg['init_hidden'], D_H)
        self.film_fc1 = nn.Linear(self.ctx_dim, 128)
        self.film_fc2 = nn.Linear(128, self.T * 2 * D_H)
        # ---- content/cell-conditioned routing ----
        rc = cfg['route_ctx_dim']; rh = cfg['route_hidden']; le = cfg['layout_emb_dim']
        self.layout_emb = nn.Embedding(5, le)
        self.route_ctx = nn.Linear(self.ctx_dim, rc)
        self.route_mlp1 = nn.Linear(rc + D_H + 8 + le, rh)
        self.route_mlp2 = nn.Linear(rh, 2 * self.D)
        # ---- hypercube ----
        self.w_msg = nn.Linear(D_H, D_H, bias=False)
        self.hln_w = nn.Parameter(torch.ones(D_H)); self.hln_b = nn.Parameter(torch.zeros(D_H))
        self.h_fc1 = nn.Linear(D_H, cfg['mlp_hidden']); self.h_fc2 = nn.Linear(cfg['mlp_hidden'], D_H)
        self.alpha = nn.Parameter(torch.tensor(0.3))
        # ---- decoder ----
        self.dec_ctx = nn.Linear(self.ctx_dim, D_H)
        self.dec_c = nn.Linear(d, D_H)
        self.dec_fc1 = nn.Linear(D_H + 8 + D_H + D_H + 11, cfg['dec_hidden'])
        self.dec_fc2 = nn.Linear(cfg['dec_hidden'], cfg['dec_hidden'])
        self.dec_fc3 = nn.Linear(cfg['dec_hidden'], PATCH * PATCH * 3)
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
        nn.init.normal_(self.layout_emb.weight, 0.0, 0.04)
        nn.init.normal_(self.film_fc2.weight, 0.0, 0.02)
        nn.init.normal_(self.film_fc1.weight, 0.0, 0.04)
        nn.init.normal_(self.route_ctx.weight, 0.0, 0.04)
        # modest but non-zero per-cell variation at init
        nn.init.normal_(self.route_mlp1.weight, 0.0, 0.04)
        nn.init.normal_(self.route_mlp2.weight, 0.0, 0.02)
        nn.init.zeros_(self.route_mlp2.bias)
        nn.init.zeros_(self.h_fc2.weight); nn.init.zeros_(self.h_fc2.bias)

    # ---------------- text / pairing / retrieval ----------------
    def encode_text(self, token_ids):
        B, L = token_ids.shape
        d = self.cfg['d_model']; H = self.cfg['n_heads']; hd = d // H
        x = self.emb(token_ids) + self.pos[:L][None]
        pad = (token_ids == 0)
        attn_mask = pad[:, None, None, :]
        for i in range(self.cfg['n_layers']):
            h = ln(x, self.ln1w[i], self.ln1b[i])
            qkv = self.qkv[i](h).view(B, L, 3, H, hd)
            q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
            q = q.transpose(1, 2); k = k.transpose(1, 2); v = v.transpose(1, 2)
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

    def memory_bank(self, permute=False):
        """Fixed-address content store: content + address rows (addresses never permuted)."""
        if permute:
            p = self.mem_perm
            keys = self.content_keys[p] + self.addr_key
            vals = self.content_values[p] + self.addr_val
        else:
            keys = self.content_keys + self.addr_key
            vals = self.content_values + self.addr_val
        return keys, vals

    def retrieval(self, Hq, bank_keys, bank_vals):
        B, Q, _ = Hq.shape
        q = self.q_proj(Hq)
        qn = F.normalize(q, dim=-1, eps=1e-8)
        kn = F.normalize(bank_keys, dim=-1, eps=1e-8)
        cos = torch.einsum('bqd,kd->bqk', qn, kn)
        logits = cos / self.cfg['ret_tau']
        top_cos, top_idx = torch.topk(logits, k=TOPK, dim=-1)
        top_w = torch.softmax(top_cos, dim=-1)
        vals = bank_vals[top_idx]
        wv = (vals * top_w[..., None, None, None]).sum(dim=2)
        evidence = wv.reshape(B, Q, -1)
        return {'q': q, 'cos': cos, 'logits': logits, 'top_idx': top_idx, 'top_w': top_w, 'wv': wv, 'evidence': evidence}

    def build_canvas(self, wv, kind, obj_sel, bg_sel, layout=0):
        B = wv.shape[0]; dev = wv.device
        out = []
        for b in range(B):
            mask_sum = [torch.zeros(8, 8, device=dev), torch.zeros(8, 8, device=dev)]
            col_sum = [[], [], []]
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
            obj0 = obj0 * m0[None]
            obj1 = obj1 * m1[None]
            canvas = torch.cat([obj0, m0[None], obj1, m1[None], bgc], dim=0)
            out.append(canvas)
        return torch.stack(out, 0)

    def default_canvas(self, B, dev):
        c = torch.zeros(B, 11, 8, 8, device=dev)
        c[:, 0:3] = DEFAULT_OBJ[0]; c[:, 4:7] = DEFAULT_OBJ[0]; c[:, 8:11] = DEFAULT_BG[0]
        return c

    @staticmethod
    def circular_route(q, r):
        """q,r [...,D] -> eff [... ,D] with eff[...,e] = sum_{d+s=e mod D} q_d r_s."""
        D = q.shape[-1]
        eff = torch.zeros_like(q)
        for d in range(D):
            eff = eff + q[..., d:d + 1] * torch.roll(r, shifts=d, dims=-1)
        return eff

    # ---------------- routing helpers ----------------
    def _layout_masks(self, layout_use, dev):
        """Returns qmask, rmask [B,D] bool (layout-dependent allowed dims)."""
        B = layout_use.shape[0]; D = self.D
        local = self.cfg['local_dims']; vertical = self.cfg['vertical_dims']
        pair = torch.zeros(B, dtype=torch.bool, device=dev)
        for b in range(B):
            if int(layout_use[b].item()) in (3, 4):
                pair[b] = True
        qmask = torch.zeros(B, D, dtype=torch.bool, device=dev)
        rmask = torch.zeros(B, D, dtype=torch.bool, device=dev)
        for d in local:
            qmask[~pair, d] = True; rmask[~pair, d] = True
        for d in vertical:
            qmask[pair, d] = True
        rmask[pair, 0] = True  # single allowed r dim for pair layouts (keeps vertical locality)
        return qmask, rmask

    @staticmethod
    def _entropy(p, dim=-1):
        return -(p * p.clamp_min(1e-9).log()).sum(dim=dim)

    def _route_band_loss(self, p, allowed, name=None):
        """p [B,T,n,D], allowed [B,D] bool. Entropy band + DIFFERENTIABLE soft load balance.
        Hard top-1 histograms have zero gradient through argmax; earlier r1 used them and the
        model ignored cell features. Here load balance is computed on mean softmax mass:
          - per-sample cell diversity: mean over (t,cells) of p must match uniform over allowed dims
          - batch balance: mean over (batch,t,cells) of p must match the layout-averaged uniform target
        """
        B, T, n, D = p.shape; dev = p.device
        allowed_f = allowed.float()
        n_allowed = allowed_f.sum(-1).clamp(min=1.0)  # [B]
        H = self._entropy(p, dim=-1)  # [B,T,n]
        floor = self.cfg['route_ent_floor'] * torch.log(n_allowed)[:, None, None]
        ceil = self.cfg['route_ent_ceil'] * torch.log(n_allowed)[:, None, None]
        active = (n_allowed > 1.0).float()[:, None, None]
        ent_loss = ((F.relu(floor - H) + F.relu(H - ceil)) * active).mean()
        target_b = allowed_f / n_allowed[:, None]  # [B,D]
        # differentiable soft load balance
        mean_p_b = p.mean(dim=(1, 2))  # [B,D]
        cell_lb = ((mean_p_b - target_b) ** 2).sum(-1).mean()
        mean_p = p.mean(dim=(0, 1, 2))  # [D]
        lb = ((mean_p - target_b.mean(0)) ** 2).sum()
        return ent_loss, lb, cell_lb, H

    def _fixed_onehot(self, allowed, t):
        """Content-independent stagger schedule: one-hot at k-th allowed dim, k=(t+c)%n_allowed."""
        B, D = allowed.shape; n = self.n_cells; dev = allowed.device
        n_allowed = allowed.float().sum(-1).long().clamp(min=1)  # [B]
        cidx = torch.arange(n, device=dev)[None, :]  # [1,n]
        k = (t + cidx) % n_allowed[:, None]  # [B,n] 0-based
        ranks = allowed.long().cumsum(-1)  # [B,D] 1-based rank
        sel = (ranks[:, None, :] == (k[:, :, None] + 1)).float()  # [B,n,D]
        return sel

    def _random_route(self, allowed, t, gen):
        B, D = allowed.shape; n = self.n_cells; dev = allowed.device
        e = torch.empty(B, n, 2 * D).exponential_(generator=gen).to(dev)
        q = e[:, :, :D]; r = e[:, :, D:]
        q = q.masked_fill(~allowed[:, None, :], -1e9)
        r = r.masked_fill(~allowed[:, None, :], -1e9)
        return torch.softmax(q, dim=-1), torch.softmax(r, dim=-1)

    def forward(self, batch, pairing_override=None, ablate=None, route_override=None, need_routes=True):
        cfg = self.cfg; B = batch['token_ids'].shape[0]; dev = batch['token_ids'].device
        token_ids = batch['token_ids']
        H, c = self.encode_text(token_ids)
        pos = batch['content_pos'].clamp(min=0)
        Hq = torch.gather(H, 1, pos[..., None].expand(B, N_QUERIES, cfg['d_model']))
        qmask_q = batch['content_mask'].bool()
        kind = batch['query_kind'].clone()
        kind[~qmask_q] = -1
        pair_obj_logits = self.pair_obj(Hq)
        pair_bg_logits = self.pair_bg(Hq)
        layout_logits = self.layout_head(c)
        layout_pred = layout_logits.argmax(-1)
        if self.training and 'layout' in batch and pairing_override is None and ablate is None:
            layout_use = batch['layout']
        else:
            layout_use = layout_pred
        obj_sel = pair_obj_logits.argmax(-1)
        bg_sel = pair_bg_logits.argmax(-1)
        ret = None
        evidence = torch.zeros(B, N_QUERIES, 256, device=dev)
        bank_keys, bank_vals = (self.memory_bank(ablate == 'permute_memory') if self.use_memory
                                else (None, None))
        if self.use_memory:
            ret = self.retrieval(Hq, bank_keys, bank_vals)
            evidence = ret['evidence']
            if pairing_override is not None:
                obj_sel, bg_sel = pairing_override
            elif ablate == 'no_pair':
                obj_sel = torch.zeros_like(obj_sel); bg_sel = torch.zeros_like(bg_sel)
            elif ablate == 'shuffled_pair':
                obj_sel = torch.roll(obj_sel, shifts=1, dims=1)
                bg_sel = torch.roll(bg_sel, shifts=1, dims=1)
            elif ablate == 'fixed_pair':
                for b in range(B):
                    sh = 0; co = 0
                    for qi in range(N_QUERIES):
                        k = int(kind[b, qi].item())
                        if k == 0:
                            obj_sel[b, qi] = 0 if sh == 0 else 1; sh += 1
                        elif k == 1:
                            obj_sel[b, qi] = 0 if co == 0 else 1; co += 1
                            bg_sel[b, qi] = 0
            if self.training and 'target_obj' in batch and pairing_override is None and ablate is None:
                t_obj = batch['target_obj']; t_bg = batch['target_is_bg']
                obj_c = torch.where(t_obj >= 0, t_obj, obj_sel)
                bg_c = torch.where(t_bg >= 0, t_bg, bg_sel)
            else:
                obj_c, bg_c = obj_sel, bg_sel
            canv_list = []
            for b in range(B):
                wvb = ret['wv'][b:b + 1]
                canv_list.append(self.build_canvas(wvb, kind[b:b + 1], obj_c[b:b + 1], bg_c[b:b + 1], int(layout_use[b].item()))[0])
            canvas = torch.stack(canv_list, 0)
            if ablate == 'random_retrieval':
                g = torch.Generator(device='cpu'); g.manual_seed(12345)
                rnd = torch.randint(0, N_SLOTS, ret['top_idx'].shape, generator=g).to(dev)
                vals = bank_vals[rnd]
                wv2 = (vals * ret['top_w'][..., None, None, None]).sum(2)
                evidence = wv2.reshape(B, N_QUERIES, -1)
                canv_list = []
                for b in range(B):
                    canv_list.append(self.build_canvas(wv2[b:b + 1], kind[b:b + 1], obj_c[b:b + 1], bg_c[b:b + 1], int(layout_use[b].item()))[0])
                canvas = torch.stack(canv_list, 0)
                ret = dict(ret); ret['top_idx'] = rnd; ret['wv'] = wv2; ret['evidence'] = evidence
        else:
            canvas = self.default_canvas(B, dev)
        H_raw = H * (token_ids != 0).float()[..., None]
        raw = torch.cat([H_raw.reshape(B, -1), evidence.reshape(B, -1)], dim=1)
        if self.use_compress:
            ctx = self.compress_fc2(GELU(self.compress_fc1(raw)))
        else:
            ctx = raw
        if ablate == 'broken_compress':
            ctx = torch.zeros_like(ctx)
        if ablate == 'no_memory':
            canvas = self.default_canvas(B, dev)
            raw = torch.cat([H_raw.reshape(B, -1), torch.zeros(B, N_QUERIES * 256, device=dev)], dim=1)
            ctx = self.compress_fc2(GELU(self.compress_fc1(raw))) if self.use_compress else raw
            ret = None
        ctx_init = self.init_ctx(ctx)
        c_init = self.init_c(c)
        ctx_dec = self.dec_ctx(ctx)
        c_dec = self.dec_c(c)
        cn = self._coords.to(dev)
        cu = F.interpolate(canvas, size=(self.cells, self.cells), mode='bilinear', align_corners=False)
        cu = cu.permute(0, 2, 3, 1).reshape(B, self.n_cells, 11)
        z_b = ctx_init[:, None, :].expand(B, self.n_cells, D_H)
        c_b = c_init[:, None, :].expand(B, self.n_cells, D_H)
        coord_b = cn[None].expand(B, -1, -1)
        x0_in = torch.cat([cu, z_b, c_b, coord_b], dim=-1)
        X = self.init_fc2(GELU(self.init_fc1(x0_in)))
        # film
        film = self.film_fc2(GELU(self.film_fc1(ctx))).view(B, self.T, 2, D_H)
        gamma = film[:, :, 0, :]; beta = film[:, :, 1, :]
        # routing masks (per layout)
        qmask, rmask = self._layout_masks(layout_use, dev)
        r_ctx = self.route_ctx(ctx)[:, None, :].expand(B, self.n_cells, -1)
        l_emb = self.layout_emb(layout_use)[:, None, :].expand(B, self.n_cells, -1)
        route_base = torch.cat([coord_b, l_emb], dim=-1)
        q_list, r_list, eff_list = [], [], []
        H_q_list, H_r_list, H_e_list = [], [], []
        ent_q = ent_r = ent_e = 0.0
        lb_q = lb_r = lb_e = 0.0
        cell_q = cell_r = cell_e = 0.0
        # effective support (for entropy band target)
        eff_sup = torch.zeros(B, self.D, dtype=torch.bool, device=dev)
        for d in range(self.D):
            for s in range(self.D):
                eff_sup[:, (d + s) % self.D] = eff_sup[:, (d + s) % self.D] | (qmask[:, d] & rmask[:, s])
        do_exec = (ablate != 'no_exec') and self.use_hypercube
        if self.cfg.get('use_hypercube', True):
            for t in range(self.T):
                if ablate == 'no_exec':
                    break
                # per-cell, per-step logits from ctx + current cell state + coord + layout
                r_ctx_in = torch.zeros_like(r_ctx) if ablate == 'route_no_ctx' else r_ctx
                X_in = torch.zeros_like(X) if ablate == 'route_no_cell' else X
                rf = torch.cat([r_ctx_in, route_base, X_in], dim=-1)
                logits = self.route_mlp2(GELU(self.route_mlp1(rf)))  # [B,n,2D]
                qlog = logits[:, :, :self.D] / self.cfg['route_tau']
                rlog = logits[:, :, self.D:] / self.cfg['route_tau']
                qlog = qlog.masked_fill(~qmask[:, None, :], -1e9)
                rlog = rlog.masked_fill(~rmask[:, None, :], -1e9)
                qw = torch.softmax(qlog, dim=-1); rw = torch.softmax(rlog, dim=-1)
                perm_cells = None
                if route_override is not None:
                    qw, rw, perm_cells = route_override[t]
                elif ablate == 'uniform_routing':
                    qw = (qmask.float() / qmask.float().sum(-1, keepdim=True).clamp(min=1.0))[:, None, :].expand(B, self.n_cells, self.D)
                    rw = (rmask.float() / rmask.float().sum(-1, keepdim=True).clamp(min=1.0))[:, None, :].expand(B, self.n_cells, self.D)
                elif ablate == 'random_routing':
                    g = torch.Generator(device='cpu'); g.manual_seed(int(self.cfg['route_seed']) ^ 0xBADF00D ^ (t * 7919 + 17))
                    qw, rw = self._random_route(qmask, t, g)
                    g2 = torch.Generator(device='cpu'); g2.manual_seed(int(self.cfg['route_seed']) ^ 0xBADF00D ^ (t * 7919 + 29))
                    perm_cells = torch.randperm(self.n_cells, generator=g2).to(dev)
                elif ablate == 'fixed_routing':
                    qw = self._fixed_onehot(qmask, t); rw = self._fixed_onehot(rmask, t)
                eff = self.circular_route(qw, rw)
                if ablate == 'sparse':
                    tv, ti = torch.topk(eff, k=2, dim=-1)
                    eff = torch.zeros_like(eff).scatter_(-1, ti, tv)
                    eff = eff / eff.sum(-1, keepdim=True).clamp(min=1e-9)
                if need_routes or self.training:
                    q_list.append(qw); r_list.append(rw); eff_list.append(eff)
                if self.training:
                    eq, lq, cq, hq = self._route_band_loss(qw[:, None], qmask)
                    er, lr, cr, hr = self._route_band_loss(rw[:, None], rmask)
                    ee, le, ce, he = self._route_band_loss(eff[:, None], eff_sup)
                    ent_q = ent_q + eq; ent_r = ent_r + er; ent_e = ent_e + ee
                    lb_q = lb_q + lq; lb_r = lb_r + lr; lb_e = lb_e + le
                    cell_q = cell_q + cq; cell_r = cell_r + cr; cell_e = cell_e + ce
                    H_q_list.append(hq); H_r_list.append(hr); H_e_list.append(he)
                # per-destination-cell aggregation: agg[b,c] = sum_e eff[b,c,e] * X[b, c^2^e]
                agg = torch.zeros_like(X)
                for e in range(self.D):
                    idx = self._xor_idx[e]
                    src = X[:, idx]
                    if perm_cells is not None:
                        # random cell pairing: route destination c to a random source cell
                        src = X[:, perm_cells[idx]]
                    agg = agg + eff[:, :, e][..., None] * src
                m = self.w_msg(agg)
                h = ln(X + m, self.hln_w, self.hln_b)
                h = h * (1.0 + gamma[:, t][:, None, :]) + beta[:, t][:, None, :]
                X = X + self.alpha * self.h_fc2(GELU(self.h_fc1(h)))
        # decoder
        dec_in = torch.cat([X, coord_b, c_dec[:, None, :].expand(B, self.n_cells, D_H),
                            ctx_dec[:, None, :].expand(B, self.n_cells, D_H), cu], dim=-1)
        pat = torch.sigmoid(self.dec_fc3(GELU(self.dec_fc2(GELU(self.dec_fc1(dec_in))))))
        pat = pat.view(B, self.cells, self.cells, PATCH, PATCH, 3)
        img = pat.permute(0, 5, 1, 3, 2, 4).reshape(B, 3, self.cells * PATCH, self.cells * PATCH)
        out = {'image': img, 'H': H, 'c': c, 'raw': raw, 'ctx': ctx, 'canvas': canvas,
               'ret': ret, 'pair_obj_logits': pair_obj_logits, 'pair_bg_logits': pair_bg_logits,
               'layout_logits': layout_logits, 'layout': layout_logits.argmax(-1),
               'obj_sel': obj_sel, 'bg_sel': bg_sel, 'kind': kind, 'qmask': qmask, 'rmask': rmask,
               'eff_sup': eff_sup, 'x0_norm': X.pow(2).mean().sqrt().detach()}
        if q_list:
            out['q_all'] = torch.stack(q_list, dim=1)       # [B,T,n,D]
            out['r_all'] = torch.stack(r_list, dim=1)
            out['eff_all'] = torch.stack(eff_list, dim=1)
        else:
            out['q_all'] = out['r_all'] = out['eff_all'] = None
        if self.training and q_list:
            out['route_ent_q'] = (ent_q / self.T); out['route_ent_r'] = (ent_r / self.T); out['route_ent_e'] = (ent_e / self.T)
            out['route_lb_q'] = (lb_q / self.T); out['route_lb_r'] = (lb_r / self.T); out['route_lb_e'] = (lb_e / self.T)
            out['route_cell_q'] = (cell_q / self.T); out['route_cell_r'] = (cell_r / self.T); out['route_cell_e'] = (cell_e / self.T)
            out['H_q'] = torch.stack(H_q_list, dim=1); out['H_r'] = torch.stack(H_r_list, dim=1); out['H_e'] = torch.stack(H_e_list, dim=1)
        return out


def make_batch(samples, device='cpu'):
    B = len(samples)
    tok = torch.zeros(B, 16, dtype=torch.long)
    cpos = torch.zeros(B, N_QUERIES, dtype=torch.long)
    cmask = torch.zeros(B, N_QUERIES, dtype=torch.bool)
    qkind = torch.full((B, N_QUERIES), -1, dtype=torch.long)
    tslot = torch.full((B, N_QUERIES), -1, dtype=torch.long)
    tobj = torch.full((B, N_QUERIES), -1, dtype=torch.long)
    tbg = torch.full((B, N_QUERIES), -1, dtype=torch.long)
    imgs = []; layouts = []
    for b, s in enumerate(samples):
        ids = s['token_ids'][:16]
        tok[b, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        for qi, t in enumerate(s['token_targets'][:N_QUERIES]):
            cpos[b, qi] = t['index']; cmask[b, qi] = True
            qkind[b, qi] = 0 if t['kind'] == 'shape' else 1
            tslot[b, qi] = t['slot']
            if t['kind'] == 'shape':
                tobj[b, qi] = t['obj_slot']; tbg[b, qi] = -1
            else:
                if t['role'] == 'bgcolor':
                    tobj[b, qi] = -1; tbg[b, qi] = 1
                else:
                    tobj[b, qi] = t['obj_slot']; tbg[b, qi] = 0
        if 'image' in s:
            imgs.append(s['image'])
        layouts.append(int(s.get('layout', 0)))
    batch = {'token_ids': tok, 'content_pos': cpos, 'content_mask': cmask, 'query_kind': qkind,
             'target_slot': tslot, 'target_obj': tobj, 'target_is_bg': tbg,
             'layout': torch.tensor(layouts, dtype=torch.long)}
    if imgs:
        batch['images'] = torch.stack(imgs, 0)
    if device != 'cpu':
        batch = {k: v.to(device) for k, v in batch.items()}
    return batch
