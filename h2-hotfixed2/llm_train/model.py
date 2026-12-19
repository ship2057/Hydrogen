# SPDX-License-Identifier: AGPL-3.0-or-later
"""Hydrogen H2 tiny LLM: from-scratch causal Transformer + optional hypercube refiner.

Architecture (SPEC.md):
  token embedding (tied with lm_head) -> N x [RMSNorm -> causal attention (RoPE,
  half-split, no bias, MHA) -> residual -> RMSNorm -> SwiGLU(gate_up) -> residual]
  -> final RMSNorm -> logits = h @ tok_emb^T.
Optional HypercubeRefiner (3-cube, 8 nodes, T steps, content-dependent soft routing
with entropy + load-balance auxiliary losses) refines the final normed hidden state.
No vendor weights, random init only.
"""
from dataclasses import dataclass, asdict, field
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 4096
    d_model: int = 512
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 8
    head_dim: int = 64
    ffn_dim: int = 1408
    rope_theta: float = 10000.0
    max_seq: int = 512
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    # hypercube token-refiner
    use_refiner: bool = False
    refiner_nodes: int = 8          # 2^3 cube
    refiner_dim: int = 64
    refiner_steps: int = 4          # T
    refiner_routing: str = "content"  # content | random
    refiner_tau: float = 1.0
    refiner_alpha_init: float = 0.1
    refiner_entropy_lambda: float = 0.01
    refiner_balance_lambda: float = 0.01
    refiner_top_k: int = 0          # 0 = full soft routing; >0 = sparse top-k renormalized
    dropout: float = 0.0            # embedding dropout (training only)

    def to_dict(self):
        return asdict(self)


def rms_norm(x, weight, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def rope_cos_sin(max_seq, head_dim, theta, device=None, dtype=torch.float32):
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(max_seq, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [max_seq, half]
    emb = torch.cat([freqs, freqs], dim=-1)  # [max_seq, head_dim]
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x, cos, sin, positions=None):
    """x: [B, H, T, hd]; cos/sin: [max_seq, hd] or [B, T, hd] via positions."""
    if positions is not None:
        cos = cos[positions]  # [B, T, hd]
        sin = sin[positions]
        cos = cos[:, None, :, :]
        sin = sin[:, None, :, :]
    else:
        cos = cos[: x.shape[2]][None, None, :, :]
        sin = sin[: x.shape[2]][None, None, :, :]
    half = x.shape[-1] // 2
    rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rot * sin


def make_cube_edges(nodes):
    """Edges of the hypercube Q_k (nodes = 2^k). Returns neighbor index list."""
    k = int(round(math.log2(nodes)))
    assert 2 ** k == nodes, "refiner_nodes must be a power of 2"
    nbrs = []
    for n in range(nodes):
        nbrs.append([n ^ (1 << b) for b in range(k)])
    return nbrs


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)
        self.scale = 1.0 / math.sqrt(cfg.head_dim)

    def forward(self, x, cos, sin, positions=None, kv_cache=None, attn_mask=None):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin, positions)
        k = apply_rope(k, cos, sin, positions)
        if kv_cache is not None:
            # append current k,v to cache (list [k,v]) and use full cached k,v
            if kv_cache[0] is None:
                full_k, full_v = k, v
            else:
                full_k = torch.cat([kv_cache[0], k], dim=2)
                full_v = torch.cat([kv_cache[1], v], dim=2)
            kv_cache[0], kv_cache[1] = full_k, full_v
            k_use, v_use = full_k, full_v
            # single/few query tokens attend to all cached keys
            scores = torch.matmul(q, k_use.transpose(-2, -1)) * self.scale
            if attn_mask is not None:
                # attn_mask [B, total_len] bool (True = keep) -> additive [B,1,1,total_len]
                drop = (1.0 - attn_mask[:, None, None, :].to(q.dtype)) * -1e9
                scores = scores + drop
            attn = torch.softmax(scores, dim=-1)
            out = torch.matmul(attn, v_use)
        else:
            if attn_mask is None:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scale)
            else:
                # attn_mask: [B, total_len] bool (True = keep); build additive [B,1,Tq,Tk]
                Bq, Tq = q.shape[0], q.shape[2]
                Tk = k.shape[2]
                additive = torch.zeros((Bq, 1, Tq, Tk), device=q.device, dtype=q.dtype)
                # allow key j <= query absolute position; with left padding, positions =
                # cumsum(mask)-1; query i corresponds to abs pos (Tk - Tq + i) when cache-style.
                # Here full-sequence pass with left padding: causal + mask pad keys.
                causal = torch.ones((Tq, Tk), device=q.device, dtype=torch.bool).tril(diagonal=Tk - Tq)
                pad_ok = attn_mask[:, None, None, :].to(torch.bool)
                keep = causal[None, None, :, :] & pad_ok
                additive = additive.masked_fill(~keep, -1e9)
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=additive, scale=self.scale)
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.wo(out)


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.ffn_dim, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.ffn_dim, bias=False)
        self.w_down = nn.Linear(cfg.ffn_dim, cfg.d_model, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = nn.Parameter(torch.ones(cfg.d_model))
        self.attn = CausalSelfAttention(cfg)
        self.ffn_norm = nn.Parameter(torch.ones(cfg.d_model))
        self.ffn = SwiGLU(cfg)

    def forward(self, x, cos, sin, positions=None, kv_cache=None, attn_mask=None, eps=1e-5):
        x = x + self.attn(rms_norm(x, self.attn_norm, eps), cos, sin, positions, kv_cache, attn_mask)
        x = x + self.ffn(rms_norm(x, self.ffn_norm, eps))
        return x


class HypercubeRefiner(nn.Module):
    """Compact H2 hypercube token refiner (Q_3 cube, 8 nodes, T steps).

    Content-dependent per-token routing p[t,n] = softmax((x_t W_r^T) / tau).
    CAUSAL prefix aggregation: at token t, node states aggregate routed token
    values from positions <= t only (cumulative sums), then exchange messages
    with their hypercube neighbors for T synchronous steps; token t reads back
    a weighted sum of its node states as a residual correction. This makes the
    full-sequence forward and single-token cached decoding mathematically equal.
    Aux losses: routing entropy and Switch-style load balance.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d, nd, T = cfg.d_model, cfg.refiner_nodes, cfg.refiner_steps
        self.cfg = cfg
        self.nodes = nd
        self.dim = cfg.refiner_dim
        self.steps = T
        self.routing = cfg.refiner_routing
        self.tau = cfg.refiner_tau
        self.nbrs = make_cube_edges(nd)
        self.node_init = nn.Parameter(torch.zeros(nd, self.dim))
        self.w_v = nn.Linear(d, self.dim, bias=False)     # token -> node value
        self.w_r = nn.Linear(d, nd, bias=False)           # token -> routing logits
        self.w_a = nn.Linear(self.dim, self.dim, bias=False)  # aggregated value -> node state
        self.w_g = nn.Linear(self.dim, self.dim, bias=False)  # node self gate
        self.w_m = nn.Linear(self.dim, self.dim, bias=False)  # hypercube neighbor message
        self.w_up = nn.Linear(self.dim, self.dim, bias=False) # node update
        self.w_o = nn.Linear(self.dim, d, bias=False)     # node state -> hidden correction
        self.alpha = nn.Parameter(torch.tensor(cfg.refiner_alpha_init, dtype=torch.float32))
        self.top_k = int(getattr(cfg, 'refiner_top_k', 0) or 0)
        self.noise = float(getattr(cfg, 'refiner_noise', 0.0) or 0.0)
        nbr_idx = torch.tensor(self.nbrs, dtype=torch.long)  # [N, k]
        self.register_buffer("nbr_idx", nbr_idx, persistent=False)
        if self.routing == "random":
            # fixed, content-independent routing probabilities per position (exported as tensor)
            g = torch.Generator().manual_seed(1234)
            logits = torch.randn(cfg.max_seq, nd, generator=g)
            self.register_buffer("rand_route", torch.softmax(logits, dim=-1))
        else:
            self.register_buffer("rand_route", torch.zeros(cfg.max_seq, nd))

    def _node_steps(self, s):
        # s: [..., N, dim] (leading dims arbitrary)
        for _ in range(self.steps):
            m = s[:, self.nbr_idx, :].mean(dim=2)  # index on dim=1 (N) for [B(,T),N,dim]? see below
            g = F.silu(F.linear(s, self.w_g.weight) + F.linear(m, self.w_m.weight))
            s = s + F.linear(g, self.w_up.weight)
        return s

    def forward(self, h, cache=None):
        """h: [B, T, d] (or [B,1,d] with cache) final normed hidden states.

        cache (optional, single-token decode): dict with cum_p [B,N], cum_pv [B,N,dim].
        Returns (h_refined, aux dict).
        """
        B, T, _ = h.shape
        if self.training and self.noise > 0:
            h = h + self.noise * torch.randn_like(h)
        if cache is not None:
            pos = cache.get("pos", 0)
            if self.routing == "random":
                p = self.rand_route[pos:pos + 1].unsqueeze(0).expand(B, 1, self.nodes)
            else:
                p = torch.softmax(self.w_r(h[:, 0:1, :]) / self.tau, dim=-1)  # [B,1,N]
            if self.top_k and self.top_k < self.nodes:
                tv, ti = torch.topk(p, self.top_k, dim=-1)
                p = torch.zeros_like(p).scatter_(-1, ti, tv)
                p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-9)
            v = self.w_v(h[:, 0:1, :])  # [B,1,dim]
            pv = p.unsqueeze(-1) * v.unsqueeze(2)  # [B,1,N,dim]
            cum_p = cache["cum_p"] + p[:, 0]
            cum_pv = cache["cum_pv"] + pv[:, 0]
            cache["cum_p"], cache["cum_pv"] = cum_p, cum_pv
            cache["pos"] = pos + 1
            agg = cum_pv / cum_p.clamp_min(1e-6).unsqueeze(-1)  # [B,N,dim]
            s = self.node_init.unsqueeze(0) + self.w_a(agg)  # [B,N,dim]
            for _ in range(self.steps):
                m = s[:, self.nbr_idx, :].mean(dim=2)  # [B,N,dim]
                g = F.silu(F.linear(s, self.w_g.weight) + F.linear(m, self.w_m.weight))
                s = s + F.linear(g, self.w_up.weight)
            corr = (p[:, 0].unsqueeze(-1) * s).sum(dim=1)  # [B,dim]
            h_ref = h[:, 0:1, :] + self.alpha * self.w_o(corr).unsqueeze(1)
            return h_ref, {}
        if self.routing == "random":
            p = self.rand_route[:T].unsqueeze(0).expand(B, T, self.nodes)
        else:
            logits = self.w_r(h) / self.tau
            p = torch.softmax(logits, dim=-1)  # [B,T,N]
        if self.top_k and self.top_k < self.nodes:
            tv, ti = torch.topk(p, self.top_k, dim=-1)
            p = torch.zeros_like(p).scatter_(-1, ti, tv)
            p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        v = self.w_v(h)  # [B,T,dim]
        # causal prefix aggregation of routed token values into node states
        cum_p = p.cumsum(dim=1)  # [B,T,N]
        pv = p.unsqueeze(-1) * v.unsqueeze(2)  # [B,T,N,dim]
        cum_pv = pv.cumsum(dim=1)  # [B,T,N,dim]
        agg = cum_pv / cum_p.clamp_min(1e-6).unsqueeze(-1)  # [B,T,N,dim]
        s = self.node_init.unsqueeze(0).unsqueeze(0) + self.w_a(agg)  # [B,T,N,dim]
        # T synchronous hypercube message-passing steps (per token position)
        for _ in range(self.steps):
            m = s[:, :, self.nbr_idx, :].mean(dim=3)  # [B,T,N,dim]
            g = F.silu(F.linear(s, self.w_g.weight) + F.linear(m, self.w_m.weight))
            s = s + F.linear(g, self.w_up.weight)
        corr = (p.unsqueeze(-1) * s).sum(dim=2)  # [B,T,dim]
        delta = self.w_o(corr)
        h_ref = h + self.alpha * delta
        aux = {}
        if self.training:
            # routing entropy (mean over tokens) and load balance (Switch style, min 0)
            ent = -(p * torch.log(p.clamp_min(1e-9))).sum(dim=-1).mean()
            load = p.mean(dim=(0, 1))  # [N]
            balance = self.nodes * (load * load).sum() - 1.0
            aux = {"route_entropy": ent, "load_balance": balance}
        return h_ref, aux


class TinyLLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = nn.Parameter(torch.ones(cfg.d_model))
        self.lm_head = None
        if not cfg.tie_embeddings:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.refiner = HypercubeRefiner(cfg) if cfg.use_refiner else None
        cos, sin = rope_cos_sin(cfg.max_seq, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.drop = nn.Dropout(float(getattr(cfg, 'dropout', 0.0) or 0.0))
        self.apply(self._init_weights)
        if self.refiner is not None:
            # zero-init the output projection so the refiner starts as identity
            nn.init.zeros_(self.refiner.w_o.weight)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, positions=None, kv_cache=None, attn_mask=None, use_refiner=None, return_aux=False, refiner_cache=None):
        """input_ids: [B,T] int64. With kv_cache (list of [k,v] per layer), T may be 1."""
        x = self.tok_emb(input_ids)
        if self.training and self.cfg.dropout and self.cfg.dropout > 0:
            x = self.drop(x)
        cos, sin = self.rope_cos, self.rope_sin
        for i, blk in enumerate(self.layers):
            x = blk(x, cos, sin, positions=positions,
                    kv_cache=(kv_cache[i] if kv_cache is not None else None),
                    attn_mask=attn_mask, eps=self.cfg.norm_eps)
        h = rms_norm(x, self.norm, self.cfg.norm_eps)
        aux = {}
        if self.refiner is not None and (use_refiner if use_refiner is not None else True):
            h, aux = self.refiner(h, cache=refiner_cache)
        if self.lm_head is None:
            logits = h @ self.tok_emb.weight.t()
        else:
            logits = self.lm_head(h)
        if return_aux:
            return logits, aux
        return logits

    def num_params(self):
        seen = set()
        total = 0
        for p in self.parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            total += p.numel()
        return total


def build_model(cfg: ModelConfig, seed=20261219):
    torch.manual_seed(seed)
    return TinyLLM(cfg)


def load_checkpoint(path, map_location="cpu"):
    ck = torch.load(path, map_location=map_location, weights_only=False)
    cfg = ModelConfig(**ck["config"])
    model = TinyLLM(cfg)
    model.load_state_dict(ck["model"], strict=True)
    return model, cfg, ck
