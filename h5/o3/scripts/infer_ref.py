#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Standalone Python reference inference for Hydrogen H2 tiny-LLM .h2m (H2M1).

Loads the self-describing .h2m (manifest + byte-level BPE + float32 weights),
runs the exact forward semantics in SPEC.md (RMSNorm, half-split RoPE, causal
MHA, SwiGLU, tied lm_head, optional causal hypercube refiner) with a KV cache,
and generates greedily / with temperature+top-k.

CLI:
  python infer_ref.py --model ../models/tinyllm_base.h2m --prompt "你是谁" --max-new 128
  python infer_ref.py --model ../models/tinyllm_base.h2m --in tasks.jsonl --out preds.jsonl \
      --max-new 256 --batch-size 32 --greedy
Input JSONL: {"id": ..., "prompt": "..."} (extra fields ignored).
Output JSONL: {"id": ..., "response": "...", "new_tokens": N, "latency_ms": ...}
"""
import argparse
import hashlib
import heapq
import json
import math
import struct
import sys
import time

import torch
import torch.nn.functional as F

MAGIC = b"H2M1"
FIRST_MERGE_ID = 260


# ---------------------------------------------------------------------------
# Tokenizer (byte-level BPE, manifest-defined; identical algorithm to Go spec)
# ---------------------------------------------------------------------------
class ManifestTokenizer:
    def __init__(self, spec):
        assert spec["type"] == "byte_bpe", spec["type"]
        self.spec = spec
        self.merges = spec["merges"]
        self.vocab_size = spec["vocab_size"]
        self.ranks = {(a, b): i for i, (a, b) in enumerate(self.merges)}
        self.byte_offset = spec.get("byte_offset", 4)
        sp = spec["special"]
        self.pad_id, self.bos_id, self.eos_id = sp["pad"], sp["bos"], sp["eos"]
        self._id_bytes = None

    def encode_ids(self, text):
        if not text:
            return []
        ids = [self.byte_offset + b for b in text.encode("utf-8")]
        n = len(ids)
        prev = list(range(-1, n - 1))
        nxt = list(range(1, n + 1))
        nxt[n - 1] = -1
        alive = [True] * n
        val = list(ids)
        ranks = self.ranks
        heap = []

        def push(i):
            j = nxt[i]
            if i >= 0 and j != -1 and alive[i] and alive[j]:
                r = ranks.get((val[i], val[j]))
                if r is not None:
                    heapq.heappush(heap, (r, i))

        for i in range(n - 1):
            push(i)
        while heap:
            r, i = heapq.heappop(heap)
            if not alive[i]:
                continue
            j = nxt[i]
            if j == -1 or not alive[j]:
                continue
            if ranks.get((val[i], val[j])) != r:
                continue
            val[i] = FIRST_MERGE_ID + r
            alive[j] = False
            k = nxt[j]
            nxt[i] = k
            if k != -1:
                prev[k] = i
            push(prev[i])
            push(i)
        out = []
        i = 0
        while i != -1:
            if alive[i]:
                out.append(val[i])
            i = nxt[i]
        return out

    def _build(self):
        if self._id_bytes is not None:
            return
        tbl = [b""] * (FIRST_MERGE_ID + len(self.merges))
        for b in range(256):
            tbl[self.byte_offset + b] = bytes([b])
        for i, (a, b) in enumerate(self.merges):
            tbl[FIRST_MERGE_ID + i] = tbl[a] + tbl[b]
        self._id_bytes = tbl

    def decode(self, ids):
        self._build()
        tbl = self._id_bytes
        return b"".join(tbl[t] if 0 <= t < len(tbl) else b"" for t in ids).decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# .h2m loader
# ---------------------------------------------------------------------------
def load_h2m(path):
    with open(path, "rb") as f:
        data = f.read()
    assert data[:4] == MAGIC, "not an H2M1 file"
    version, manifest_len, weights_len, total_len, dtype = struct.unpack_from("<IIIII", data, 4)
    assert version == 1, version
    assert total_len == len(data), (total_len, len(data))
    assert dtype == 0, "only float32 (dtype=0) supported by this reference"
    mstart, wstart = 64, 64 + manifest_len
    manifest = json.loads(data[mstart:wstart].decode("utf-8"))
    wblob = data[wstart:wstart + weights_len]
    trailer = data[wstart + weights_len:wstart + weights_len + 32]
    assert hashlib.sha256(data[:wstart + weights_len]).digest() == trailer, "trailer sha256 mismatch"
    assert hashlib.sha256(wblob).hexdigest() == manifest["weights_sha256"], "weights sha256 mismatch"
    tensors = {}
    for t in manifest["tensors"]:
        raw = wblob[t["offset"]:t["offset"] + t["nbytes"]]
        arr = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(t["shape"]).clone()
        tensors[t["name"]] = arr
    return manifest, tensors


def rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope_rotate(x, cos, sin):
    """x: [B,H,T,hd]; cos/sin broadcastable to [B,1,T,hd]."""
    half = x.shape[-1] // 2
    rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rot * sin


# ---------------------------------------------------------------------------
# Model forward (exact spec)
# ---------------------------------------------------------------------------
class RefModel:
    def __init__(self, manifest, tensors, device="cpu"):
        self.manifest = manifest
        self.cfg = manifest["config"]
        self.w = {k: v.to(device=device, dtype=torch.float32) for k, v in tensors.items()}
        self.device = device
        c = self.cfg
        self.d = c["d_model"]
        self.H = c["n_heads"]
        self.Hkv = c["n_kv_heads"]
        self.hd = c["head_dim"]
        self.eps = c["norm_eps"]
        self.theta = c["rope_theta"]
        self.max_seq = c["max_seq"]
        self.use_refiner = c.get("use_refiner", False)
        self.hc_nodes = c.get("refiner_nodes", 8)
        self.hc_dim = c.get("refiner_dim", 64)
        self.hc_steps = c.get("refiner_steps", 0)
        self.hc_routing = c.get("refiner_routing", "content")
        self.hc_tau = c.get("refiner_tau", 1.0)
        k = int(round(math.log2(self.hc_nodes)))
        self.nbrs = torch.tensor([[n ^ (1 << b) for b in range(k)] for n in range(self.hc_nodes)],
                                 dtype=torch.long, device=device)
        half = self.hd // 2
        inv = 1.0 / (self.theta ** (torch.arange(0, half, dtype=torch.float32) / half))
        pos = torch.arange(self.max_seq, dtype=torch.float32)
        emb = torch.cat([torch.outer(pos, inv)] * 2, dim=-1)
        self.cos = emb.cos().to(device)
        self.sin = emb.sin().to(device)

    def _ffn(self, x, i):
        p = f"layers.{i}."
        h = rms(x, self.w[p + "ffn_norm"], self.eps)
        gate = h @ self.w[p + "w_gate"].t()
        up = h @ self.w[p + "w_up"].t()
        return x + (F.silu(gate) * up) @ self.w[p + "w_down"].t()

    # ---- refiner ----
    def _refiner_prefill(self, h, mask):
        if not self.use_refiner:
            return h
        c = self.cfg
        B, T, _ = h.shape
        if self.hc_routing == "random":
            local_pos = (mask.long().cumsum(1) - 1).clamp_min(0)  # [B,T]
            rr = self.w["refiner.rand_route"]  # [max_seq, N]
            p = rr[local_pos] * mask.unsqueeze(-1)  # [B,T,N]
        else:
            p = torch.softmax((h @ self.w["refiner.w_r"].t()) / self.hc_tau, dim=-1)
            p = p * mask.unsqueeze(-1)
        v = h @ self.w["refiner.w_v"].t()  # [B,T,dim]
        cum_p = p.cumsum(dim=1)  # [B,T,N]
        pv = p.unsqueeze(-1) * v.unsqueeze(2)  # [B,T,N,dim]
        cum_pv = pv.cumsum(dim=1)
        agg = cum_pv / cum_p.clamp_min(1e-6).unsqueeze(-1)
        s = self.w["refiner.node_init"].unsqueeze(0).unsqueeze(0) + agg @ self.w["refiner.w_a"].t()
        for _ in range(self.hc_steps):
            m = s[:, :, self.nbrs, :].mean(dim=3)
            g = F.silu(s @ self.w["refiner.w_g"].t() + m @ self.w["refiner.w_m"].t())
            s = s + g @ self.w["refiner.w_up"].t()
        corr = (p.unsqueeze(-1) * s).sum(dim=2)
        delta = corr @ self.w["refiner.w_o"].t()
        return h + self.w["refiner.alpha"] * delta

    def _refiner_step(self, h1, rcache, pos_real):
        """h1: [B,1,D]; rcache: {"cum_p":[B,N], "cum_pv":[B,N,dim]}; pos_real: [B] long."""
        if not self.use_refiner:
            return h1
        B = h1.shape[0]
        if self.hc_routing == "random":
            rr = self.w["refiner.rand_route"]
            p = rr[pos_real].unsqueeze(1)  # [B,1,N]
        else:
            p = torch.softmax((h1 @ self.w["refiner.w_r"].t()) / self.hc_tau, dim=-1)  # [B,1,N]
        v = h1 @ self.w["refiner.w_v"].t()  # [B,1,dim]
        pv = p.unsqueeze(-1) * v.unsqueeze(2)  # [B,1,N,dim]
        cum_p = rcache["cum_p"] + p[:, 0]
        cum_pv = rcache["cum_pv"] + pv[:, 0]
        rcache["cum_p"], rcache["cum_pv"] = cum_p, cum_pv
        agg = cum_pv / cum_p.clamp_min(1e-6).unsqueeze(-1)  # [B,N,dim]
        s = self.w["refiner.node_init"].unsqueeze(0) + agg @ self.w["refiner.w_a"].t()
        for _ in range(self.hc_steps):
            m = s[:, self.nbrs, :].mean(dim=2)
            g = F.silu(s @ self.w["refiner.w_g"].t() + m @ self.w["refiner.w_m"].t())
            s = s + g @ self.w["refiner.w_up"].t()
        corr = (p[:, 0].unsqueeze(-1) * s).sum(dim=1)  # [B,dim]
        delta = corr @ self.w["refiner.w_o"].t()
        return h1 + self.w["refiner.alpha"] * delta

    @torch.no_grad()
    def forward_full(self, ids, mask):
        """Convenience: full-sequence forward returning logits [B,L,V] and refiner outputs.
        Used for tests / parity (same math as training model.py)."""
        c = self.cfg
        B, L = ids.shape
        x = self.w["tok_emb"][ids]
        positions = (mask.long().cumsum(1) - 1).clamp_min(0)
        cos = self.cos[positions][:, None, :, :]
        sin = self.sin[positions][:, None, :, :]
        keep = torch.ones((L, L), dtype=torch.bool, device=self.device).tril()
        keep = keep[None, None, :, :] & mask[:, None, None, :].to(torch.bool)
        additive = torch.zeros((B, 1, L, L), dtype=torch.float32, device=self.device).masked_fill(~keep, -1e9)
        for i in range(c["n_layers"]):
            p = f"layers.{i}."
            h = rms(x, self.w[p + "attn_norm"], self.eps)
            q = (h @ self.w[p + "wq"].t()).view(B, L, self.H, self.hd).transpose(1, 2)
            k = (h @ self.w[p + "wk"].t()).view(B, L, self.Hkv, self.hd).transpose(1, 2)
            v = (h @ self.w[p + "wv"].t()).view(B, L, self.Hkv, self.hd).transpose(1, 2)
            q = rope_rotate(q, cos, sin)
            k = rope_rotate(k, cos, sin)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=additive, scale=1.0 / math.sqrt(self.hd))
            o = o.transpose(1, 2).reshape(B, L, self.H * self.hd)
            x = x + o @ self.w[p + "wo"].t()
            x = self._ffn(x, i)
        h = rms(x, self.w["norm"], self.eps)
        if self.use_refiner:
            if self.hc_routing == "random":
                local_pos = (mask.long().cumsum(1) - 1).clamp_min(0)
                p = self.w["refiner.rand_route"][local_pos] * mask.unsqueeze(-1)
            else:
                p = torch.softmax((h @ self.w["refiner.w_r"].t()) / self.hc_tau, dim=-1) * mask.unsqueeze(-1)
            vv = h @ self.w["refiner.w_v"].t()
            cum_p = p.cumsum(dim=1)
            cum_pv = (p.unsqueeze(-1) * vv.unsqueeze(2)).cumsum(dim=1)
            agg = cum_pv / cum_p.clamp_min(1e-6).unsqueeze(-1)
            s = self.w["refiner.node_init"].unsqueeze(0).unsqueeze(0) + agg @ self.w["refiner.w_a"].t()
            for _ in range(self.hc_steps):
                m = s[:, :, self.nbrs, :].mean(dim=3)
                g = F.silu(s @ self.w["refiner.w_g"].t() + m @ self.w["refiner.w_m"].t())
                s = s + g @ self.w["refiner.w_up"].t()
            corr = (p.unsqueeze(-1) * s).sum(dim=2)
            h = h + self.w["refiner.alpha"] * (corr @ self.w["refiner.w_o"].t())
        return h @ self.w["tok_emb"].t()

    def _prefill_state(self, ids, mask):
        """Prefill returning caches needed for cached decoding (exact same math)."""
        c = self.cfg
        B, L = ids.shape
        x = self.w["tok_emb"][ids]
        positions = (mask.long().cumsum(1) - 1).clamp_min(0)
        cos = self.cos[positions][:, None, :, :]
        sin = self.sin[positions][:, None, :, :]
        keep = torch.ones((L, L), dtype=torch.bool, device=self.device).tril()
        keep = keep[None, None, :, :] & mask[:, None, None, :].to(torch.bool)
        additive = torch.zeros((B, 1, L, L), dtype=torch.float32, device=self.device).masked_fill(~keep, -1e9)
        kv = []
        for i in range(c["n_layers"]):
            p = f"layers.{i}."
            h = rms(x, self.w[p + "attn_norm"], self.eps)
            q = (h @ self.w[p + "wq"].t()).view(B, L, self.H, self.hd).transpose(1, 2)
            k = (h @ self.w[p + "wk"].t()).view(B, L, self.Hkv, self.hd).transpose(1, 2)
            v = (h @ self.w[p + "wv"].t()).view(B, L, self.Hkv, self.hd).transpose(1, 2)
            q = rope_rotate(q, cos, sin)
            k = rope_rotate(k, cos, sin)
            kv.append({"k": k, "v": v})
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=additive, scale=1.0 / math.sqrt(self.hd))
            o = o.transpose(1, 2).reshape(B, L, self.H * self.hd)
            x = x + o @ self.w[p + "wo"].t()
            x = self._ffn(x, i)
        h = rms(x, self.w["norm"], self.eps)
        rcache = None
        if self.use_refiner:
            if self.hc_routing == "random":
                local_pos = (mask.long().cumsum(1) - 1).clamp_min(0)
                p = self.w["refiner.rand_route"][local_pos] * mask.unsqueeze(-1)
            else:
                p = torch.softmax((h @ self.w["refiner.w_r"].t()) / self.hc_tau, dim=-1) * mask.unsqueeze(-1)
            vv = h @ self.w["refiner.w_v"].t()
            cum_p = p.cumsum(dim=1)
            cum_pv = (p.unsqueeze(-1) * vv.unsqueeze(2)).cumsum(dim=1)
            agg = cum_pv / cum_p.clamp_min(1e-6).unsqueeze(-1)
            s = self.w["refiner.node_init"].unsqueeze(0).unsqueeze(0) + agg @ self.w["refiner.w_a"].t()
            for _ in range(self.hc_steps):
                m = s[:, :, self.nbrs, :].mean(dim=3)
                g = F.silu(s @ self.w["refiner.w_g"].t() + m @ self.w["refiner.w_m"].t())
                s = s + g @ self.w["refiner.w_up"].t()
            corr = (p.unsqueeze(-1) * s).sum(dim=2)
            h = h + self.w["refiner.alpha"] * (corr @ self.w["refiner.w_o"].t())
            rcache = {"cum_p": cum_p[:, -1], "cum_pv": cum_pv[:, -1]}
        return h[:, -1, :], kv, rcache

    @torch.no_grad()
    def step(self, ids, state, logits_only=True):
        """One cached decode step. ids: [B] long. Updates state in place; returns logits [B,V]."""
        c = self.cfg
        B = ids.shape[0]
        x = self.w["tok_emb"][ids].unsqueeze(1)  # [B,1,D]
        pos_real = state["pos_real"]  # [B]
        cos = self.cos[pos_real][:, None, None, :]  # [B,1,1,hd]
        sin = self.sin[pos_real][:, None, None, :]
        old_mask = state["mask"]  # [B,L]
        new_mask = torch.cat([old_mask, torch.ones((B, 1), dtype=torch.bool, device=self.device)], dim=1)
        for i in range(c["n_layers"]):
            p = f"layers.{i}."
            h = rms(x, self.w[p + "attn_norm"], self.eps)
            q = (h @ self.w[p + "wq"].t()).view(B, 1, self.H, self.hd).transpose(1, 2)
            k = (h @ self.w[p + "wk"].t()).view(B, 1, self.Hkv, self.hd).transpose(1, 2)
            v = (h @ self.w[p + "wv"].t()).view(B, 1, self.Hkv, self.hd).transpose(1, 2)
            q = rope_rotate(q, cos, sin)
            k = rope_rotate(k, cos, sin)
            ck = state["kv"][i]
            ck["k"] = torch.cat([ck["k"], k], dim=2)
            ck["v"] = torch.cat([ck["v"], v], dim=2)
            scores = torch.matmul(q, ck["k"].transpose(-2, -1)) / math.sqrt(self.hd)
            scores = scores + (1.0 - new_mask[:, None, None, :].to(q.dtype)) * -1e9
            attn = torch.softmax(scores, dim=-1)
            o = torch.matmul(attn, ck["v"]).transpose(1, 2).reshape(B, 1, self.H * self.hd)
            x = x + o @ self.w[p + "wo"].t()
            x = self._ffn(x, i)
        h = rms(x, self.w["norm"], self.eps)  # [B,1,D]
        if self.use_refiner:
            if self.hc_routing == "random":
                p = self.w["refiner.rand_route"][pos_real].unsqueeze(1)  # [B,1,N]
            else:
                p = torch.softmax((h @ self.w["refiner.w_r"].t()) / self.hc_tau, dim=-1)
            vv = h @ self.w["refiner.w_v"].t()
            rcache = state["rcache"]
            cum_p = rcache["cum_p"] + p[:, 0]
            cum_pv = rcache["cum_pv"] + (p[:, 0].unsqueeze(-1) * vv[:, 0].unsqueeze(1))
            rcache["cum_p"], rcache["cum_pv"] = cum_p, cum_pv
            agg = cum_pv / cum_p.clamp_min(1e-6).unsqueeze(-1)
            s = self.w["refiner.node_init"].unsqueeze(0) + agg @ self.w["refiner.w_a"].t()
            for _ in range(self.hc_steps):
                m = s[:, self.nbrs, :].mean(dim=2)
                g = F.silu(s @ self.w["refiner.w_g"].t() + m @ self.w["refiner.w_m"].t())
                s = s + g @ self.w["refiner.w_up"].t()
            corr = (p[:, 0].unsqueeze(-1) * s).sum(dim=1)
            h = h + (self.w["refiner.alpha"] * (corr @ self.w["refiner.w_o"].t())).unsqueeze(1)
        state["mask"] = new_mask
        state["pos_real"] = pos_real + 1
        return (h[:, 0, :] @ self.w["tok_emb"].t())

    @torch.no_grad()
    def generate(self, prompts, max_new=256, greedy=True, temperature=1.0, top_k=0, seed=20261219, tok=None,
                 repetition_penalty=1.0, no_repeat_ngram_size=0, stop_strings=None):
        """prompts: list of token-id lists (already with BOS). Returns list of generated id lists.

        repetition_penalty: CTI-style on GENERATED tokens only (prompt/context not penalized).
        no_repeat_ngram_size: ban next token completing a repeated n-gram within GENERATED tokens only.
        stop_strings: check on decoded GENERATED text; pop tokens until stop absent, then finish.
        Order per step: raw logits -> repetition penalty -> ngram ban -> top-k/argmax -> EOS -> append -> stop check.
        """
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        Bn = len(prompts)
        lens = [len(p) for p in prompts]
        Lmax = max(lens)
        ids = torch.full((Bn, Lmax), tok.pad_id, dtype=torch.long, device=self.device)
        mask = torch.zeros((Bn, Lmax), dtype=torch.float32, device=self.device)
        for i, p in enumerate(prompts):
            ids[i, Lmax - len(p):] = torch.tensor(p, dtype=torch.long)
            mask[i, Lmax - len(p):] = 1.0
        last_h, kv, rcache = self._prefill_state(ids, mask)
        state = {"kv": kv, "rcache": rcache, "mask": mask.to(torch.bool),
                 "pos_real": mask.long().sum(1)}
        logits = last_h @ self.w["tok_emb"].t()
        outs = [[] for _ in range(Bn)]
        finished = [False] * Bn
        max_steps = min(max_new, self.max_seq - ids.shape[1])
        next_ids = None
        for step in range(max_steps):
            if step == 0:
                cur_logits = logits
            else:
                cur_logits = self.step(next_ids, state)
            lg = cur_logits
            if repetition_penalty != 1.0 or (no_repeat_ngram_size and no_repeat_ngram_size > 0):
                lg = cur_logits.float().clone()
                if repetition_penalty != 1.0:
                    for i in range(Bn):
                        if finished[i] or not outs[i]:
                            continue
                        ids_u = torch.tensor(sorted(set(outs[i])), dtype=torch.long, device=lg.device)
                        vals = lg[i, ids_u]
                        lg[i, ids_u] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
                if no_repeat_ngram_size and no_repeat_ngram_size > 0:
                    N = int(no_repeat_ngram_size)
                    for i in range(Bn):
                        out = outs[i]
                        if finished[i] or len(out) < N - 1:
                            continue
                        banned = set()
                        if N == 1:
                            banned = set(out)
                        else:
                            prefix = tuple(out[-(N - 1):])
                            for j in range(0, len(out) - N + 1):
                                if tuple(out[j:j + N - 1]) == prefix:
                                    banned.add(out[j + N - 1])
                        if banned:
                            lg[i, torch.tensor(sorted(banned), dtype=torch.long, device=lg.device)] = float("-inf")
            if greedy:
                nxt = torch.argmax(lg, dim=-1)
            else:
                lg = lg.float() / max(1e-6, temperature)
                if top_k and top_k > 0:
                    k = min(top_k, lg.shape[-1])
                    vals, idx = torch.topk(lg, k, dim=-1)
                    probs = torch.softmax(vals, dim=-1)
                    pick = torch.multinomial(probs.cpu(), 1, generator=gen).to(lg.device)
                    nxt = idx.gather(-1, pick).squeeze(-1)
                else:
                    probs = torch.softmax(lg, dim=-1)
                    nxt = torch.multinomial(probs.cpu(), 1, generator=gen).to(lg.device).squeeze(-1)
            nxt_list = nxt.tolist()
            any_live = False
            for i in range(Bn):
                if finished[i]:
                    nxt_list[i] = tok.eos_id
                    continue
                t = nxt_list[i]
                if t == tok.eos_id:
                    finished[i] = True
                else:
                    outs[i].append(t)
                    if stop_strings:
                        txt = tok.decode(outs[i])
                        if any((st and st in txt) for st in stop_strings):
                            while outs[i] and any((st and st in tok.decode(outs[i])) for st in stop_strings):
                                outs[i].pop()
                            finished[i] = True
                            continue
                    any_live = True
            # stop early if all finished
            if all(finished):
                break
            if step + 1 >= max_steps:
                break
            next_ids = torch.tensor(nxt_list, dtype=torch.long, device=self.device)
        return outs


def load_model(path, device="cpu"):
    manifest, tensors = load_h2m(path)
    tok = ManifestTokenizer(manifest["tokenizer"])
    model = RefModel(manifest, tensors, device=device)
    return manifest, tok, model


def parse_stop_strings(s):
    """Parse stop strings: JSON list (preferred) or '||'-separated; empty -> []."""
    if s is None:
        return []
    if isinstance(s, (list, tuple)):
        return [str(x) for x in s if str(x)]
    s = str(s)
    if not s.strip():
        return []
    s = s.strip()
    if s.startswith("["):
        v = json.loads(s)
        return [str(x) for x in v if str(x)]
    return [x for x in s.split("||") if x]


def generate_texts(model, tok, prompts, max_new=256, batch_size=32, greedy=True, temperature=1.0, top_k=0, seed=20261219,
                   repetition_penalty=1.0, no_repeat_ngram_size=0, stop_strings=None):
    """Prompts are raw text; prepends BOS. Returns (texts, new_token_counts)."""
    results = [None] * len(prompts)
    counts = [0] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    t0 = time.time()
    for bi in range(0, len(order), batch_size):
        idxs = order[bi:bi + batch_size]
        enc = [[tok.bos_id] + tok.encode_ids(prompts[i]) for i in idxs]
        # keep BOS + tail of over-long prompts; generation is capped at max_seq - Lmax
        budget = max(64, model.max_seq - 128)
        fixed = []
        for e in enc:
            if len(e) > budget:
                e = [tok.bos_id] + e[-(budget - 1):]
            fixed.append(e)
        enc = fixed
        outs = model.generate(enc, max_new=max_new, greedy=greedy, temperature=temperature, top_k=top_k, seed=seed + bi, tok=tok,
                              repetition_penalty=repetition_penalty, no_repeat_ngram_size=no_repeat_ngram_size,
                              stop_strings=stop_strings)
        for j, i in enumerate(idxs):
            results[i] = tok.decode(outs[j])
            counts[i] = len(outs[j])
    dt = time.time() - t0
    return results, counts, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--in", dest="inp", default=None, help="input JSONL with {id, prompt}")
    ap.add_argument("--prompt", default=None, help="single prompt mode")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--greedy", action="store_true", default=True)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--print-samples", type=int, default=0)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--no-repeat-ngram", type=int, default=0)
    ap.add_argument("--stop-strings", default="", help="JSON list or || separated; default empty")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    manifest, tok, model = load_model(args.model, device=args.device)
    info = {"model": args.model, "variant": manifest.get("variant"), "params": manifest.get("params"),
            "use_refiner": manifest["config"].get("use_refiner"), "refiner_steps": manifest["config"].get("refiner_steps"),
            "refiner_routing": manifest["config"].get("refiner_routing"), "greedy": args.greedy,
            "temperature": args.temperature, "top_k": args.top_k, "max_new": args.max_new,
            "repetition_penalty": args.repetition_penalty, "no_repeat_ngram": args.no_repeat_ngram,
            "stop_strings": parse_stop_strings(args.stop_strings)}
    if args.prompt is not None:
        t0 = time.time()
        texts, counts, dt = generate_texts(model, tok, [args.prompt], max_new=args.max_new, batch_size=1,
                                            greedy=args.greedy, temperature=args.temperature, top_k=args.top_k, seed=args.seed,
                                            repetition_penalty=args.repetition_penalty, no_repeat_ngram_size=args.no_repeat_ngram,
                                            stop_strings=parse_stop_strings(args.stop_strings))
        print(json.dumps({**info, "prompt": args.prompt, "response": texts[0], "new_tokens": counts[0],
                          "latency_ms": round((time.time() - t0) * 1000, 1)}, ensure_ascii=False, indent=2))
        return
    if not args.inp or not args.out:
        ap.error("need --in and --out, or --prompt")
    rows = []
    with open(args.inp, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            rows.append(ex)
            if args.limit and len(rows) >= args.limit:
                break
    prompts = [r.get("prompt", r.get("input", r.get("text", ""))) for r in rows]
    t0 = time.time()
    texts, counts, dt = generate_texts(model, tok, prompts, max_new=args.max_new, batch_size=args.batch_size,
                                       greedy=args.greedy, temperature=args.temperature, top_k=args.top_k, seed=args.seed,
                                       repetition_penalty=args.repetition_penalty, no_repeat_ngram_size=args.no_repeat_ngram,
                                       stop_strings=parse_stop_strings(args.stop_strings))
    per = dt / max(1, len(rows))
    with open(args.out, "w", encoding="utf-8") as f:
        for r, text, cnt in zip(rows, texts, counts):
            rid = r.get("id", None)
            f.write(json.dumps({"id": rid, "response": text, "new_tokens": cnt,
                                "latency_ms": round(per * 1000, 2)}, ensure_ascii=False) + "\n")
    summary = {**info, "n": len(rows), "elapsed_s": round(dt, 2), "batch_size": args.batch_size,
               "avg_new_tokens": round(sum(counts) / max(1, len(counts)), 1),
               "device": args.device, "out": args.out}
    print(json.dumps(summary, ensure_ascii=False))
    if args.print_samples:
        for r, text in list(zip(rows, texts))[: args.print_samples]:
            print("PROMPT:", r.get("prompt", "")[:160].replace("\n", "\\n"))
            print("OUT:", text[:300].replace("\n", "\\n"))
            print("---")


if __name__ == "__main__":
    main()
