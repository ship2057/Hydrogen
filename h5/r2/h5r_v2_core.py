#!/usr/bin/env python3
"""H5-R v2 core: new small Transformer seq2seq router (from scratch, no H3/H4 weights).

Maps a natural-language prompt to H5-S v2 task tokens:
  count_char:  count_char|text|target
  register  :  register|init=8 vals|program=[(op,reg,arg),...] (K 1..16)
Decoder emits constrained route tokens; no answer is ever emitted.
"""
import math
import torch
import torch.nn as nn
import data_gen_v2 as D

NEG_INF = -1e9
CHAR_IDS = list(D.CHAR_TO_OUT.values())
VALUE_IDS = list(D.VALUE_TO_OUT.values())
OP_IDS = list(D.OP_TO_OUT.values())
REG_IDS = list(D.REG_TO_OUT.values())
MAX_TEXT_OUT = 32
MAX_ROUTE_TOKENS = 64

def allowed_next(prefix):
    """Allowed output token ids given generated prefix (state-machine constraints)."""
    if len(prefix) == 0:
        return [D.OUT_T_COUNT, D.OUT_T_REG]
    t0 = prefix[0]
    if t0 == D.OUT_T_COUNT:
        if len(prefix) == 1:
            return [D.OUT_SEP]
        try:
            j = prefix.index(D.OUT_SEP, 2)
        except ValueError:
            j = None
        if j is None:
            tl = len(prefix) - 2
            if tl == 0: return CHAR_IDS
            if tl < MAX_TEXT_OUT: return CHAR_IDS + [D.OUT_SEP]
            return [D.OUT_SEP]
        after = len(prefix) - (j + 1)
        if after == 0: return CHAR_IDS
        if after == 1: return [D.OUT_EOS]
        return [D.OUT_EOS]
    if t0 == D.OUT_T_REG:
        n = len(prefix) - 1
        if n < 8: return VALUE_IDS
        if n == 8: return [D.OUT_SEP]
        m = len(prefix) - 10
        k, rem = divmod(m, 3)
        if rem == 0:
            if k >= D.KMAX: return [D.OUT_EOS]
            return OP_IDS + ([D.OUT_EOS] if k >= 1 else [])
        if rem == 1: return REG_IDS
        return VALUE_IDS
    return [D.OUT_EOS]

class H5RSeq2Seq(nn.Module):
    def __init__(self, src_vocab, d=128, enc_layers=2, dec_layers=2, nhead=4,
                 ffn=256, dropout=0.1, max_src=256, max_tgt=64):
        super().__init__()
        assert d % nhead == 0
        self.d = d; self.src_vocab = src_vocab
        self.src_emb = nn.Embedding(src_vocab, d, padding_idx=D.PAD_ID)
        self.src_pos = nn.Embedding(max_src, d)
        self.tgt_emb = nn.Embedding(D.OUT_VOCAB, d, padding_idx=D.OUT_PAD)
        self.tgt_pos = nn.Embedding(max_tgt, d)
        enc_layer = nn.TransformerEncoderLayer(d_model=d, nhead=nhead, dim_feedforward=ffn, dropout=dropout,
                                               activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_layers, enable_nested_tensor=False)
        dec_layer = nn.TransformerDecoderLayer(d_model=d, nhead=nhead, dim_feedforward=ffn, dropout=dropout,
                                               activation='gelu', batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=dec_layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, D.OUT_VOCAB)
        # pointer/copy head: copy content chars (c:x) and values 0..15 (n:k) from the prompt
        self.copy_d = 128
        self.copy_q = nn.Linear(d, self.copy_d)
        self.copy_k = nn.Linear(d, self.copy_d)
        self.gen_gate = nn.Linear(2 * d, 1)
        self.register_buffer('copy_map', torch.tensor(D.COPY_MAP, dtype=torch.long))
        self._causal = {}

    def config(self):
        return dict(d=self.d, src_vocab=self.src_vocab, enc_layers=len(self.encoder.layers),
                    dec_layers=len(self.decoder.layers),
                    nhead=self.encoder.layers[0].self_attn.num_heads,
                    ffn=self.encoder.layers[0].linear1.out_features,
                    out_vocab=D.OUT_VOCAB, max_src=self.src_pos.num_embeddings,
                    max_tgt=self.tgt_pos.num_embeddings, copy=True, copy_d=self.copy_d)

    def encode(self, src_ids, src_lens):
        B, L = src_ids.shape; dev = src_ids.device
        pos = torch.arange(L, device=dev)[None, :]
        x = self.src_emb(src_ids) + self.src_pos(pos)
        pad_mask = pos >= src_lens[:, None]
        memory = self.encoder(x, src_key_padding_mask=pad_mask)
        return memory, pad_mask

    def _decode_hidden(self, memory, pad_mask, tgt_in):
        B, T = tgt_in.shape; dev = tgt_in.device
        y = self.tgt_emb(tgt_in) + self.tgt_pos(torch.arange(T, device=dev)[None, :])
        key = (T, str(dev))
        if key not in self._causal:
            self._causal[key] = torch.triu(torch.full((T, T), NEG_INF, device=dev), diagonal=1)
        out = self.decoder(y, memory, tgt_mask=self._causal[key], memory_key_padding_mask=pad_mask)
        h = self.norm(out)
        return self.head(h), h

    def _combine(self, gen_logits, h, memory, pad_mask, src_map):
        """Pointer-generator: mix vocabulary logits with copy distribution over source tokens."""
        B, T, V = gen_logits.shape; L = memory.shape[1]; dev = gen_logits.device
        q = self.copy_q(h)                         # B,T,dc
        k = self.copy_k(memory)                    # B,L,dc
        scores = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.copy_d)
        scores = scores.masked_fill(pad_mask[:, None, :], NEG_INF)
        attn = torch.softmax(scores, dim=-1)       # B,T,L
        ctx = torch.bmm(attn, memory)              # B,T,d
        gate = torch.sigmoid(self.gen_gate(torch.cat([h, ctx], dim=-1))).clamp(1e-4, 1.0 - 1e-4)  # B,T,1
        gen_logp = torch.log_softmax(gen_logits, dim=-1)
        copy_probs = torch.zeros(B, T, V, device=dev, dtype=gen_logits.dtype)
        valid = (src_map >= 0).to(gen_logits.dtype)  # B,L
        idx = src_map.clamp(min=0)[:, None, :].expand(B, T, L)
        copy_probs.scatter_add_(2, idx, attn * valid[:, None, :])
        copy_logp = torch.log(copy_probs + 1e-12)
        return torch.logaddexp(gen_logp + torch.log(gate), copy_logp + torch.log(1.0 - gate))

    def forward(self, src_ids, src_lens, tgt_in, src_map=None):
        memory, pad_mask = self.encode(src_ids, src_lens)
        gen_logits, h = self._decode_hidden(memory, pad_mask, tgt_in)
        if src_map is None:
            src_map = self.copy_map[src_ids]
        return self._combine(gen_logits, h, memory, pad_mask, src_map)

    @torch.no_grad()
    def generate(self, src_ids, src_lens, max_steps=MAX_ROUTE_TOKENS):
        """Constrained greedy decoding. Returns list of generated token lists (each ends at EOS)."""
        self.eval()
        B = src_ids.shape[0]; dev = src_ids.device
        memory, pad_mask = self.encode(src_ids, src_lens)
        src_map = self.copy_map[src_ids]
        histories = [[] for _ in range(B)]; done = [False] * B
        dec_in = torch.full((B, 1), D.OUT_BOS, dtype=torch.long, device=dev)
        for s in range(max_steps):
            gen_logits, h = self._decode_hidden(memory, pad_mask, dec_in)
            final = self._combine(gen_logits, h, memory, pad_mask, src_map)
            logits = final[:, -1].clone()
            mask = torch.zeros((B, D.OUT_VOCAB), dtype=torch.bool, device=dev)
            for b in range(B):
                if done[b]:
                    mask[b, D.OUT_EOS] = True
                else:
                    al = allowed_next(histories[b])
                    mask[b, al] = True
            logits = logits.masked_fill(~mask, NEG_INF)
            tok = logits.argmax(-1)
            for b in range(B):
                if not done[b]:
                    histories[b].append(int(tok[b]))
                    if int(tok[b]) == D.OUT_EOS:
                        done[b] = True
            if all(done): break
            if s < max_steps - 1:
                dec_in = torch.cat([dec_in, tok[:, None]], dim=1)
        return histories