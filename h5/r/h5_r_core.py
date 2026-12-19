#!/usr/bin/env python3
"""H5-R: new small Transformer seq2seq router (d=128, 2 encoder + 2 decoder layers).

Maps a natural-language register prompt to:
  mode='program': a K=4 program, emitted as 12 tokens [op,target,arg] x 4
  mode='direct' : baseline that answers directly with the 4 final register values (no H5-S)
All weights are new/random; no H3/H4 checkpoints are loaded.
"""
import math
import torch
import torch.nn as nn
import data_gen as D

NEG_INF = -1e9

def allowed_output_mask(mode, device=None):
    """Boolean [steps, OUT_VOCAB]: which output ids are legal at each decoder step."""
    if mode == 'program':
        steps = 13
        mask = torch.zeros(steps, D.OUT_VOCAB, dtype=torch.bool, device=device)
        for s in range(12):
            k = 4 if (s % 3) != 2 else 16
            mask[s, :k] = True
        mask[12, D.OUT_EOS] = True
        return mask
    if mode == 'direct':
        steps = 5
        mask = torch.zeros(steps, D.OUT_VOCAB, dtype=torch.bool, device=device)
        for s in range(4):
            mask[s, :16] = True
        mask[4, D.OUT_EOS] = True
        return mask
    raise ValueError(mode)

def out_len(mode):
    return 13 if mode == 'program' else 5

class H5RSeq2Seq(nn.Module):
    def __init__(self, src_vocab, d=128, enc_layers=2, dec_layers=2, nhead=4,
                 ffn=256, dropout=0.1, max_src=256, max_tgt=32, mode='program'):
        super().__init__()
        assert d % nhead == 0
        self.mode = mode
        self.d = d
        self.src_vocab = src_vocab
        self.src_emb = nn.Embedding(src_vocab, d, padding_idx=D.PAD_ID)
        self.src_pos = nn.Embedding(max_src, d)
        self.tgt_emb = nn.Embedding(D.OUT_VOCAB, d, padding_idx=D.OUT_PAD)
        self.tgt_pos = nn.Embedding(max_tgt, d)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=nhead, dim_feedforward=ffn, dropout=dropout,
            activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=enc_layers, enable_nested_tensor=False)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d, nhead=nhead, dim_feedforward=ffn, dropout=dropout,
            activation='gelu', batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=dec_layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, D.OUT_VOCAB)
        self._mask_cache = {}

    def config(self):
        return dict(mode=self.mode, d=self.d, src_vocab=self.src_vocab,
                    enc_layers=len(self.encoder.layers),
                    dec_layers=len(self.decoder.layers),
                    nhead=self.encoder.layers[0].self_attn.num_heads,
                    ffn=self.encoder.layers[0].linear1.out_features)

    def encode(self, src_ids, src_lens):
        B, L = src_ids.shape
        dev = src_ids.device
        pos = torch.arange(L, device=dev)[None, :]
        x = self.src_emb(src_ids) + self.src_pos(pos)
        pad_mask = pos >= src_lens[:, None]
        memory = self.encoder(x, src_key_padding_mask=pad_mask)
        return memory, pad_mask

    def decode(self, memory, pad_mask, tgt_in):
        B, T = tgt_in.shape
        dev = tgt_in.device
        y = self.tgt_emb(tgt_in) + self.tgt_pos(torch.arange(T, device=dev)[None, :])
        causal = torch.triu(torch.full((T, T), NEG_INF, device=dev), diagonal=1)
        out = self.decoder(y, memory, tgt_mask=causal,
                           memory_key_padding_mask=pad_mask)
        return self.head(self.norm(out))

    def forward(self, src_ids, src_lens, tgt_in):
        memory, pad_mask = self.encode(src_ids, src_lens)
        return self.decode(memory, pad_mask, tgt_in)

    def _allowed(self, dev):
        key = str(dev)
        if key not in self._mask_cache:
            self._mask_cache[key] = allowed_output_mask(self.mode, dev)
        return self._mask_cache[key]

    @torch.no_grad()
    def generate(self, src_ids, src_lens, return_logits=False):
        self.eval()
        dev = src_ids.device
        B = src_ids.shape[0]
        memory, pad_mask = self.encode(src_ids, src_lens)
        allowed = self._allowed(dev)
        steps = out_len(self.mode)
        dec_in = torch.full((B, 1), D.OUT_BOS, dtype=torch.long, device=dev)
        outs = []
        for s in range(steps):
            logits = self.decode(memory, pad_mask, dec_in)[:, -1]
            logits = logits.masked_fill(~allowed[s][None, :], NEG_INF)
            tok = logits.argmax(-1)
            outs.append(tok)
            if s < steps - 1:
                dec_in = torch.cat([dec_in, tok[:, None]], dim=1)
        return torch.stack(outs, dim=1)
