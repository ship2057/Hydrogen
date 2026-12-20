"""H6-SpatialCache: fixed-window token cache in hypercube cells (no attention/KV).

This is the B-variant: instead of recurrently compressing all cells into a
mean-pooled summary, keep the last W token embeddings in explicit slots and
read them through a positional MLP. State is fixed W*d; old tokens are overwritten.
"""
import torch, torch.nn as nn, torch.nn.functional as F

class H6SpatialCacheLM(nn.Module):
    def __init__(self, vocab=256, window=32, d=64, hid=168):
        super().__init__(); self.window = window; self.d = d
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.randn(window, d) * 0.02)
        self.fc1 = nn.Linear(window * d, hid)
        self.fc2 = nn.Linear(hid, hid)
        self.ln = nn.LayerNorm(hid)
        self.head = nn.Linear(hid, vocab)
    def forward(self, tokens):
        B, L = tokens.shape; W = self.window
        emb = self.tok(tokens)
        pad = torch.zeros(B, W - 1, self.d, device=tokens.device, dtype=emb.dtype)
        padded = torch.cat([pad, emb], dim=1)
        win = padded.unfold(1, W, 1).permute(0, 1, 3, 2)  # B,L,W,d
        x = win + self.pos.unsqueeze(0).unsqueeze(0)
        x = x.reshape(B, L, W * self.d)
        h = F.gelu(self.fc1(x)); h = F.gelu(self.fc2(self.ln(h)))
        return self.head(h)
    def param_count(self): return sum(p.numel() for p in self.parameters())
    def state_bytes(self, dtype_bytes=4): return self.window * self.d * dtype_bytes
