"""Small causal Transformer baseline for H6-LM comparison (not the main model)."""
import torch, torch.nn as nn

class TinyTransformerLM(nn.Module):
    def __init__(self, vocab=256, d=128, nhead=4, n_layers=2, ff=320, max_len=128):
        super().__init__(); self.max_len = max_len
        self.tok = nn.Embedding(vocab, d); self.pos = nn.Embedding(max_len, d)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d_model=d, nhead=nhead, dim_feedforward=ff, dropout=0.0, activation="gelu", batch_first=True, norm_first=True) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d); self.head = nn.Linear(d, vocab)
    def forward(self, tokens):
        B, L = tokens.shape; assert L <= self.max_len
        x = self.tok(tokens) + self.pos(torch.arange(L, device=tokens.device)).unsqueeze(0)
        mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=tokens.device), diagonal=1)
        for layer in self.layers: x = layer(x, src_mask=mask)
        return self.head(self.ln(x))
    def param_count(self): return sum(p.numel() for p in self.parameters())
