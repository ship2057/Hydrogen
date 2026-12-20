"""Small GRU baseline (fixed-state RNN, no attention/KV) for H6-LM comparison."""
import torch, torch.nn as nn

class TinyGRULM(nn.Module):
    def __init__(self, vocab=256, d=128, hidden=168, n_layers=2):
        super().__init__(); self.tok = nn.Embedding(vocab, d); self.gru = nn.GRU(d, hidden, num_layers=n_layers, batch_first=True); self.ln = nn.LayerNorm(hidden); self.head = nn.Linear(hidden, vocab)
    def forward(self, tokens):
        x = self.tok(tokens); y, _ = self.gru(x); return self.head(self.ln(y))
    def param_count(self): return sum(p.numel() for p in self.parameters())

