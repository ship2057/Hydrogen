"""H6-LM v0.1: a non-attention, fixed-state byte language model.

- State is a true Q7 hypercube (128 cells, 7 XOR neighbours, diameter 7).
- Each token updates every cell with local messages (no attention, no KV).
- H6-R: byte tokenizer; H6-S: hypercube cell state; H6-O: learned token head.
- Recurrent state persists across tokens; state size is fixed.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class H6LM(nn.Module):
    def __init__(self, vocab=256, n_cells=128, d=128, hid=256, steps=2):
        super().__init__()
        assert n_cells == 128
        self.vocab = vocab; self.n_cells = n_cells; self.d = d; self.hid = hid; self.steps = steps
        adj = [[i ^ (1 << k) for k in range(7)] for i in range(n_cells)]
        self.register_buffer("adj", torch.tensor(adj, dtype=torch.long))
        self.token_emb = nn.Embedding(vocab, d)
        self.cell_pos = nn.Parameter(torch.randn(n_cells, d) * 0.02)
        self.fc1 = nn.Linear(4 * d, hid)
        self.fc2 = nn.Linear(hid, hid)
        self.ln = nn.LayerNorm(hid)
        self.cand = nn.Linear(hid, d)
        self.gate = nn.Linear(hid, d)
        self.skip_h = nn.Linear(d, d)
        self.skip_m = nn.Linear(d, d)
        self.skip_u = nn.Linear(d, d)
        self.head_ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def _step(self, h, u):
        # h: [B,N,D], u: [B,D]; msg: mean of 7 Q7 neighbours (no attention)
        msg = h[:, self.adj, :].mean(dim=2)
        pos = self.cell_pos.unsqueeze(0).expand(h.shape[0], -1, -1)
        x = torch.cat([h, msg, u.unsqueeze(1).expand(-1, self.n_cells, -1), pos], dim=-1)
        hidden = F.gelu(self.fc1(x))
        hidden = F.gelu(self.fc2(self.ln(hidden)))
        pre = self.cand(hidden) + self.skip_h(h) + self.skip_m(msg) + self.skip_u(u).unsqueeze(1)
        cand = torch.tanh(pre)
        gate = torch.sigmoid(self.gate(hidden))
        return (1.0 - gate) * h + gate * cand

    def forward(self, tokens, state=None, return_state=False):
        # tokens: [B,L] byte ids; returns logits [B,L,V], final fixed state
        B, L = tokens.shape
        if state is None:
            h = torch.zeros(B, self.n_cells, self.d, device=tokens.device, dtype=self.token_emb.weight.dtype)
        else:
            h = state
        outs = []
        for t in range(L):
            u = self.token_emb(tokens[:, t])
            for _ in range(self.steps):
                h = self._step(h, u)
            pooled = h.mean(dim=1)
            outs.append(self.head(self.head_ln(pooled)))
        logits = torch.stack(outs, dim=1)
        if return_state: return logits, h
        return logits

    @torch.no_grad()
    def generate(self, prompt: bytes, n_bytes: int = 160, temperature: float = 0.8, top_k: int = 64, seed: int = 0):
        self.eval(); g = torch.Generator(device=next(self.parameters()).device); g.manual_seed(seed)
        x = torch.tensor(list(prompt), dtype=torch.long, device=next(self.parameters()).device).unsqueeze(0)
        logits, h = self.forward(x, return_state=True)
        last = logits[:, -1, :]
        out = bytearray(prompt)
        for _ in range(n_bytes):
            z = last / max(temperature, 1e-6)
            if top_k > 0:
                vals, idx = torch.topk(z, min(top_k, z.shape[-1]), dim=-1)
                probs = torch.softmax(vals, dim=-1)
                choice = idx.gather(-1, torch.multinomial(probs, 1, generator=g))
            else:
                choice = torch.multinomial(torch.softmax(z, dim=-1), 1, generator=g)
            nxt = choice[:, 0]
            out.append(int(nxt.item()))
            logits, h = self.forward(nxt.unsqueeze(1), state=h, return_state=True)
            last = logits[:, -1, :]
        return bytes(out)

    def param_count(self): return sum(p.numel() for p in self.parameters())
    def state_bytes(self, dtype_bytes=4): return self.n_cells * self.d * dtype_bytes
