"""H6-LM v0.3: W1-style fixed-slot sparse potential gate on top of H6-S memory.

Tesseract W1 was the only Tesseract config that passed its gate: a fixed sparse
partner map + a scalar potential gate at readout. This v0.3 does NOT use learned
top-k addresses. It uses a fixed token->memory-slot map (slot = token id), stores
the previous occurrence hidden state, and adds a W1-style gated source logit.
The write is gated/retained (v0.2 lesson), no attention and no KV.
"""
import torch, torch.nn as nn, torch.nn.functional as F

class H6W1LM(nn.Module):
    def __init__(self, vocab=256, n_cells=128, d=128, hid=256, steps=2, mem_slots=256):
        super().__init__(); assert n_cells == 128
        self.vocab=vocab; self.n_cells=n_cells; self.d=d; self.hid=hid; self.steps=steps; self.mem_slots=mem_slots
        adj=[[i^(1<<k) for k in range(7)] for i in range(n_cells)]; self.register_buffer("adj",torch.tensor(adj,dtype=torch.long))
        self.token_emb=nn.Embedding(vocab,d)
        self.cell_pos=nn.Parameter(torch.randn(n_cells,d)*0.02)
        self.fc1=nn.Linear(4*d,hid); self.fc2=nn.Linear(hid,hid); self.ln=nn.LayerNorm(hid)
        self.cand=nn.Linear(hid,d); self.gate=nn.Linear(hid,d)
        self.skip_h=nn.Linear(d,d); self.skip_m=nn.Linear(d,d); self.skip_u=nn.Linear(d,d)
        self.head=nn.Linear(d,vocab)
        # W1-style fixed-slot potential gate (only ~2D+1 params) + gated write
        self.Wsrc=nn.Parameter(torch.randn(d)*0.1)
        self.Wtgt=nn.Parameter(torch.randn(d)*0.1)
        self.Bg=nn.Parameter(torch.tensor(-1.0))
        self.Ww=nn.Parameter(torch.randn(d)*0.1)
        self.Bw=nn.Parameter(torch.tensor(-1.0))
    def _step(self,h,u):
        msg=h[:,self.adj,:].mean(dim=2)
        pos=self.cell_pos.unsqueeze(0).expand(h.shape[0],-1,-1)
        x=torch.cat([h,msg,u.unsqueeze(1).expand(-1,self.n_cells,-1),pos],dim=-1)
        hidden=F.gelu(self.fc2(self.ln(F.gelu(self.fc1(x)))))
        pre=self.cand(hidden)+self.skip_h(h)+self.skip_m(msg)+self.skip_u(u).unsqueeze(1)
        gate=torch.sigmoid(self.gate(hidden))
        return (1-gate)*h+gate*torch.tanh(pre)
    def forward(self,tokens):
        B,L=tokens.shape; h=torch.zeros(B,self.n_cells,self.d,device=tokens.device,dtype=self.token_emb.weight.dtype)
        M=torch.zeros(B,self.mem_slots,self.d,device=tokens.device,dtype=h.dtype)
        ar=torch.arange(B,device=tokens.device); outs=[]
        for t in range(L):
            u=self.token_emb(tokens[:,t])
            for _ in range(self.steps): h=self._step(h,u)
            z=h.mean(dim=1)
            slot=tokens[:,t]
            s=M[ar,slot]                      # fixed map: previous occurrence of this token
            base=self.head(z)
            q=(s*self.Wsrc).sum(-1)-(z*self.Wtgt).sum(-1)+self.Bg
            g=torch.sigmoid(q)
            src_logits=F.linear(s,self.head.weight)  # W1: Wv*h_source, no source bias
            outs.append(base+g.unsqueeze(-1)*src_logits)
            beta=torch.sigmoid((z*self.Ww).sum(-1)+self.Bw)
            new=beta.unsqueeze(-1)*z+(1-beta.unsqueeze(-1))*s
            M=M.clone(); M[ar,slot]=new
        return torch.stack(outs,dim=1)
    def param_count(self): return sum(p.numel() for p in self.parameters())
    def state_bytes(self,dtype_bytes=4): return (self.n_cells*self.d+self.mem_slots*self.d)*dtype_bytes
