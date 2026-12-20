"""H6-LM v0.2: addressable Q7 memory + learned sparse write/read routes + local multi-step + hierarchical read.

No Transformer self-attention, no KV. Memory is N=128 cells x D=128 (64KB).
H6-R generates sparse write/read addresses from the token; H6-S stores/mixes; H6-O reads a head.
"""
import math, torch, torch.nn as nn, torch.nn.functional as F

def sparse_softmax(logits, k):
    vals, idx = torch.topk(logits, k, dim=-1)
    w = torch.zeros_like(logits); w.scatter_(-1, idx, torch.softmax(vals, dim=-1)); return w

class H6AddrLM(nn.Module):
    def __init__(self, vocab=256, n_cells=128, d=128, hid=240, steps=2, topk=8, groups=8, group_k=2):
        super().__init__(); assert n_cells == 128 and groups == 8
        self.vocab=vocab; self.n_cells=n_cells; self.d=d; self.hid=hid; self.steps=steps; self.topk=topk; self.groups=groups; self.group_k=group_k
        adj=[[i^(1<<k) for k in range(7)] for i in range(n_cells)]; self.register_buffer("adj", torch.tensor(adj,dtype=torch.long))
        self.token_emb=nn.Embedding(vocab,d)
        self.cell_pos=nn.Parameter(torch.randn(n_cells,d)*0.02)
        # H6-R sparse address/query routers
        self.write_router=nn.Linear(d,n_cells)
        self.read_query=nn.Linear(d,d)
        # H6-S local cell update (shared across cells, same recipe as H6-LM)
        self.fc1=nn.Linear(4*d,hid); self.fc2=nn.Linear(hid,hid); self.ln=nn.LayerNorm(hid)
        self.cand=nn.Linear(hid,d); self.gate=nn.Linear(hid,d)
        self.skip_h=nn.Linear(d,d); self.skip_m=nn.Linear(d,d); self.skip_u=nn.Linear(d,d)
        self.head=nn.Linear(d,vocab)
    def _step(self,m,u):
        msg=m[:,self.adj,:].mean(dim=2)
        pos=self.cell_pos.unsqueeze(0).expand(m.shape[0],-1,-1)
        x=torch.cat([m,msg,u.unsqueeze(1).expand(-1,self.n_cells,-1),pos],dim=-1)
        h=F.gelu(self.fc2(self.ln(F.gelu(self.fc1(x)))))
        pre=self.cand(h)+self.skip_h(m)+self.skip_m(msg)+self.skip_u(u).unsqueeze(1)
        return (1-torch.sigmoid(self.gate(h)))*m+torch.sigmoid(self.gate(h))*torch.tanh(pre)
    def forward(self,tokens):
        B,L=tokens.shape; M=torch.zeros(B,self.n_cells,self.d,device=tokens.device,dtype=self.token_emb.weight.dtype); outs=[]
        for t in range(L):
            e=self.token_emb(tokens[:,t])
            w=sparse_softmax(self.write_router(e),self.topk)  # H6-R sparse write addresses
            M=(1-w.unsqueeze(-1))*M+w.unsqueeze(-1)*e.unsqueeze(1)
            for _ in range(self.steps): M=self._step(M,e)
            q=self.read_query(e)
            group=M.view(B,self.groups,self.n_cells//self.groups,self.d).mean(dim=2)  # hierarchical summaries
            gscores=(group*q.unsqueeze(1)).sum(-1)/math.sqrt(self.d)
            gsel=torch.zeros_like(gscores); _,gi=torch.topk(gscores,self.group_k,dim=-1); gsel.scatter_(-1,gi,1.0)
            cscores=(M*q.unsqueeze(1)).sum(-1)/math.sqrt(self.d)
            gmap=gscores.repeat_interleave(self.n_cells//self.groups,dim=1)
            cscores=cscores+gmap+ (1-gsel.repeat_interleave(self.n_cells//self.groups,dim=1))* -1e9
            rw=sparse_softmax(cscores,self.topk)
            r=(rw.unsqueeze(-1)*M).sum(1)
            outs.append(self.head(r))
        return torch.stack(outs,dim=1)
    def param_count(self): return sum(p.numel() for p in self.parameters())
    def state_bytes(self,dtype_bytes=4): return self.n_cells*self.d*dtype_bytes
