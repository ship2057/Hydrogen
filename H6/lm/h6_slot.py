"""H6-LM v0.4: isolated per-cell slots + H6-R (controller/router) + sparse write/read + local Q7 mixing.

H6-R is a small GRU controller that emits sparse write/read addresses and read queries.
H6-S is N=128 Q7 cells, each with an isolated D-dim slot; no KV, no attention.
H6-O reads the sparse memory readout + controller state. Read feeds back to next controller step.
"""
import math, torch, torch.nn as nn, torch.nn.functional as F

def sparse_softmax(logits,k):
    vals,idx=torch.topk(logits,k,dim=-1); w=torch.zeros_like(logits); w.scatter_(-1,idx,torch.softmax(vals,dim=-1)); return w

class H6SlotLM(nn.Module):
    def __init__(self,vocab=256,n_cells=128,d=96,hidden=192,topk=4,steps=2):
        super().__init__(); assert n_cells==128
        self.vocab=vocab; self.n_cells=n_cells; self.d=d; self.hidden=hidden; self.topk=topk; self.steps=steps
        adj=[[i^(1<<k) for k in range(7)] for i in range(n_cells)]; self.register_buffer("adj",torch.tensor(adj,dtype=torch.long))
        self.tok=nn.Embedding(vocab,d)
        self.gru=nn.GRU(d+d,hidden,num_layers=1,batch_first=True)  # input: token + last read
        self.write_router=nn.Linear(hidden,n_cells)
        self.read_query=nn.Linear(hidden,d)
        self.content=nn.Linear(hidden,d)
        self.write_gate=nn.Linear(hidden,1)
        self.mix=nn.Parameter(torch.tensor(0.5))
        self.head=nn.Linear(hidden+d,vocab)
    def _mix(self,slots):
        msg=slots[:,self.adj,:].mean(dim=2)
        g=torch.sigmoid(self.mix)
        return (1-g)*slots+g*msg
    def forward(self,tokens):
        B,L=tokens.shape; dev=tokens.device; dt=self.tok.weight.dtype
        slots=torch.zeros(B,self.n_cells,self.d,device=dev,dtype=dt)
        read=torch.zeros(B,self.hidden,device=dev,dtype=dt)  # last memory read as controller input (hidden-size projection)
        h=torch.zeros(1,B,self.hidden,device=dev,dtype=dt)
        read_prev=torch.zeros(B,self.d,device=dev,dtype=dt)
        ar=torch.arange(B,device=dev); outs=[]
        for t in range(L):
            u=self.tok(tokens[:,t])
            inp=torch.cat([u,read_prev],dim=-1).unsqueeze(1)
            out,h=self.gru(inp,h); hh=out[:,0]
            w=sparse_softmax(self.write_router(hh),self.topk)
            c=self.content(hh); alpha=torch.sigmoid(self.write_gate(hh)).view(B,1,1)  # B,1,1
            w3=w.view(B,self.n_cells,1)
            slots=(1-alpha*w3)*slots + alpha*w3*c.unsqueeze(1)
            for _ in range(self.steps): slots=self._mix(slots)
            q=self.read_query(hh); scores=(slots*q.unsqueeze(1)).sum(-1)/math.sqrt(self.d)
            rw=sparse_softmax(scores,self.topk); read=(rw.unsqueeze(-1)*slots).sum(1)
            outs.append(self.head(torch.cat([hh,read],dim=-1)))
            read_prev=read
        return torch.stack(outs,dim=1)
    def param_count(self): return sum(p.numel() for p in self.parameters())
    def state_bytes(self,dtype_bytes=4): return (self.n_cells*self.d+self.hidden+self.d)*dtype_bytes
