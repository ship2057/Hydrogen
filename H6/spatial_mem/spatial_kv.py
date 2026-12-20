"""Synthetic 3D spatial key-value memory: fixed 3D coordinates as addresses, state vectors as values.

This is a small causal task, not LM bits: write M (coordinate -> value) pairs, query one coordinate,
recall its value. H6-S stores values in 64 3D-addressed slots; read is dynamic key-query over the
fixed coordinate keys (no fixed-neighbor diffusion, no attention, no KV growth).
"""
import math, torch, torch.nn as nn, torch.nn.functional as F

def grid_coords(g=4):
    if g==64: dims=(4,4,4)
    elif g==256: dims=(8,8,4)
    else: dims=(g,g,g)
    return torch.tensor([[x,y,z] for x in range(dims[0]) for y in range(dims[1]) for z in range(dims[2])], dtype=torch.float32)

class SpatialKV(nn.Module):
    def __init__(self, values=16, d=128, hid=256, slots=64, topk=1):
        super().__init__(); self.values=values; self.d=d; self.slots=slots; self.topk=topk
        self.register_buffer("coords", grid_coords(slots))  # 3D addresses
        self.coord_enc=nn.Sequential(nn.Linear(3,hid),nn.GELU(),nn.Linear(hid,d))
        self.val_emb=nn.Embedding(values,d)
        self.write_gate=nn.Linear(d,1)
        self.head=nn.Linear(d,values)
    def forward(self, keys, vals, query, zero_addr=False):
        B,M,_=keys.shape; dev=keys.device
        K0=self.coord_enc(self.coords.to(dev)).unsqueeze(0)
        if zero_addr: K0=torch.zeros_like(K0)  # fixed 3D address keys [1,64,D]
        slots=torch.zeros(B,self.slots,self.d,device=dev,dtype=K0.dtype)
        for i in range(M):
            k=self.coord_enc(keys[:,i]); v=self.val_emb(vals[:,i])
            scores=(K0*k.unsqueeze(1)).sum(-1)/math.sqrt(self.d)
            vals_,idx=torch.topk(scores,self.topk,dim=-1); w=torch.zeros_like(scores).scatter(-1,idx,torch.softmax(vals_,dim=-1))
            beta=torch.sigmoid(self.write_gate(k)).view(B,1,1)
            w3=w.unsqueeze(-1)
            slots=(1-beta*w3)*slots+beta*w3*v.unsqueeze(1)
        q=self.coord_enc(query); scores=(K0*q.unsqueeze(1)).sum(-1)/math.sqrt(self.d)
        vals_,idx=torch.topk(scores,self.topk,dim=-1); w=torch.zeros_like(scores).scatter(-1,idx,torch.softmax(vals_,dim=-1))
        read=(w.unsqueeze(-1)*slots).sum(1)
        return self.head(read)
    def param_count(self): return sum(p.numel() for p in self.parameters())
    def state_bytes(self): return self.slots*self.d*4

class GRUKV(nn.Module):
    def __init__(self, values=16, d=128, hidden=128):
        super().__init__(); self.d=d; self.coord=nn.Linear(3,d); self.val=nn.Embedding(values,d); self.gru=nn.GRU(2*d,hidden,batch_first=True); self.head=nn.Linear(hidden,values)
    def forward(self, keys, vals, query):
        B,M,_=keys.shape; seq=[]
        for i in range(M): seq.append(torch.cat([self.coord(keys[:,i]),self.val(vals[:,i])],dim=-1))
        seq.append(torch.cat([self.coord(query),torch.zeros(B,self.d,device=keys.device)],dim=-1))
        y,_=self.gru(torch.stack(seq,dim=1)); return self.head(y[:,-1])
    def param_count(self): return sum(p.numel() for p in self.parameters())

class TransformerKV(nn.Module):
    def __init__(self, values=16, d=128, nhead=4, layers=2, ff=256):
        super().__init__(); self.d=d; self.coord=nn.Linear(3,d); self.val=nn.Embedding(values,d); self.layers=nn.ModuleList([nn.TransformerEncoderLayer(d_model=d,nhead=nhead,dim_feedforward=ff,dropout=0.0,activation="gelu",batch_first=True,norm_first=True) for _ in range(layers)]); self.ln=nn.LayerNorm(d); self.head=nn.Linear(d,values)
    def forward(self, keys, vals, query):
        B,M,_=keys.shape; seq=[]
        for i in range(M): seq.append((self.coord(keys[:,i])+self.val(vals[:,i])).unsqueeze(1))
        seq.append((self.coord(query)+torch.zeros(B,self.d,device=keys.device)).unsqueeze(1))
        x=torch.cat(seq,dim=1)
        for layer in self.layers: x=layer(x)
        return self.head(self.ln(x[:,-1]))
    def param_count(self): return sum(p.numel() for p in self.parameters())

class MeanKV(nn.Module):
    """No-slot ablation: average value embeddings, no addressable memory."""
    def __init__(self, values=16, d=128):
        super().__init__(); self.coord=nn.Linear(3,d); self.val=nn.Embedding(values,d); self.head=nn.Linear(2*d,values)
    def forward(self, keys, vals, query):
        mean=self.val(vals).mean(dim=1); q=self.coord(query); return self.head(torch.cat([mean,q],dim=-1))
    def param_count(self): return sum(p.numel() for p in self.parameters())
