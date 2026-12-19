#!/usr/bin/env python3
"""H4 Transformer baseline (causal decoder, in-context key-value / pair-map retrieval).
Trains one multi-task Transformer on both H4-v2 tasks; compare accuracy, params, state, latency, stability.
"""
import argparse, json, math, os, random, time
import torch, torch.nn as nn, torch.nn.functional as F
from h4_pairmap import PairMapTask
from h4_signpost import Task as KVTask

class SeqTask:
    """Return rows (key,value) and query; sequence [k0,v0,...,k_{M-1},v_{M-1},q]."""
    def __init__(self, kind='kv', M=16, K=64, V=64):
        self.kind=kind; self.M=M; self.K=K; self.V=V
        self.kv=KVTask(N=64,M=M,K=K,V=V) if kind in ('kv','kv_unique') else None
        self.pm=PairMapTask(N=64,M=M,V=V) if kind=='pairmap' else None
    def sample(self,B,dev):
        if self.kind=='kv_unique':
            N=64; K=self.K; V=self.V; M=self.M
            rk=torch.empty((B,M),dtype=torch.long,device=dev); rv=torch.empty((B,M),dtype=torch.long,device=dev)
            q=torch.empty(B,dtype=torch.long,device=dev); y=torch.empty(B,dtype=torch.long,device=dev)
            for b in range(B):
                perm=torch.randperm(N,device=dev); kk=torch.randperm(K,device=dev)[:M]; vv=torch.randint(0,V,(M,),device=dev)
                rk[b]=kk; rv[b]=vv; j=torch.randint(0,M,(1,),device=dev).item(); q[b]=kk[j]; y[b]=vv[j]
            return rk,rv,q,y
        if self.kind=='kv':
            keys,vals,q,dst,y=self.kv.sample(B,dev)
            # rows are cells with key != K; gather in order
            rows_k=[]; rows_v=[]
            # vectorized: known M rows; argsort mask
            K=self.K; mask=(keys!=K).long()
            # use topk on indices: M rows; collect via sort
            idx=torch.argsort(mask,descending=True,dim=1)[:,:self.M]
            rk=keys.gather(1,idx); rv=vals.gather(1,idx)
            return rk,rv,q,y
        else:
            keys,vals,q,dst,y=self.pm.sample(B,dev)
            # keys==target IDs at source cells; rows are source cells; M rows
            # find cells with key != N (K=N); gather via mask
            mask=(keys!=self.pm.K).long(); idx=torch.argsort(mask,descending=True,dim=1)[:,:self.M]
            rk=keys.gather(1,idx); rv=vals.gather(1,idx)
            # q is target ID; rows keys are target IDs; sequence key IDs are already target IDs
            return rk,rv,q,y

class Block(nn.Module):
    def __init__(self,d,heads,ffn):
        super().__init__()
        self.attn=nn.MultiheadAttention(d,heads,batch_first=True)
        self.n1=nn.LayerNorm(d); self.n2=nn.LayerNorm(d)
        self.mlp=nn.Sequential(nn.Linear(d,ffn), nn.GELU(), nn.Linear(ffn,d))
    def forward(self,x,mask):
        h=self.n1(x); a,_=self.attn(h,h,h,attn_mask=mask,need_weights=False); x=x+a
        x=x+self.mlp(self.n2(x)); return x

class TransformerBaseline(nn.Module):
    def __init__(self,K=64,V=64,M=16,d=64,layers=2,heads=4,ffn=128):
        super().__init__(); self.d=d; self.M=M; self.L=2*M+1
        self.key_emb=nn.Embedding(K,d); self.val_emb=nn.Embedding(V,d); self.pos_emb=nn.Embedding(2*M+1,d)
        self.layers=nn.ModuleList([Block(d,heads,ffn) for _ in range(layers)])
        self.norm=nn.LayerNorm(d); self.head=nn.Linear(d,V)
    def forward(self,rk,rv,q):
        B,M=rk.shape; dev=rk.device
        seq=torch.empty(B,2*M+1,self.d,device=dev)
        seq[:,0:2*M:2]=self.key_emb(rk); seq[:,1:2*M:2]=self.val_emb(rv); seq[:,2*M]=self.key_emb(q)
        seq=seq+self.pos_emb(torch.arange(2*M+1,device=dev))[None]
        S=2*M+1
        mask=torch.triu(torch.full((S,S),float('-inf'),device=dev),diagonal=1)
        x=seq
        for blk in self.layers: x=blk(x,mask)
        return self.head(self.norm(x[:,-1]))

def eval_task(model,task,args,dev):
    model.eval(); accs=[]; t0=[]
    with torch.no_grad():
        for _ in range(args.eval_batches):
            rk,rv,q,y=task.sample(args.batch,dev)
            ts=time.time(); logits=model(rk,rv,q); t0.append(time.time()-ts)
            accs.append((logits.argmax(-1)==y).float().mean().item())
    return sum(accs)/len(accs), sum(t0)/len(t0)
