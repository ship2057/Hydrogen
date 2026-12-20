#!/usr/bin/env python3
import argparse, json, math, os, time
import numpy as np, torch, torch.nn.functional as F
from spatial_kv import SpatialKV, GRUKV, TransformerKV, MeanKV, grid_coords

COORDS=grid_coords(4)
def make_batch(B,M,rng,device):
    ks=np.zeros((B,M,3),dtype=np.float32); vs=np.zeros((B,M),dtype=np.int64); q=np.zeros((B,3),dtype=np.float32); y=np.zeros(B,dtype=np.int64)
    for b in range(B):
        idx=rng.choice(64, M, replace=False); c=COORDS.numpy()[idx]; v=rng.integers(0,16,M); qi=int(rng.integers(0,M))
        ks[b]=c; vs[b]=v; q[b]=c[qi]; y[b]=v[qi]
    return torch.tensor(ks,device=device), torch.tensor(vs,device=device), torch.tensor(q,device=device), torch.tensor(y,device=device)

def eval_acc(m, M, n=1000, seed=12345, device="cuda"):
    if hasattr(m, 'eval'): m.eval()
    rng=np.random.default_rng(seed); correct=0; total=0; bs=200
    with torch.no_grad():
        for _ in range((n+bs-1)//bs):
            k,v,q,y=make_batch(bs,M,rng,device); out=m(k,v,q); correct+=int((out.argmax(-1)==y).sum().item()); total+=len(y)
    return correct/total

def train(m, steps, M, seed, device, lr=1e-3, batch=64):
    torch.manual_seed(seed); rng=np.random.default_rng(seed); m=m.to(device); opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=0.01); t0=time.time()
    for step in range(steps):
        k,v,q,y=make_batch(batch,M,rng,device); out=m(k,v,q); loss=F.cross_entropy(out,y); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
        if (step+1)%500==0: print(f"  step {step+1} loss {loss.item():.4f}",flush=True)
    return time.time()-t0

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--epochs",type=int,default=2000); ap.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--out",default="results_spatial_kv.json"); args=ap.parse_args(); device=args.device
    Ms=[1,2,4,8,16,32]; seeds=[20261220,20261221,20261222]; results={"task":"3D spatial coordinate -> value recall (64 slots, 16 values)","train_M":8,"eval_M":Ms,"seeds":seeds,"models":{}}
    specs=[("H6-SpatialKV",lambda:SpatialKV()),("GRU",lambda:GRUKV()),("Transformer",lambda:TransformerKV()),("MeanKV-no-slots",lambda:MeanKV())]
    for name,factory in specs:
        rows=[]; times=[]; params=None
        for seed in seeds:
            m=factory(); params=m.param_count(); print(name,"seed",seed,"params",params,flush=True); dt=train(m,args.epochs,8,seed,device); accs={M:eval_acc(m,M,device=device) for M in Ms}; rows.append(accs); times.append(dt); print(" ",name,seed,{k:round(v,3) for k,v in accs.items()},flush=True)
        results["models"][name]={"params":params,"train_s":float(np.mean(times)),"acc":{str(M):float(np.mean([r[M] for r in rows])) for M in Ms},"acc_std":{str(M):float(np.std([r[M] for r in rows])) for M in Ms}}
    # H6 zero-address causal ablation on trained H6 (retrain once, then eval with zero_addr)
    m=SpatialKV(); train(m,args.epochs,8,seeds[0],device); accs={M:eval_acc(lambda k,v,q: m(k,v,q,zero_addr=True),M,device=device) for M in Ms}
    results["models"]["H6-zero-address"]={"params":m.param_count(),"acc":{str(M):accs[M] for M in Ms}, "note":"same trained H6, slot keys zeroed at eval"}
    json.dump(results,open(args.out,"w"),indent=2); print(json.dumps(results,indent=2),flush=True)
if __name__=="__main__": main()
