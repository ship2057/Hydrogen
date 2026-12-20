#!/usr/bin/env python3
import argparse, json, os, time
import numpy as np, torch, torch.nn.functional as F
from spatial_kv import SpatialKV, GRUKV, TransformerKV, MeanKV, grid_coords

COORDS=grid_coords(256)
def clean_batch(B,M,rng,device):
    ks=np.zeros((B,M,3),dtype=np.float32); vs=np.zeros((B,M),dtype=np.int64); q=np.zeros((B,3),dtype=np.float32); y=np.zeros(B,dtype=np.int64)
    for b in range(B):
        idx=rng.choice(256,M,replace=False); c=COORDS.numpy()[idx]; v=rng.integers(0,16,M); qi=int(rng.integers(0,M)); ks[b]=c; vs[b]=v; q[b]=c[qi]; y[b]=v[qi]
    return torch.tensor(ks,device=device), torch.tensor(vs,device=device), torch.tensor(q,device=device), torch.tensor(y,device=device)

def overwrite_batch(B,M,rng,device,K=64):
    ks=np.zeros((B,M,3),dtype=np.float32); vs=np.zeros((B,M),dtype=np.int64); q=np.zeros((B,3),dtype=np.float32); y=np.zeros(B,dtype=np.int64)
    for b in range(B):
        latest=np.full(K,-1,dtype=np.int64); keys=rng.integers(0,K,M); vals=rng.integers(0,16,M); idx=keys
        c=COORDS.numpy()[idx]; ks[b]=c; vs[b]=vals
        for i in range(M): latest[keys[i]]=vals[i]
        qi=int(keys[rng.integers(0,M)]); q[b]=COORDS.numpy()[qi]; y[b]=latest[qi]
    return torch.tensor(ks,device=device), torch.tensor(vs,device=device), torch.tensor(q,device=device), torch.tensor(y,device=device)

def eval_acc(m,kind,M,seed=12345,device="cuda",n=1000,zero=False):
    m.eval(); rng=np.random.default_rng(seed); correct=0; total=0; bs=100
    with torch.no_grad():
        for _ in range((n+bs-1)//bs):
            k,v,q,y=(clean_batch(bs,M,rng,device) if kind=="clean" else overwrite_batch(bs,M,rng,device))
            out=m(k,v,q,zero_addr=True) if zero else m(k,v,q); correct+=int((out.argmax(-1)==y).sum().item()); total+=len(y)
    return correct/total

def train(m,steps,seed,device,lr=1e-3,batch=32):
    torch.manual_seed(seed); rng=np.random.default_rng(seed); m=m.to(device); opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=0.01); t0=time.time(); losses=[]
    for step in range(steps):
        if step%2==0: k,v,q,y=clean_batch(batch,64,rng,device)
        else: k,v,q,y=overwrite_batch(batch,256,rng,device)
        out=m(k,v,q); loss=F.cross_entropy(out,y); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); losses.append(loss.item())
        if (step+1)%400==0: print(f"  step {step+1} loss {np.mean(losses[-400:]):.4f}",flush=True)
    return time.time()-t0

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--steps",type=int,default=1200); ap.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--out",default="results_bench.json"); args=ap.parse_args(); device=args.device; seeds=[20261220,20261221,20261222]
    results={"tasks":{"clean_M":[64,128,256],"overwrite_M":256,"overwrite_keys":64},"steps":args.steps,"seeds":seeds,"models":{}}
    specs=[("H6-SpatialKV-top4",lambda:SpatialKV(slots=256,topk=4)),("GRU",lambda:GRUKV(d=64,hidden=64)),("Transformer",lambda:TransformerKV(d=64,nhead=4,layers=1,ff=160)),("MeanKV-no-slots",lambda:MeanKV(d=128))]
    for name,factory in specs:
        rows=[]; times=[]; p=None
        for seed in seeds:
            m=factory(); p=m.param_count(); print(name,"seed",seed,"params",p,flush=True); dt=train(m,args.steps,seed,device); ev={}; ev["clean64"]=eval_acc(m,"clean",64,device=device); ev["clean128"]=eval_acc(m,"clean",128,device=device); ev["clean256"]=eval_acc(m,"clean",256,device=device); ev["overwrite256"]=eval_acc(m,"overwrite",256,device=device); ev["zero_clean64"]=eval_acc(m,"clean",64,device=device,zero=True) if name.startswith("H6") else None; ev["zero_overwrite256"]=eval_acc(m,"overwrite",256,device=device,zero=True) if name.startswith("H6") else None; rows.append(ev); times.append(dt); print(" ",name,seed,{k:(None if v is None else round(v,3)) for k,v in ev.items()},flush=True)
        keys=[k for k in rows[0] if rows[0][k] is not None]; results["models"][name]={"params":p,"train_s":float(np.mean(times)),"acc":{k:float(np.mean([r[k] for r in rows])) for k in keys},"acc_std":{k:float(np.std([r[k] for r in rows])) for k in keys}}
    # k scan on H6 only (3 seeds)
    ks={}
    for k in [1,2,4,8]:
        rows=[]
        for seed in seeds:
            m=SpatialKV(slots=256,topk=k); train(m,args.steps,seed,device); ev={"clean64":eval_acc(m,"clean",64,device=device),"clean256":eval_acc(m,"clean",256,device=device),"overwrite256":eval_acc(m,"overwrite",256,device=device)}; rows.append(ev); print("  H6 top",k,seed,{kk:round(v,3) for kk,v in ev.items()},flush=True)
        ks[str(k)]={kk:float(np.mean([r[kk] for r in rows])) for kk in rows[0]}; ks[str(k)]["std_clean256"]=float(np.std([r["clean256"] for r in rows]))
    results["h6_topk_scan"]=ks
    json.dump(results,open(args.out,"w"),indent=2); print("DONE",flush=True)
if __name__=="__main__": main()
