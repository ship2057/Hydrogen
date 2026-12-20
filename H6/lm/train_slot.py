#!/usr/bin/env python3
import argparse, json, math, os, time
import numpy as np, torch, torch.nn.functional as F
from h6_slot import H6SlotLM

def load(p): return np.fromfile(p,dtype=np.uint8)
def va(m,data,device,batch=32,seq=64):
    m.eval(); losses=[]; correct=0; total=0
    with torch.no_grad():
        n=(len(data)-1)//(batch*seq)
        for i in range(n):
            ch=data[i*batch*seq:i*batch*seq+batch*seq].reshape(batch,seq); x=torch.tensor(ch[:,:-1],dtype=torch.long,device=device); y=torch.tensor(ch[:,1:],dtype=torch.long,device=device); logits=m(x); loss=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1)); losses.append(float(loss.item())); correct+=int((logits.argmax(-1)==y).sum().item()); total+=y.numel()
    mean=float(np.mean(losses)); return {"loss":mean,"bits_per_byte":mean/math.log(2),"top1":correct/max(total,1),"tokens":total}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data-dir",default="/home/ship-2057/项目-未知/Hydrogen/H6/lm/data"); ap.add_argument("--out-dir",default="/home/ship-2057/项目-未知/Hydrogen/H6/lm"); ap.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--epochs",type=int,default=2); ap.add_argument("--batch",type=int,default=32); ap.add_argument("--seq",type=int,default=64); ap.add_argument("--lr",type=float,default=2e-3); ap.add_argument("--hidden",type=int,default=192); ap.add_argument("--d",type=int,default=96); ap.add_argument("--topk",type=int,default=4); ap.add_argument("--steps",type=int,default=2); ap.add_argument("--max-train-bytes",type=int,default=800000); ap.add_argument("--max-val-bytes",type=int,default=160000); ap.add_argument("--seed",type=int,default=20261220); args=ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed); os.makedirs(args.out_dir+"/checkpoints",exist_ok=True); os.makedirs(args.out_dir+"/results",exist_ok=True)
    train=load(args.data_dir+"/train.bin"); val=load(args.data_dir+"/val.bin")
    if args.max_train_bytes>0: train=train[:args.max_train_bytes]
    if args.max_val_bytes>0: val=val[:args.max_val_bytes]
    m=H6SlotLM(d=args.d,hidden=args.hidden,topk=args.topk,steps=args.steps).to(args.device); print("params",m.param_count(),"state_bytes",m.state_bytes(),"device",args.device,flush=True)
    opt=torch.optim.AdamW(m.parameters(),lr=args.lr,weight_decay=0.01); total_steps=args.epochs*(len(train)//(args.batch*args.seq)); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=max(1,total_steps),eta_min=args.lr*0.1); g=np.random.default_rng(args.seed); t0=time.time(); gs=0; best=1e9
    for ep in range(args.epochs):
        m.train(); n=len(train)//(args.batch*args.seq); losses=[]
        for i in range(n):
            start=int(g.integers(0,max(1,len(train)-args.batch*args.seq-1))); ch=train[start:start+args.batch*args.seq].reshape(args.batch,args.seq); x=torch.tensor(ch[:,:-1],dtype=torch.long,device=args.device); y=torch.tensor(ch[:,1:],dtype=torch.long,device=args.device); logits=m(x); loss=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1)); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); sched.step(); losses.append(float(loss.item())); gs+=1
            if gs%200==0: print(f"ep {ep} step {gs}/{total_steps} loss {np.mean(losses[-200:]):.4f} elapsed {time.time()-t0:.1f}s",flush=True)
        vr=va(m,val,args.device,args.batch,args.seq); print("val",ep,vr,flush=True)
        if vr["loss"]<best: best=vr["loss"]; torch.save({"config":{"vocab":256,"n_cells":128,"d":args.d,"hidden":args.hidden,"topk":args.topk,"steps":args.steps},"state_dict":m.state_dict()},args.out_dir+"/checkpoints/h6_slot.pt")
    vr=va(m,val,args.device,args.batch,args.seq); out={"arch":"h6_slot_controller","params":m.param_count(),"state_bytes":m.state_bytes(),"train_bytes":int(len(train)),"val_bytes":int(len(val)),"epochs":args.epochs,"batch":args.batch,"seq":args.seq,"seed":args.seed,"topk":args.topk,"steps":args.steps,"val":vr,"elapsed_s":time.time()-t0,"no_attention":True,"no_kv":True,"isolated_slots":True,"controller":"gru","read_feedback":True}; json.dump(out,open(args.out_dir+"/results/slot.json","w"),indent=2); print(json.dumps(out,indent=2),flush=True)
if __name__=="__main__": main()
