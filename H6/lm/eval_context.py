#!/usr/bin/env python3
"""Evaluate fixed-state H6-LM at increasing context lengths (no KV)."""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn.functional as F
from h6lm_core import H6LM

def evaluate(model, data, device, L, batch=8):
    model.eval(); losses=[]; correct=0; total=0
    with torch.no_grad():
        n=(len(data)-1)//(batch*L)
        for i in range(n):
            ch=data[i*batch*L:(i+1)*batch*L].reshape(batch,L)
            x=torch.tensor(ch[:,:-1],dtype=torch.long,device=device); y=torch.tensor(ch[:,1:],dtype=torch.long,device=device)
            logits=model(x)
            loss=F.cross_entropy(logits.reshape(-1,logits.shape[-1]), y.reshape(-1)); losses.append(float(loss.item())); correct+=int((logits.argmax(-1)==y).sum().item()); total+=y.numel()
    mean=float(np.mean(losses)); return {"context":L,"loss":mean,"bits_per_byte":mean/math.log(2),"top1":correct/max(total,1),"tokens":total}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--lm-dir",default="/ship-ai/Hydrogen/h6/lm"); ap.add_argument("--contexts",default="32,64,128,256,512"); ap.add_argument("--max-val-bytes",type=int,default=160000); ap.add_argument("--batch",type=int,default=8); ap.add_argument("--checkpoint",default="/ship-ai/Hydrogen/h6/lm/checkpoints/h6lm_v0_1.pt"); ap.add_argument("--out",default="/ship-ai/Hydrogen/h6/lm/results/long_context.json"); args=ap.parse_args()
    ck=torch.load(args.checkpoint, map_location="cpu", weights_only=False); cfg=ck["config"]; model=H6LM(**cfg); model.load_state_dict(ck["state_dict"]); device="cuda" if torch.cuda.is_available() else "cpu"; model=model.to(device)
    data=np.fromfile(args.lm_dir+"/data/val.bin",dtype=np.uint8)[:args.max_val_bytes]
    out={"model":"h6lm_v0_1","params":model.param_count(),"state_bytes":model.state_bytes(),"contexts":[]}
    for L in [int(x) for x in args.contexts.split(",")]:
        t=time.time(); r=evaluate(model,data,device,L,args.batch); r["elapsed_s"]=time.time()-t; out["contexts"].append(r); print(json.dumps(r),flush=True)
    json.dump(out,open(args.out,"w"),indent=2); print("DONE",flush=True)
if __name__=="__main__": main()
