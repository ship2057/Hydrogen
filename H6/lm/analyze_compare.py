#!/usr/bin/env python3
import json, math, os, sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/home/ship-2057/项目-未知/Hydrogen/H6/lm")
from h6lm_core import H6LM
from tiny_gru import TinyGRULM

def load_models(lm_dir):
    ck=torch.load(lm_dir+"/stage1/full_h6_395k/checkpoints/h6lm_v0_1.pt",map_location="cpu",weights_only=False); h6=H6LM(**ck["config"]); h6.load_state_dict(ck["state_dict"]); h6.eval()
    g=torch.load(lm_dir+"/stage1/full_gru_396k/seed_20261220/checkpoints/tiny_gru_baseline.pt",map_location="cpu",weights_only=False); cfg=g["config"]; gru=TinyGRULM(d=cfg.get("d",128),hidden=cfg.get("hidden",168),n_layers=cfg.get("n_layers",2)); gru.load_state_dict(g["state_dict"]); gru.eval()
    return h6,gru

def eval_pos(model, data, device, batch=32, seq=64):
    model.eval(); L=seq-1; sums=np.zeros(L); cnt=0
    with torch.no_grad():
        n=(len(data)-1)//(batch*seq)
        for i in range(n):
            ch=data[i*batch*seq:i*batch*seq+batch*seq].reshape(batch,seq); x=torch.tensor(ch[:,:-1],dtype=torch.long,device=device); y=torch.tensor(ch[:,1:],dtype=torch.long,device=device); logits=model(x)
            ce=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1),reduction="none").reshape(batch,L); sums+=ce.mean(dim=0).cpu().numpy(); cnt+=1
    bits=sums/max(cnt,1)/math.log(2); bins={"0-15":float(bits[:16].mean()),"16-31":float(bits[16:32].mean()),"32-47":float(bits[32:48].mean()),"48-62":float(bits[48:].mean())}; return bins, bits.tolist()

def main():
    base="/ship-ai/Hydrogen/h6/lm"; device="cuda" if torch.cuda.is_available() else "cpu"; data=np.fromfile(base+"/data/val.bin",dtype=np.uint8)[:160000]
    h6,gru=load_models(base); h6=h6.to(device); gru=gru.to(device)
    hb,hp=eval_pos(h6,data,device); gb,gp=eval_pos(gru,data,device)
    out={"h6_bins":hb,"gru_bins":gb,"h6_bits_per_position":hp,"gru_bits_per_position":gp}; json.dump(out,open(base+"/stage2_spatial/analysis.json","w"),indent=2); print(json.dumps({"h6_bins":hb,"gru_bins":gb},indent=2))
if __name__=="__main__": main()
