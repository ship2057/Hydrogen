#!/usr/bin/env python3
"""Probe H4 model: M scaling + context-off + state/KV accounting (no KV cache)."""
import argparse, json, math, os, torch
import torch.nn.functional as F
from h4_signpost import Task, H4
ap=argparse.ArgumentParser(); ap.add_argument('--ckpt',required=True); ap.add_argument('--mode',default='learned'); ap.add_argument('--N',type=int,default=64); ap.add_argument('--T',type=int,default=6); ap.add_argument('--d',type=int,default=64); ap.add_argument('--hidden',type=int,default=128); ap.add_argument('--batch',type=int,default=256); ap.add_argument('--batches',type=int,default=40); ap.add_argument('--out',default='results/probe.json'); ap.add_argument('--Ms',default='8,16,32'); args=ap.parse_args()
dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model=H4(N=args.N,K=64,V=64,d=args.d,hidden=args.hidden,T=args.T).to(dev); model.load_state_dict(torch.load(args.ckpt,map_location=dev)); model.eval()
out={'ckpt':args.ckpt,'params':sum(p.numel() for p in model.parameters()),'N':args.N,'T':args.T,'d':args.d,'Ms':{}}
for M in [int(x) for x in args.Ms.split(',')]:
    task=Task(N=args.N,M=M,K=64,V=64); accs=[]
    with torch.no_grad():
        for _ in range(args.batches):
            keys,vals,q,dst,y=task.sample(args.batch,dev); logits=model(keys,vals,q,dst,mode=args.mode); accs.append((logits.argmax(-1)==y).float().mean().item())
    out['Ms'][str(M)]=sum(accs)/len(accs)
# context off: no dataset keys/values cells -> empty context; should fail
task=Task(N=args.N,M=16,K=64,V=64); accs=[]
with torch.no_grad():
    for _ in range(args.batches):
        keys,vals,q,dst,y=task.sample(args.batch,dev)
        keys2=torch.full_like(keys,64); vals2=torch.full_like(vals,64)
        logits=model(keys2,vals2,q,dst,mode=args.mode); accs.append((logits.argmax(-1)==y).float().mean().item())
out['context_off_acc']=sum(accs)/len(accs)
out['kv_cache']='none: no attention/KV; state = payload N*d + context rows; recomputed T steps per query'
out['state_bytes_est']=args.N*args.d*4
print(json.dumps(out,ensure_ascii=False,indent=1)); open(args.out,'w').write(json.dumps(out,ensure_ascii=False,indent=1))
