#!/usr/bin/env python3
"""Probe H4-v2: M scaling, context-off, match ablation (trained model), key-match accuracy, no-KV accounting."""
import argparse, json, torch
import torch.nn.functional as F
from h4_signpost import Task
from h4_match import H4
ap=argparse.ArgumentParser(); ap.add_argument('--ckpt',required=True); ap.add_argument('--match',default='learned'); ap.add_argument('--N',type=int,default=64); ap.add_argument('--T',type=int,default=6); ap.add_argument('--d',type=int,default=64); ap.add_argument('--hidden',type=int,default=128); ap.add_argument('--batch',type=int,default=256); ap.add_argument('--batches',type=int,default=40); ap.add_argument('--Ms',default='8,16,32'); ap.add_argument('--out',default='results/probe2.json'); args=ap.parse_args()
dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model=H4(N=args.N,K=64,V=64,d=args.d,hidden=args.hidden,T=args.T).to(dev); model.load_state_dict(torch.load(args.ckpt,map_location=dev)); model.eval()
out={'ckpt':args.ckpt,'match':args.match,'params':sum(p.numel() for p in model.parameters()),'N':args.N,'T':args.T,'d':args.d,'Ms':{}}
def eval_acc(M, mode='learned', match='learned', context_off=False):
    task=Task(N=args.N,M=M,K=64,V=64); accs=[]
    with torch.no_grad():
        for _ in range(args.batches):
            keys,vals,q,dst,y=task.sample(args.batch,dev)
            if context_off:
                keys=torch.full_like(keys,64); vals=torch.full_like(vals,64)
            logits=model(keys,vals,q,dst,mode=mode,match_mode=match)
            accs.append((logits.argmax(-1)==y).float().mean().item())
    return sum(accs)/len(accs)
for M in [int(x) for x in args.Ms.split(',')]: out['Ms'][str(M)]=eval_acc(M)
out['context_off_acc']=eval_acc(16,context_off=True)
out['match_random_acc']=eval_acc(16,match='random')
out['match_hard_acc']=eval_acc(16,match='hard')
out['kv_cache']='none: no attention/KV; state = payload N*d + context rows; recomputed T steps per query'
out['state_bytes_est']=args.N*args.d*4
print(json.dumps(out,indent=1)); open(args.out,'w').write(json.dumps(out,indent=1))
