#!/usr/bin/env python3
"""Pair-map-in-context probe: M scaling, context-off, match ablation, route ablation."""
import argparse, json, torch
from h4_pairmap import PairMapTask
from h4_match import H4
ap=argparse.ArgumentParser(); ap.add_argument('--ckpt',required=True); ap.add_argument('--N',type=int,default=64); ap.add_argument('--V',type=int,default=64); ap.add_argument('--T',type=int,default=6); ap.add_argument('--d',type=int,default=64); ap.add_argument('--hidden',type=int,default=128); ap.add_argument('--batch',type=int,default=256); ap.add_argument('--batches',type=int,default=40); ap.add_argument('--Ms',default='8,16,32'); ap.add_argument('--out',default='results/probe_pairmap.json'); args=ap.parse_args()
dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model=H4(N=args.N,K=args.N,V=args.V,d=args.d,hidden=args.hidden,T=args.T).to(dev); model.load_state_dict(torch.load(args.ckpt,map_location=dev)); model.eval()
out={'ckpt':args.ckpt,'params':sum(p.numel() for p in model.parameters()),'N':args.N,'T':args.T,'Ms':{}}
def acc(M,match='learned',mode='learned',context_off=False):
    task=PairMapTask(N=args.N,M=M,V=args.V); a=[]
    with torch.no_grad():
        for _ in range(args.batches):
            keys,vals,q,dst,y=task.sample(args.batch,dev)
            if context_off: keys=torch.full_like(keys,args.N); vals=torch.full_like(vals,args.V)
            logits=model(keys,vals,q,dst,mode=mode,match_mode=match); a.append((logits.argmax(-1)==y).float().mean().item())
    return sum(a)/len(a)
for M in [int(x) for x in args.Ms.split(',')]: out['Ms'][str(M)]=acc(M)
out['context_off_acc']=acc(16,context_off=True); out['match_random_acc']=acc(16,match='random'); out['route_random_acc']=acc(16,mode='random'); out['route_none_acc']=acc(16,mode='none'); out['chance']=1/args.V
out['no_KV']=True; out['no_fixed_pair']=True; out['state_bytes_est']=args.N*args.d*4
print(json.dumps(out,indent=1)); open(args.out,'w').write(json.dumps(out,indent=1))
