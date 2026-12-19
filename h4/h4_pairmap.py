#!/usr/bin/env python3
"""H4-v2 R1-style pair-map-in-context copy:
N=64 Q6; M pairs: target cell IDs are keys, tokens are values, rows live at random source cells (pair map = dataset context);
query target ID; destination=target; route token source->target via generated signpost; no fixed pairing; no hidden pair map; no KV.
"""
import argparse, json, math, os, random, time
import torch, torch.nn as nn, torch.nn.functional as F
from h4_match import H4

class PairMapTask:
    def __init__(self, N=64, M=16, V=64):
        self.N=N; self.M=M; self.V=V; self.K=N  # keys are target cell IDs 0..N-1; empty=K
    def sample(self,B,dev):
        N,M,V=self.N,self.M,self.V; K=self.K
        keys=torch.full((B,N),K,dtype=torch.long,device=dev)
        vals=torch.full((B,N),V,dtype=torch.long,device=dev)
        perm=torch.rand(B,N,device=dev).argsort(dim=1)
        src=perm[:,:M]; tgt=perm[:,M:2*M]
        tok=torch.randint(0,V,(B,M),device=dev)
        ar=torch.arange(B,device=dev)
        keys[ar[:,None],src]=tgt
        vals[ar[:,None],src]=tok
        j=torch.randint(0,M,(B,),device=dev)
        q=tgt[ar,j]
        y=tok[ar,j]
        dst=q.clone()
        return keys,vals,q,dst,y

def run(args):
    torch.manual_seed(args.seed); random.seed(args.seed)
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); torch.set_num_threads(args.threads)
    task=PairMapTask(N=args.N,M=args.M,V=args.V)
    model=H4(N=args.N,K=task.K,V=args.V,d=args.d,hidden=args.hidden,T=args.T).to(dev)
    opt=torch.optim.Adam(model.parameters(),lr=args.lr); t0=time.time()
    for step in range(1,args.steps+1):
        keys,vals,q,dst,y=task.sample(args.batch,dev)
        logits=model(keys,vals,q,dst,mode='learned',match_mode=args.match)
        loss=F.cross_entropy(logits,y); opt.zero_grad(); loss.backward(); opt.step()
        if step%args.log_every==0:
            print(f"[pairmap/{args.match}] step={step}/{args.steps} loss={loss.item():.4f} acc={(logits.argmax(-1)==y).float().mean().item():.3f} elapsed={time.time()-t0:.1f}s",flush=True)
    model.eval(); accs=[]; losses=[]
    with torch.no_grad():
        for _ in range(args.eval_batches):
            keys,vals,q,dst,y=task.sample(args.batch,dev)
            logits=model(keys,vals,q,dst,mode='learned',match_mode=args.match)
            losses.append(F.cross_entropy(logits,y).item()); accs.append((logits.argmax(-1)==y).float().mean().item())
    out={'task':'pairmap_in_context','mode':'learned','match':args.match,'N':args.N,'M':args.M,'T':args.T,'params':sum(p.numel() for p in model.parameters()),'steps':args.steps,'eval_acc':sum(accs)/len(accs),'eval_loss':sum(losses)/len(losses),'elapsed_s':time.time()-t0,'seed':args.seed,'chance':1/args.V,'no_fixed_pair':True,'no_KV':True}
    torch.save(model.state_dict(),f'results/model_pairmap_{args.match}_{args.seed}.pt')
    print('RESULT',json.dumps(out,ensure_ascii=False),flush=True); open(args.out,'w').write(json.dumps(out,ensure_ascii=False,indent=1))
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--N',type=int,default=64); ap.add_argument('--M',type=int,default=16); ap.add_argument('--V',type=int,default=64); ap.add_argument('--T',type=int,default=6); ap.add_argument('--d',type=int,default=64); ap.add_argument('--hidden',type=int,default=128); ap.add_argument('--batch',type=int,default=256); ap.add_argument('--steps',type=int,default=12000); ap.add_argument('--lr',type=float,default=3e-3); ap.add_argument('--log_every',type=int,default=2000); ap.add_argument('--eval_batches',type=int,default=40); ap.add_argument('--threads',type=int,default=16); ap.add_argument('--seed',type=int,default=20261219); ap.add_argument('--match',default='learned'); ap.add_argument('--out',default='results/pairmap.json')
    run(ap.parse_args())