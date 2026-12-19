#!/usr/bin/env python3
"""H4-v2: learned content addressing (no hard key equality) + generated signpost + dataset-as-context + no KV cache.
Task: key->value/parameter recall; dataset rows in context cells; target selected by learned key similarity, not hard equality.
"""
import argparse, json, math, os, random, time
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------- task ----------------
class Task:
    def __init__(self, N=64, M=16, K=64, V=64, seq=False):
        self.N=N; self.M=M; self.K=K; self.V=V; self.k=int(round(math.log2(N))); assert 1<<self.k==N
        self.seq=seq

    def sample(self, B, device):
        N,M,K,V=self.N,self.M,self.K,self.V
        keys=torch.full((B,N), K, dtype=torch.long, device=device)   # K = empty
        vals=torch.full((B,N), V, dtype=torch.long, device=device)
        q=torch.randint(0,K,(B,),device=device)
        dst=torch.randint(0,N,(B,),device=device)
        # choose M distinct row cells; one gets key q
        cells=torch.stack([torch.randperm(N,device=device)[:M] for _ in range(B)])
        row_keys=torch.randint(0,K,(B,M),device=device)
        row_vals=torch.randint(0,V,(B,M),device=device)
        tgt_pos=torch.randint(0,M,(B,),device=device)
        # ensure target key q at tgt_pos; other row keys != q (resample simple)
        rk=row_keys.clone()
        ar=torch.arange(B,device=device)
        rk[ar,tgt_pos]=q
        for _ in range(3):
            bad=(rk==q[:,None]).sum(1)>1
            if not bad.any(): break
            rk=torch.randint(0,K,(B,M),device=device); rk[ar,tgt_pos]=q
        keys[ar[:,None],cells]=rk
        vals[ar[:,None],cells]=row_vals
        target_val=row_vals[ar,tgt_pos]
        return keys,vals,q,dst,target_val

# ---------------- model ----------------
class H4(nn.Module):
    def __init__(self, N=64, K=64, V=64, d=64, hidden=128, T=6):
        super().__init__()
        self.N=N; self.K=K; self.V=V; self.d=d; self.T=T; self.k=int(round(math.log2(N)))
        self.key_emb=nn.Embedding(K+1,d)
        self.val_emb=nn.Embedding(V+1,d)
        self.pos_emb=nn.Embedding(N,d)
        self.dst_emb=nn.Embedding(N,d)
        self.q_proj=nn.Linear(d,d)
        self.signpost=nn.Sequential(nn.Linear(5*d+1+2*self.k,hidden), nn.GELU(), nn.Linear(hidden,hidden), nn.GELU(), nn.Linear(hidden,self.k))
        self.readout=nn.Sequential(nn.Linear(d,hidden), nn.GELU(), nn.Linear(hidden,V))
        # neighbor index table: for each cell, k neighbors (flip bit b)
        idx=torch.arange(N)[:,None]
        bits=torch.arange(self.k)[None,:]
        nb=idx ^ (1<<bits)
        self.register_buffer('nbr',nb)  # N x k

    def forward(self, keys, vals, q, dst, mode='learned', hard=True, match_mode='learned'):
        B,N=keys.shape[0],self.N
        dev=keys.device
        key_e=self.key_emb(keys)                  # B N d
        val_e=self.val_emb(vals)                  # B N d
        q_e=self.q_proj(self.key_emb(q))[:,None,:].expand(B,N,self.d)
        pos=self.pos_emb(torch.arange(N,device=dev))[None].expand(B,N,self.d)
        dst_e=self.dst_emb(dst)[:,None,:].expand(B,N,self.d)
        # explicit Q_k bit coordinates (helps learned signpost learn direction toward dst; still a learned pointer)
        arangeN=torch.arange(N,device=dev)
        pos_bits=((arangeN[None,:,None]>>torch.arange(self.k,device=dev)[None,None,:])&1).float()*2-1
        pos_bits=pos_bits.expand(B,N,self.k)
        dst_bits=((dst[:,None,None]>>torch.arange(self.k,device=dev)[None,None,:])&1).float()*2-1
        dst_bits=dst_bits.expand(B,N,self.k)
        if match_mode=='hard':
            match=((keys==q[:,None]) & (keys!=self.K)).float()  # B N (unique)
        elif match_mode=='learned':
            qe=self.key_emb(q)[:,None,:]
            score=(key_e*qe).sum(-1)/math.sqrt(self.d)
            score=score.masked_fill(keys==self.K, -1e9)
            match=torch.softmax(score,dim=-1)
        elif match_mode=='random':
            rr=torch.rand_like(val_e[...,0])
            rr=rr.masked_fill(keys==self.K, 0.0)
            match=rr/(rr.sum(-1,keepdim=True)+1e-6)
        else: raise ValueError(match_mode)
        target=match
        payload=val_e*match[:,:,None]            # soft content-addressed payload
        # current cell position embedding/address needed for neighbor direction
        # neighbor logits from [payload, key, q, pos, dst, target]
        for t in range(self.T):
            sx=torch.cat([payload,key_e,q_e,pos,dst_e,target[:,:,None],pos_bits,dst_bits],dim=-1)
            logits=self.signpost(sx)              # B N k
            if mode=='learned':
                w=torch.softmax(logits,dim=-1)
                if hard:
                    # straight-through hard signpost for ablation/eval; soft for grad
                    hardw=F.one_hot(w.argmax(-1),self.k).to(w.dtype)
                    w=hardw + w - w.detach()
            elif mode=='random':
                # random neighbor weights (no learned signpost)
                w=F.one_hot(torch.randint(0,self.k,(B,N),device=dev),self.k).float()
            elif mode=='none':
                # no routing: payload stays where it is
                payload=payload
                continue
            elif mode=='fixed':
                # oracle shortest-path neighbor toward dst (diagnostic upper bound; external signpost)
                # direction bit: first differing bit between cell index and dst; N=2^k
                cell=torch.arange(N,device=dev)[None,:]
                d=dst[:,None]
                diff=cell^d
                # choose bit: highest set bit? Any set bit reduces Hamming distance; pick lowest set bit
                # compute bit index: floor(log2(diff)) for diff>0; if diff==0 -> no move (stay)
                # neighbor table indices: nbr[cell,b]; choose b = lowest set bit
                lb=torch.zeros_like(diff)
                for b in range(self.k):
                    m=(diff & (1<<b))!=0
                    lb=torch.where(m & (lb==0) & (diff!=0), torch.full_like(lb,b+1), lb)
                b=(lb-1).clamp(min=0)
                w=F.one_hot(b,self.k).float()
                # at dst, no move: distribute? keep payload (send to self impossible) -> zero send and keep
                stay=(diff==0)
                w=w*(~stay)[:,:,None].float()
            else:
                raise ValueError(mode)
            # aggregate sends: each source cell sends payload to neighbor selected by w
            # recv[b, cell] = sum over source i,b of w[b,i,b]*payload[b,i] if nbr[i,b]==cell
            # use scatter add
            send=(payload[:,:,None,:]*w[:,:,:,None]).reshape(B,N*self.k,self.d)  # B N*k d
            dest=self.nbr.reshape(-1)  # N*k
            # index per batch
            recv=torch.zeros_like(payload)
            # group by dest; use scatter_add on dim=1
            recv.scatter_add_(1, dest[None,:,None].expand(B,N*self.k,self.d), send)
            # keep payload and add received (so target/source persist; query accumulates)
            payload=payload+recv
        # readout at dst cell: gather
        ar=torch.arange(B,device=dev)
        h=payload[ar,dst]
        return self.readout(h)

def run(mode, args, out):
    torch.manual_seed(args.seed); random.seed(args.seed)
    dev=torch.device('cuda' if (torch.cuda.is_available() and not getattr(args,'cpu',False)) else 'cpu')
    if dev.type=='cpu': torch.set_num_threads(args.threads)
    task=Task(N=args.N,M=args.M,K=args.K,V=args.V)
    model=H4(N=args.N,K=args.K,V=args.V,d=args.d,hidden=args.hidden,T=args.T).to(dev)
    opt=torch.optim.Adam(model.parameters(), lr=args.lr)
    nparams=sum(p.numel() for p in model.parameters())
    t0=time.time(); last=0
    for step in range(1,args.steps+1):
        keys,vals,q,dst,y=task.sample(args.batch,dev)
        logits=model(keys,vals,q,dst,mode=mode,match_mode=args.match)
        loss=F.cross_entropy(logits,y)
        opt.zero_grad(); loss.backward(); opt.step()
        if step%args.log_every==0:
            acc=(logits.argmax(-1)==y).float().mean().item()
            print(f"[{mode}] step={step}/{args.steps} loss={loss.item():.4f} acc={acc:.3f} elapsed={time.time()-t0:.1f}s", flush=True)
    # eval
    model.eval(); accs=[]; losses=[]
    with torch.no_grad():
        for _ in range(args.eval_batches):
            keys,vals,q,dst,y=task.sample(args.batch,dev)
            logits=model(keys,vals,q,dst,mode=mode,match_mode=args.match)
            losses.append(F.cross_entropy(logits,y).item())
            accs.append((logits.argmax(-1)==y).float().mean().item())
    res={'mode':mode,'match':args.match,'N':args.N,'M':args.M,'T':args.T,'d':args.d,'hidden':args.hidden,'params':nparams,
         'steps':args.steps,'eval_acc':sum(accs)/len(accs),'eval_loss':sum(losses)/len(losses),
         'elapsed_s':time.time()-t0,'threads':args.threads,'seed':args.seed}
    torch.save(model.state_dict(), os.path.join('results', f'model_{mode}_{args.match}_{args.seed}.pt'))
    print("RESULT", json.dumps(res,ensure_ascii=False), flush=True)
    out.append(res)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--modes',default='learned,random,none,fixed')
    ap.add_argument('--N',type=int,default=64); ap.add_argument('--M',type=int,default=16)
    ap.add_argument('--K',type=int,default=64); ap.add_argument('--V',type=int,default=64)
    ap.add_argument('--d',type=int,default=64); ap.add_argument('--hidden',type=int,default=128)
    ap.add_argument('--T',type=int,default=6); ap.add_argument('--batch',type=int,default=128)
    ap.add_argument('--steps',type=int,default=3000); ap.add_argument('--lr',type=float,default=3e-3)
    ap.add_argument('--log_every',type=int,default=250); ap.add_argument('--eval_batches',type=int,default=20)
    ap.add_argument('--threads',type=int,default=16); ap.add_argument('--seed',type=int,default=20261219)
    ap.add_argument('--out',default='results.json'); ap.add_argument('--cpu',action='store_true'); ap.add_argument('--match',default='learned')
    args=ap.parse_args(); out=[]
    for mode in [m.strip() for m in args.modes.split(',') if m.strip()]:
        run(mode,args,out)
    with open(args.out,'w') as f: json.dump({'args':vars(args),'results':out},f,ensure_ascii=False,indent=1)
    print("WROTE",args.out)
if __name__=='__main__': main()