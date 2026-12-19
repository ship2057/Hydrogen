#!/usr/bin/env python3
"""H4 Transformer baseline B: attention over dataset rows (cross-attention), 2 layers, d=64, 4 heads, ffn=128.
Rows are key+value tokens; query key attends to rows and predicts the value. K/V cache of rows is the standard cost.
"""
import argparse, json, os, random, time
import torch, torch.nn as nn, torch.nn.functional as F
from h4_transformer import SeqTask

class RowBlock(nn.Module):
    def __init__(self,d,heads,ffn):
        super().__init__()
        self.attn=nn.MultiheadAttention(d,heads,batch_first=True)
        self.n1=nn.LayerNorm(d); self.n2=nn.LayerNorm(d)
        self.mlp=nn.Sequential(nn.Linear(d,ffn),nn.GELU(),nn.Linear(ffn,d))
    def forward(self,q,rows):
        a,_=self.attn(self.n1(q),rows,rows,need_weights=False); q=q+a
        q=q+self.mlp(self.n2(q)); return q

class RowTransformer(nn.Module):
    def __init__(self,K=64,V=64,M=16,d=64,layers=2,heads=4,ffn=128):
        super().__init__(); self.M=M; self.d=d
        self.key_emb=nn.Embedding(K,d); self.val_emb=nn.Embedding(V,d); self.pos=nn.Embedding(M,d)
        self.layers=nn.ModuleList([RowBlock(d,heads,ffn) for _ in range(layers)])
        self.out=nn.Linear(d,V)
    def forward(self,rk,rv,q):
        B,M=rk.shape; dev=rk.device
        rows=self.key_emb(rk)+self.val_emb(rv)+self.pos(torch.arange(M,device=dev))[None]
        qq=self.key_emb(q)[:,None,:]
        for blk in self.layers: qq=blk(qq,rows)
        return self.out(qq[:,0])

def eval_task(model,task,args,dev):
    model.eval(); acc=[]; ts=[]
    with torch.no_grad():
        for _ in range(args.eval_batches):
            rk,rv,q,y=task.sample(args.batch,dev); t=time.time(); logits=model(rk,rv,q); ts.append(time.time()-t); acc.append((logits.argmax(-1)==y).float().mean().item())
    return sum(acc)/len(acc), sum(ts)/len(ts)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--steps',type=int,default=3000); ap.add_argument('--batch',type=int,default=128); ap.add_argument('--lr',type=float,default=3e-3); ap.add_argument('--d',type=int,default=64); ap.add_argument('--layers',type=int,default=2); ap.add_argument('--heads',type=int,default=4); ap.add_argument('--ffn',type=int,default=128); ap.add_argument('--M',type=int,default=16); ap.add_argument('--seed',type=int,default=20261219); ap.add_argument('--eval_batches',type=int,default=20); ap.add_argument('--log_every',type=int,default=500); ap.add_argument('--cpu',action='store_true'); ap.add_argument('--out',default='results/rowtransformer.json'); ap.add_argument('--kvabl',action='store_true')
    args=ap.parse_args(); torch.manual_seed(args.seed); random.seed(args.seed); dev=torch.device('cpu')
    torch.set_num_threads(int(os.environ.get('H4_THREADS','4')))
    kv=SeqTask('kv',M=args.M); kv_u=SeqTask('kv_unique',M=args.M); pm=SeqTask('pairmap',M=args.M)
    model=RowTransformer(M=args.M,d=args.d,layers=args.layers,heads=args.heads,ffn=args.ffn).to(dev)
    params=sum(p.numel() for p in model.parameters()); print('params',params,flush=True)
    opt=torch.optim.Adam(model.parameters(),lr=args.lr); t0=time.time()
    for step in range(1,args.steps+1):
        loss=0
        for task in (kv,pm):
            rk,rv,q,y=task.sample(args.batch,dev); loss=loss+F.cross_entropy(model(rk,rv,q),y)
        opt.zero_grad(); loss.backward(); opt.step()
        if step%args.log_every==0: print(f'step {step}/{args.steps} loss {loss.item()/2:.4f} elapsed {time.time()-t0:.1f}s',flush=True)
    acc_kv,lat_kv=eval_task(model,kv,args,dev); acc_kvu,lat_kvu=eval_task(model,kv_u,args,dev); acc_pm,lat_pm=eval_task(model,pm,args,dev)
    # context-shuffle / context-off diagnostic (pairmap rows shuffled? query still key; shuffle values only -> drop)
    out={'model':'row_transformer_cross_attention','params':params,'M':args.M,'d':args.d,'layers':args.layers,'heads':args.heads,'ffn':args.ffn,'steps':args.steps,'batch':args.batch,'seed':args.seed,'kv_acc':acc_kv,'kv_unique_acc':acc_kvu,'pairmap_acc':acc_pm,'latency_s_kv':lat_kv,'latency_s_kv_unique':lat_kvu,'latency_s_pairmap':lat_pm,'elapsed_s':time.time()-t0,'chance':1/64,'kv_cache_bytes_est':2*args.layers*args.M*args.d*4,'params_plus_kv_est':params+2*args.layers*args.M*args.d*4,'note':'cross-attention K/V over M rows; KV cache size reported if rows cached'}
    print('RESULT',json.dumps(out,ensure_ascii=False),flush=True); json.dump(out,open(args.out,'w'),indent=1); torch.save(model.state_dict(),args.out.replace('.json','.pt'))
if __name__=='__main__': main()
