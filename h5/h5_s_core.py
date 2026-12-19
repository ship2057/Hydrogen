#!/usr/bin/env python3
"""H5-S v0.1 — clean-room state core (new weights; no H4/H3 weights).
Task: register-machine execution. 8 registers (0..15), K instructions (set/add/xor/sub),
each instruction has (op,target,arg). H5 state core holds 64 Q6 cells, runs T=K local
steps with cube messages + broadcast structured instruction, outputs final 8 registers.
No attention, no KV cache, no language parser (H5-R will produce instructions later).
"""
import argparse, json, math, os, random, time
import torch, torch.nn as nn, torch.nn.functional as F

OPS=4; V=16; R=4; N=64; D=64; K=6; HID=128

def simulate(init, prog):
    # init B,R; prog B,K,3 (op,target,arg)
    B,T,_=prog.shape; reg=init.clone(); out=[]
    for t in range(T):
        op=prog[:,t,0]; tgt=prog[:,t,1]; arg=prog[:,t,2]; ar=torch.arange(B,device=init.device)
        cur=reg[ar,tgt]
        if True:
            # vectorized with one-hot target
            oh=F.one_hot(tgt,R).float()
            new=torch.where(op[:,None]==0, arg.float()[:,None],
                torch.where(op[:,None]==1, (cur.float()+arg.float())[:,None],
                torch.where(op[:,None]==2, (cur^arg)[:,None], (cur.float()-arg.float())[:,None])))
            # wait: op per sample; above op[:,None] but cur per target; need per sample scalar, not R
        # scalar per sample (simpler loop)
        for b in range(B):
            o=int(op[b]); tg=int(tgt[b]); a=int(arg[b]); c=int(reg[b,tg])
            if o==0: reg[b,tg]=a%V
            elif o==1: reg[b,tg]=(c+a)%V
            elif o==2: reg[b,tg]=c^a
            else: reg[b,tg]=(c-a)%V
    return reg

class H5StateCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.reg=nn.Embedding(V,D); self.op=nn.Embedding(OPS,D); self.tgt=nn.Embedding(R,D); self.arg=nn.Embedding(V,D)
        self.pos=nn.Embedding(N,D)
        self.inst=nn.Sequential(nn.Linear(3*D,HID), nn.GELU(), nn.Linear(HID,D))
        self.cell=nn.Sequential(nn.Linear(4*D+1,HID), nn.GELU(), nn.Linear(HID,D))
        self.head=nn.Linear(D,V)
        nbr=torch.arange(N)[:,None] ^ (1<<torch.arange(K)[None,:])
        self.register_buffer('nbr',nbr)
    def forward(self, init, prog, mode='full'):
        B,T,_=prog.shape; dev=init.device
        h=torch.zeros(B,N,D,device=dev)
        if mode!='state_zero':
            h[:,:R,:]=self.reg(init)+self.pos.weight[:R][None]
        pos=self.pos.weight[None].expand(B,N,D)
        for t in range(T):
            op=prog[:,t,0]; tg=prog[:,t,1]; ag=prog[:,t,2]
            u=self.inst(torch.cat([self.op(op),self.tgt(tg),self.arg(ag)],dim=-1)) if mode!='inst_off' else torch.zeros(B,D,device=dev)
            if mode=='no_neighbor':
                hn=torch.zeros_like(h)
            else:
                hn=h[:,self.nbr,:].sum(2)  # B,N,D
            # explicit target-cell flag from the route (H5-R would supply it); still no attention
            tmask=F.one_hot(tg,R).float()[:,:,None].expand(B,R,1)
            tmask=torch.cat([tmask,torch.zeros(B,N-R,1,device=dev)],dim=1)
            x=torch.cat([h,hn,u[:,None,:].expand(B,N,D),pos,tmask],dim=-1)
            h=h+self.cell(x)
        return self.head(h[:,:R,:])

class TFExec(nn.Module):
    def __init__(self,d=64,layers=2,heads=4,ffn=128):
        super().__init__()
        self.reg=nn.Embedding(V,d); self.op=nn.Embedding(OPS,d); self.tgt=nn.Embedding(R,d); self.arg=nn.Embedding(V,d)
        self.pos=nn.Embedding(R+64,d)
        self.layers=nn.ModuleList([nn.TransformerEncoderLayer(d_model=d,nhead=heads,dim_feedforward=ffn,batch_first=True,activation='gelu',norm_first=True) for _ in range(layers)])
        self.norm=nn.LayerNorm(d); self.head=nn.Linear(d,V)
    def forward(self, init, prog):
        B,T,_=prog.shape; dev=init.device
        reg=self.reg(init)+self.pos.weight[:R][None]  # B,R,d
        ops=self.op(prog[:,:,0])+self.tgt(prog[:,:,1])+self.arg(prog[:,:,2])+self.pos.weight[R:R+T][None]
        x=torch.cat([reg,ops],dim=1)
        for l in self.layers: x=l(x)
        return self.head(self.norm(x[:,:R,:]))

def sample(B, Klen, dev):
    init=torch.randint(0,V,(B,R),device=dev)
    prog=torch.empty((B,Klen,3),dtype=torch.long,device=dev)
    prog[:,:,0]=torch.randint(0,OPS,(B,Klen),device=dev)
    prog[:,:,1]=torch.randint(0,R,(B,Klen),device=dev)
    prog[:,:,2]=torch.randint(0,V,(B,Klen),device=dev)
    y=simulate(init,prog)
    return init,prog,y

def run(args):
    torch.manual_seed(args.seed); random.seed(args.seed)
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if dev.type=='cpu': torch.set_num_threads(int(os.environ.get('H5_THREADS','8')))
    m=H5StateCore().to(dev) if args.model=='h5' else TFExec(d=args.d,layers=args.layers).to(dev)
    params=sum(p.numel() for p in m.parameters()); print('model',args.model,'params',params,'dev',dev,flush=True)
    opt=torch.optim.Adam(m.parameters(),lr=args.lr); t0=time.time()
    for step in range(1,args.steps+1):
        init,prog,y=sample(args.batch,args.Klen,dev)
        mode=args.mode if args.model=='h5' else 'full'
        logits=m(init,prog,mode=mode) if args.model=='h5' else m(init,prog)
        loss=F.cross_entropy(logits.reshape(-1,V), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step%args.log_every==0:
            acc=(logits.argmax(-1)==y).all(-1).float().mean().item()
            print(f'step {step}/{args.steps} loss {loss.item():.4f} allreg_acc {acc:.3f} elapsed {time.time()-t0:.1f}s',flush=True)
    # eval Klen + longer generalization
    res={'model':args.model,'mode':args.mode,'params':params,'K_train':args.Klen,'steps':args.steps,'seed':args.seed,'batch':args.batch}
    for Kt in [args.Klen,8,16]:
        a=[]; l=[]
        with torch.no_grad():
            for _ in range(args.eval_batches):
                init,prog,y=sample(args.batch,Kt,dev)
                logits=m(init,prog,mode=args.mode) if args.model=='h5' else m(init,prog)
                a.append((logits.argmax(-1)==y).all(-1).float().mean().item()); l.append(F.cross_entropy(logits.reshape(-1,V),y.reshape(-1)).item())
        res[f'acc_K{Kt}']=sum(a)/len(a); res[f'loss_K{Kt}']=sum(l)/len(l)
    res['elapsed_s']=time.time()-t0
    print('RESULT',json.dumps(res,ensure_ascii=False),flush=True); json.dump(res,open(args.out,'w'),indent=1); torch.save(m.state_dict(),args.out.replace('.json','.pt'))

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--model',default='h5'); ap.add_argument('--mode',default='full'); ap.add_argument('--steps',type=int,default=8000); ap.add_argument('--batch',type=int,default=256); ap.add_argument('--lr',type=float,default=3e-3); ap.add_argument('--Klen',type=int,default=4); ap.add_argument('--eval_batches',type=int,default=20); ap.add_argument('--log_every',type=int,default=1000); ap.add_argument('--seed',type=int,default=20261219); ap.add_argument('--d',type=int,default=64); ap.add_argument('--layers',type=int,default=2); ap.add_argument('--out',default='results/h5_s.json')
    run(ap.parse_args())