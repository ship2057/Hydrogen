import sys, time, random, numpy as np, torch
import data_gen_v2 as D
from h5r_v2_core import H5RSeq2Seq
from train_h5r_v2 import loss_fn
dev=torch.device('cuda')
mode=sys.argv[1] if len(sys.argv)>1 else 'single'; steps=int(sys.argv[2]) if len(sys.argv)>2 else 300; kov=int(sys.argv[3]) if len(sys.argv)>3 else 4
rng=random.Random(7)
def batch(bsz):
    srcs=[]; tgts=[]
    for _ in range(bsz):
        if mode=='single': ex=D.sample_register(rng, D.REG_TRAIN_T[0], k_override=(kov if kov>0 else None))
        elif mode=='two': ex=D.sample_register(rng, D.REG_TRAIN_T[rng.randrange(4)], k_override=(kov if kov>0 else None))
        else: ex=D.sample_train_example(rng)
        srcs.append(D.encode_prompt(ex['prompt'])); tgts.append(D.route_to_tokens(ex['route']))
    L=max(len(x) for x in srcs); T=max(len(y) for y in tgts); B=len(srcs)
    src_ids=torch.zeros(B,L,dtype=torch.long); src_lens=torch.tensor([len(x) for x in srcs]); tgt=torch.zeros(B,T,dtype=torch.long)
    for i,(x,y) in enumerate(zip(srcs,tgts)): src_ids[i,:len(x)]=torch.tensor(x); tgt[i,:len(y)]=torch.tensor(y)
    return src_ids.to(dev), src_lens.to(dev), tgt.to(dev)
torch.manual_seed(3); np.random.seed(3)
m=H5RSeq2Seq(D.SRC_VOCAB,d=128,enc_layers=2,dec_layers=2,nhead=4,ffn=256,dropout=0.05).to(dev)
opt=torch.optim.AdamW(m.parameters(),lr=1e-3,betas=(0.9,0.98),weight_decay=0.01)
t0=time.time()
for step in range(1,steps+1):
    for g in opt.param_groups: g['lr']=1e-3*min(1.0,step/100.0)
    s,l,t=batch(128)
    loss,acc=loss_fn(m,s,l,t); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    if step in (1,50,100,150,200,250,300,steps):
        # quick exact eval 32 fresh
        ev=batch(32); m.eval()
        with torch.no_grad():
            hs=m.generate(ev[0],ev[1]); exs=[D.decode_route_tokens(h) for h in hs]
        m.train()
        print(f'[{mode} k={kov}] step {step} loss {loss.item():.4f} train_tok {acc:.4f} elapsed {time.time()-t0:.1f}s', flush=True)
        if step in (100,steps):
            for h in hs[:3]: print('   pred', D.route_to_str(D.decode_route_tokens(h)) if D.decode_route_tokens(h) else h[:10], flush=True)
            print('   gt  ', D.route_to_str(D.decode_route_tokens(ev[2][0].tolist())) if False else '', flush=True)