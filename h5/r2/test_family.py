import sys, json, random, numpy as np, torch
import data_gen_v2 as D
from h5r_v2_core import H5RSeq2Seq
from train_h5r_v2 import load_train_data, make_batch, loss_fn, eval_examples
fam=sys.argv[1]; steps=int(sys.argv[2]); lr=float(sys.argv[3]) if len(sys.argv)>3 else 1e-3; d=int(sys.argv[4]) if len(sys.argv)>4 else 128; nhead=4 if d==128 else 8; ffn=2*d
dev=torch.device('cuda')
inp, inp_off, tgt, tgt_off, N, hashes = load_train_data('data')
first_tok=np.array([int(tgt[int(tgt_off[i])]) for i in range(N)])
idx=np.where(first_tok==(D.OUT_T_COUNT if fam=='count' else D.OUT_T_REG))[0]
torch.manual_seed(1); np.random.seed(1); random.seed(1)
m=H5RSeq2Seq(D.SRC_VOCAB,d=d,enc_layers=2,dec_layers=2,nhead=nhead,ffn=ffn,dropout=0.1).to(dev)
opt=torch.optim.AdamW(m.parameters(),lr=lr,betas=(0.9,0.98),weight_decay=0.01)
rng=np.random.default_rng(0); t0=0
import time; t0=time.time()
evs={}
for sp in ['seen','test_templates']:
    evs[sp]=json.load(open(f'data/eval_{sp}.json'))
    evs[sp]=[x for x in evs[sp] if (x['family']=='count_char')==(fam=='count')][:128]
for step in range(1,steps+1):
    for g in opt.param_groups: g['lr']=lr*min(1.0, step/200.0)
    idxb=rng.choice(idx,size=256,replace=False)
    s,l,t=make_batch(idxb,inp,inp_off,tgt,tgt_off,dev)
    loss,acc=loss_fn(m,s,l,t); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    if step%250==0 or step==steps:
        out={}
        for sp,exs in evs.items():
            ev=eval_examples(m,exs,dev,batch=64); out[sp]={'exact':round(ev['exact'],4),'tok':round(ev['tok_acc'],4)}
        print(f'[{fam} d={d} lr={lr}] step {step} loss {loss.item():.4f} train_tok {acc:.4f} eval {out} elapsed {time.time()-t0:.1f}s',flush=True)