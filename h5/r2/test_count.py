import json, random, numpy as np, torch
import data_gen_v2 as D
from h5r_v2_core import H5RSeq2Seq
from train_h5r_v2 import load_train_data, make_batch, loss_fn, encode_eval
dev=torch.device('cuda')
inp, inp_off, tgt, tgt_off, N, hashes = load_train_data('data')
first_tok=np.array([int(tgt[int(tgt_off[i])]) for i in range(N)])
idx=np.where(first_tok==D.OUT_T_COUNT)[0]
torch.manual_seed(1); np.random.seed(1); random.seed(1)
m=H5RSeq2Seq(D.SRC_VOCAB,d=128,enc_layers=2,dec_layers=2,nhead=4,ffn=256,dropout=0.1).to(dev)
opt=torch.optim.AdamW(m.parameters(),lr=1e-3,betas=(0.9,0.98),weight_decay=0.01)
rng=np.random.default_rng(0)
for step in range(1,151):
    idxb=rng.choice(idx,size=256,replace=False)
    s,l,t=make_batch(idxb,inp,inp_off,tgt,tgt_off,dev)
    loss,acc=loss_fn(m,s,l,t); opt.zero_grad(); loss.backward(); opt.step()
    if step in (50,100,150): print('step',step,'loss',round(loss.item(),4),'tok_acc',round(acc,4),flush=True)
m.eval()
rng2=random.Random(99)
fresh=[D.sample_count_char(rng2, D.COUNT_TRAIN_TEMPLATES[rng2.randrange(len(D.COUNT_TRAIN_TEMPLATES))], 'train') for _ in range(10)]
ev=json.load(open('data/eval_seen.json')); ev=[x for x in ev if x['family']=='count_char'][:10]
for label, exs in [('FRESH_TRAIN', fresh), ('EVAL_SEEN', ev)]:
    for ex in exs[:4]:
        ids=D.encode_prompt(ex['prompt']); x=torch.tensor([ids],dtype=torch.long,device=dev); ln=torch.tensor([len(ids)],device=dev)
        h=m.generate(x,ln)[0]
        print(label,'PROMPT:',ex['prompt'][:90])
        print('   GT:',D.route_to_str(ex['route']),' PRED:',D.route_to_str(D.decode_route_tokens(h)) if D.decode_route_tokens(h) else ('RAW '+str(h[:12])))
    # batch metrics
    cor=0; tokok=0; tott=0
    for i in range(0,len(exs),10):
        ch=exs[i:i+10]; si,sl=encode_eval(ch); hs=m.generate(si.to(dev),sl.to(dev))
        for e,hh in zip(ch,hs):
            cor+=int(D.decode_route_tokens(hh)==e['route']); gt=D.route_to_tokens(e['route']); L=min(len(hh),len(gt)); tokok+=sum(1 for a,b in zip(hh[:L],gt[:L]) if a==b); tott+=max(len(hh),len(gt))
    print(label,'exact',cor/len(exs),'tok',tokok/max(1,tott),flush=True)