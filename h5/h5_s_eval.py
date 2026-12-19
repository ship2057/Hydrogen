#!/usr/bin/env python3
"""H5-S v0.1 evaluation: ablation modes, K generalization, host latency, params/state."""
import argparse,json,time,torch,statistics
from h5_s_core import H5StateCore, TFExec, sample, R, V
torch.set_num_threads(8)
ap=argparse.ArgumentParser(); ap.add_argument('--h5',required=True); ap.add_argument('--tf',required=True); ap.add_argument('--K',type=int,default=4); ap.add_argument('--batches',type=int,default=20); ap.add_argument('--out',default='results/h5_eval.json'); a=ap.parse_args()
dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
h5=H5StateCore().to(dev); h5.load_state_dict(torch.load(a.h5,map_location=dev)); h5.eval()
tf=TFExec().to(dev); tf.load_state_dict(torch.load(a.tf,map_location=dev)); tf.eval()
out={'h5_params':sum(p.numel() for p in h5.parameters()),'tf_params':sum(p.numel() for p in tf.parameters()),
     'h5_state_bytes':64*64*4,'tf_note':'encoder Transformer; attention, no KV cache for one-shot; attention memory not counted as state'}
def ev(model,kind,mode='full',K=4):
    acc=[]; loss=[]
    with torch.no_grad():
        for _ in range(a.batches):
            init,prog,y=sample(256,K,dev)
            logits=model(init,prog,mode=mode) if kind=='h5' else model(init,prog)
            acc.append((logits.argmax(-1)==y).all(-1).float().mean().item()); loss.append(torch.nn.functional.cross_entropy(logits.reshape(-1,V),y.reshape(-1)).item())
    return sum(acc)/len(acc),sum(loss)/len(loss)
out['h5']={}; out['tf']={}
for K in [4,8,16]:
    for mode in (['full','state_zero','inst_off','no_neighbor'] if K==4 else ['full']):
        ac,lo=ev(h5,'h5',mode,K); out['h5'][f'{mode}_K{K}']={'acc':ac,'loss':lo}
    ac,lo=ev(tf,'tf','full',K); out['tf'][f'K{K}']={'acc':ac,'loss':lo}
# latency batch=1, 100 reps
def lat(model,kind,n=100):
    ts=[]; ok=0
    with torch.no_grad():
        for _ in range(n):
            init,prog,y=sample(1,4,dev); t=time.perf_counter(); logits=model(init,prog) if kind=='tf' else model(init,prog,mode='full'); ts.append(time.perf_counter()-t); ok+=(logits.argmax(-1)==y).all().item()
    return {'batch1_ms_mean':1000*statistics.mean(ts),'batch1_ms_p50':1000*statistics.median(ts),'acc':ok/n}
out['h5_latency']=lat(h5,'h5'); out['tf_latency']=lat(tf,'tf')
print(json.dumps(out,indent=1)); json.dump(out,open(a.out,'w'),indent=1)
