#!/usr/bin/env python3
"""Host latency/state comparison: H4 (PyTorch CPU) vs row-attention Transformer (CPU), batch=1."""
import json, time, torch, statistics
from h4_match import H4
from h4_transformer_row import RowTransformer
from h4_signpost import Task as KVTask
from h4_pairmap import PairMapTask
import torch.nn.functional as F

torch.set_num_threads(4)
def bench_h4(ckpt, task, name, n=100):
    m=H4(N=64,K=64,V=64,d=64,hidden=128,T=6); m.load_state_dict(torch.load(ckpt,map_location='cpu')); m.eval()
    torch.manual_seed(7); keys,vals,q,dst,y=task.sample(1,torch.device('cpu')); ts=[]; ok=0
    with torch.no_grad():
        for i in range(n):
            keys,vals,q,dst,y=task.sample(1,torch.device('cpu'))
            t=time.perf_counter(); p=m(keys,vals,q,dst,mode='learned',match_mode='learned').argmax(-1); ts.append(time.perf_counter()-t); ok+=(p==y).item()
    return {'name':name,'params':sum(x.numel() for x in m.parameters()),'state_bytes':64*64*4,'latency_ms_mean':1000*statistics.mean(ts),'latency_ms_p50':1000*statistics.median(ts),'acc':ok/n,'task':date(task)}
def date(task): return 'pairmap' if isinstance(task,PairMapTask) else 'kv'
def bench_tf(ckpt, task, n=100):
    m=RowTransformer(M=16); m.load_state_dict(torch.load(ckpt,map_location='cpu')); m.eval(); ts=[]; ok=0
    with torch.no_grad():
        for i in range(n):
            # use SeqTask rows; derive from cell task
            if isinstance(task,PairMapTask):
                keys,vals,q,dst,y=task.sample(1,torch.device('cpu')); mask=(keys!=task.K).long(); idx=torch.argsort(mask,descending=True,dim=1)[:,:task.M]; rk=keys.gather(1,idx); rv=vals.gather(1,idx)
            else:
                keys,vals,q,dst,y=task.sample(1,torch.device('cpu')); mask=(keys!=task.K).long(); idx=torch.argsort(mask,descending=True,dim=1)[:,:task.M]; rk=keys.gather(1,idx); rv=vals.gather(1,idx)
            t=time.perf_counter(); p=m(rk,rv,q).argmax(-1); ts.append(time.perf_counter()-t); ok+=(p==y).item()
    return {'name':'row_transformer','params':sum(x.numel() for x in m.parameters()),'state_bytes':2*2*16*64*4,'latency_ms_mean':1000*statistics.mean(ts),'latency_ms_p50':1000*statistics.median(ts),'acc':ok/n,'task':date(task)}
out={}
out['h4_pairmap']=bench_h4('results/model_pairmap_learned_20261219.pt',PairMapTask(N=64,M=16,V=64),'h4_pairmap')
out['h4_kv']=bench_h4('results/model_match_learned_20261220.pt',KVTask(N=64,M=16,K=64,V=64),'h4_kv')
out['tf_pairmap']=bench_tf('results/rowtransformer/row_m16_20261219.pt',PairMapTask(N=64,M=16,V=64))
out['tf_kv']=bench_tf('results/rowtransformer/row_m16_20261219.pt',KVTask(N=64,M=16,K=64,V=64))
print(json.dumps(out,indent=1)); json.dump(out,open('results/host_latency_compare.json','w'),indent=1)
