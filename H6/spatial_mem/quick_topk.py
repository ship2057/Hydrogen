import json, numpy as np, torch
from spatial_kv import SpatialKV
from train_spatial_kv import train, eval_acc, make_batch
Ms=[1,2,4,8,16,32]; out={}
for k in [1,4,8]:
    m=SpatialKV(topk=k); train(m,2000,8,20261220,'cuda'); out[str(k)]={str(M):eval_acc(m,M,device='cuda') for M in Ms}; print('topk',k,out[str(k)],flush=True)
json.dump(out,open('results_topk.json','w'),indent=2)
