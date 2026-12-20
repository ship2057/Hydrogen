import json, torch
from spatial_kv import SpatialKV
from train_spatial_kv import train, eval_acc
Ms=[1,2,4,8,16,32]; m=SpatialKV(topk=4); train(m,2000,8,20261220,'cuda'); out={str(M):eval_acc(m,M,device='cuda') for M in Ms}; print('normal',out,flush=True); z={str(M):eval_acc(lambda k,v,q: m(k,v,q,zero_addr=True),M,device='cuda') for M in Ms}; print('zero',z,flush=True); json.dump({'normal':out,'zero_addr':z},open('results_zero_top4.json','w'),indent=2)
