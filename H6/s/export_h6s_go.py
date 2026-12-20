import json, os, sys, torch
sys.path.insert(0, '/home/ship-2057/项目-未知/Hydrogen/H6/s')
import h6s_core as C
torch.set_num_threads(1)
ck_path = '/home/ship-2057/项目-未知/Hydrogen/H6/s/results/h6s_snake_none_seed20261219.pt'
model = C.load_model(ck_path, device='cpu')
ck = torch.load(ck_path, map_location='cpu', weights_only=False)
sd = ck['state_dict']
keys = ['cell_type_emb','task_emb.weight','rop_emb.weight','reg_emb.weight','arg_emb.weight','reg_val_emb.weight',
        'inst_in.0.weight','inst_in.0.bias','inst_in.2.weight','inst_in.2.bias','fc1.weight','fc1.bias','fc2.weight','fc2.bias',
        'ln.weight','ln.bias','cand.weight','cand.bias','gate.weight','gate.bias','skip_h.weight','skip_h.bias','skip_m.weight','skip_m.bias','skip_u.weight','skip_u.bias','reg_head.weight','reg_head.bias']
payload = {'arch': 'h6s-reg-v0.1', 'config': ck.get('config', {}), 'weights': {}, 'r_nbr': sd['r_nbr'].tolist(), 'reg_addrs': sd['reg_addrs'].tolist()}
for k in keys: payload['weights'][k] = sd[k].float().tolist()

@torch.no_grad()
def forward_reg_from_state(model, state, prog):
    # same math as H6S.forward_reg, but h starts from an explicit prior state
    e = model._region_emb('r'); lgraph = model.r_nbr
    h = torch.tensor([state], dtype=model.start_vec.dtype)
    T = len(prog); B = 1; dt = model.start_vec.dtype; dev = h.device
    for t in range(T):
        op, tg, ag = prog[t]
        u = model.inst_in(torch.cat([model.rop_emb(torch.tensor([op], device=dev)), model.reg_emb(torch.tensor([tg], device=dev)), model.arg_emb(torch.tensor([ag], device=dev))], dim=-1)) + model.task_emb.weight[1]
        flags = model._flags(B, len(C.REG_ADDRS), dev, dt); flags[0, tg, 0] = 1.0
        h = model._step(h, u, e, flags, 'full', lgraph)
    rl = model.reg_head(h)
    return rl[0].tolist(), h[0].tolist()

g = torch.Generator(device='cpu'); g.manual_seed(4242)
b = C.sample_reg(4, 1, 16, 'cpu', g)
cont_prog = [[1, 0, 1], [0, 1, 7], [2, 2, 3]]  # add r0+1, set r1=7, xor r2^3 (H6-S native op ids)
cases = []
for i in range(4):
    K = int(b['K'][i]); init = b['init'][i].tolist(); prog = b['prog'][i, :K].tolist()
    with torch.no_grad():
        out = model.forward_reg(torch.tensor([init]), torch.tensor([prog]), torch.tensor([K]), mode='full')
    logits = out['reg_logits'][0].tolist(); state = out['state'][0].tolist()
    cont_logits, cont_state = forward_reg_from_state(model, state, cont_prog)
    cases.append({'case': i, 'init': init, 'program': prog, 'length': K, 'logits': logits, 'argmax': [max(range(16), key=lambda j: row[j]) for row in logits], 'state': state,
                  'continuation': {'program': cont_prog, 'logits': cont_logits, 'argmax': [max(range(16), key=lambda j: row[j]) for row in cont_logits], 'state': cont_state}})
payload['cases'] = cases
out = '/home/ship-2057/项目-未知/Hydrogen/H6/go/h6s/model_reg.json'
with open(out, 'w') as f: json.dump(payload, f, separators=(',', ':'))
print('wrote', out, os.path.getsize(out))
for c in cases: print(c['case'], c['length'], c['argmax'], 'cont', c['continuation']['argmax'])
