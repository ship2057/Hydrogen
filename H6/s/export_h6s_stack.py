#!/usr/bin/env python3
"""Export H6-S IR stack weights + PyTorch parity cases for the pure-Go runtime.

Checkpoint: H6/s/results/h6s_snake_none_seed20261219.pt (Q7, snake33, counter_pos none).
Task: forward_ir on the 4 IR stack cells (addresses 104,105,107,111; induced P4 in Q3),
ops push/pop/add/sub/xor/dup/swap, no attention / no KV.
"""
import json, os, sys
import torch

sys.path.insert(0, '/home/ship-2057/项目-未知/Hydrogen/H6/s')
import h6s_core as C

torch.set_num_threads(1)
ck_path = '/home/ship-2057/项目-未知/Hydrogen/H6/s/results/h6s_snake_none_seed20261219.pt'
model = C.load_model(ck_path, device='cpu')
ck = torch.load(ck_path, map_location='cpu', weights_only=False)
sd = ck['state_dict']

keys = [
    'ir_op_emb.weight', 'ir_arg_emb.weight',
    'ir_in.0.weight', 'ir_in.0.bias', 'ir_in.2.weight', 'ir_in.2.bias',
    'task_emb.weight', 'cell_type_emb', 'stack_pos',
    'stack_head.weight', 'stack_head.bias',
    'fc1.weight', 'fc1.bias', 'fc2.weight', 'fc2.bias',
    'ln.weight', 'ln.bias',
    'cand.weight', 'cand.bias', 'gate.weight', 'gate.bias',
    'skip_h.weight', 'skip_h.bias', 'skip_m.weight', 'skip_m.bias',
    'skip_u.weight', 'skip_u.bias',
]
payload = {
    'arch': 'h6s-stack-v0.1',
    'config': ck.get('config', {}),
    'weights': {},
    'i_nbr': sd['i_nbr'].tolist(),
    'ir_addrs': sd['ir_addrs'].tolist(),
    'ir_ops': list(C.IR_OPS),
    'task_id': C.TASK_ID['ir'],
}
for k in keys:
    payload['weights'][k] = sd[k].float().tolist()

# Four curated IR programs covering all 7 ops (push/pop/add/sub/xor/dup/swap).
programs = [
    ('dup_add_pop', [['push', 7], ['dup', 0], ['add', 0], ['push', 1], ['pop', 0]]),
    ('swap_sub', [['push', 1], ['push', 2], ['swap', 0], ['sub', 0]]),
    ('xor_add', [['push', 6], ['push', 3], ['xor', 0], ['push', 9], ['add', 0]]),
    ('xor_dup_sub_add', [['push', 9], ['push', 2], ['xor', 0], ['dup', 0], ['sub', 0], ['push', 7], ['add', 0]]),
]
cases = []
for i, (name, prog) in enumerate(programs):
    ops = [C.IR_OP2ID[o] for o, a in prog]
    args = [int(a) for o, a in prog]
    K = len(ops)
    with torch.no_grad():
        out = model.forward_ir(torch.tensor([ops]), torch.tensor([args]), torch.tensor([K]), mode='full')
    logits = out['stack_logits'][0].tolist()
    state = out['state'][0].tolist()
    argmax = [max(range(16), key=lambda j: row[j]) for row in logits]
    ref = C.simulate_ir_ref(prog)
    verified = bool(argmax == ref)
    if not verified:
        raise SystemExit(f'case {name} model argmax {argmax} != reference {ref}; choose a cleaner parity case')
    cases.append({
        'case': i,
        'name': name,
        'program': [[o, int(a)] for o, a in prog],
        'op_names': [o for o, a in prog],
        'ops': ops,
        'args': args,
        'length': K,
        'logits': logits,
        'argmax': argmax,
        'state': state,
        'reference': ref,
        'verified': verified,
    })
payload['cases'] = cases

out_path = '/home/ship-2057/项目-未知/Hydrogen/H6/go/h6s/stack_model.json'
with open(out_path, 'w') as f:
    json.dump(payload, f, separators=(',', ':'))
print('wrote', out_path, os.path.getsize(out_path))
for c in cases:
    print(c['case'], c['name'], 'K', c['length'], 'argmax', c['argmax'], 'ref', c['reference'], 'verified', c['verified'])
