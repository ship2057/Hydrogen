#!/usr/bin/env python3
"""Dev exporter: PyTorch ckpt -> H5 fixed-order little-endian fp32 tensor bundle + ref dumps."""
import json, struct, sys, os
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
S2_DIR = os.path.join(ROOT, 's2'); R2_DIR = os.path.join(ROOT, 'r2')
OUT = os.path.dirname(os.path.abspath(__file__)) + '/export'
os.makedirs(OUT, exist_ok=True)

def write_bundle(path, magic, tensors):
    # tensors: list of (name, np.float32 array)
    with open(path, 'wb') as f:
        f.write(magic.encode('ascii'))
        f.write(struct.pack('<iii', 1, len(tensors), 0))
        for name, arr in tensors:
            a = np.ascontiguousarray(arr, dtype='<f4')
            nb = name.encode('utf-8')
            f.write(struct.pack('<i', len(nb))); f.write(nb)
            f.write(struct.pack('<i', a.ndim))
            for d in a.shape: f.write(struct.pack('<i', int(d)))
            f.write(struct.pack('<i', int(a.size)))
            f.write(a.tobytes(order='C'))
    print('wrote', path, os.path.getsize(path), 'tensors', len(tensors))

def export_s2(ckpt_path):
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = ck['state_dict'] if 'state_dict' in ck else ck
    names = [k for k in sd.keys() if torch.is_tensor(sd[k]) and sd[k].is_floating_point()]
    tensors = [(n, sd[n].detach().cpu().numpy().astype(np.float32)) for n in names]
    write_bundle(os.path.join(OUT, 'h5_s_v2.bin'), 'H5S2', tensors)
    manifest = {'format': 'H5S2-v1', 'config': ck.get('config', {'d':128,'hid':256,'n_cells':128}), 'tensors': [{'name': n, 'shape': list(a.shape)} for n, a in tensors], 'source_ckpt': os.path.basename(ckpt_path)}
    json.dump(manifest, open(os.path.join(OUT, 'h5_s_v2.manifest.json'), 'w'), indent=1)
    return ck

def export_r2(ckpt_path):
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = ck['state_dict'] if 'state_dict' in ck else ck
    names = [k for k in sd.keys() if torch.is_tensor(sd[k]) and sd[k].is_floating_point()]
    tensors = [(n, sd[n].detach().cpu().numpy().astype(np.float32)) for n in names]
    write_bundle(os.path.join(OUT, 'h5_r_v2.bin'), 'H5R2', tensors)
    manifest = {'format': 'H5R2-v1', 'config': ck.get('config'), 'itos': ck.get('itos'), 'tensors': [{'name': n, 'shape': list(a.shape)} for n, a in tensors], 'source_ckpt': os.path.basename(ckpt_path)}
    json.dump(manifest, open(os.path.join(OUT, 'h5_r_v2.manifest.json'), 'w'), ensure_ascii=False)
    json.dump(ck.get('itos'), open(os.path.join(OUT, 'h5_r_itos.json'), 'w'), ensure_ascii=False)
    return ck

def ref_s2(ckpt_path):
    sys.path.insert(0, S2_DIR)
    import h5s_v2_core as C
    m = C.load_model(ckpt_path, 'cpu')
    cases = [
        {'task':'count_char','text':'strawberry','target':'r'},
        {'task':'count_char','text':'mississippi','target':'s'},
        {'task':'count_char','text':'abracadabra','target':'z'},
        {'task':'count_char','text':'banana','target':'a'},
        {'task':'count_char','text':'abcdefghijklmnopqrst','target':'a'},
        {'task':'register','init':[0,0,0,0,0,0,0,0],'program':[['set',0,7],['add',0,5]]},
        {'task':'register','init':[1,2,3,4,5,6,7,8],'program':[['add',0,3],['xor',1,5],['sub',2,1],['set',3,9]]},
        {'task':'ir','program':[['push',7],['dup'],['add']]},
    ]
    out = []
    for t in cases:
        r = C.execute(m, t)
        rec = {'task': t, 'out': r}
        if t['task'] == 'count_char':
            chars = torch.tensor([[C.CH2ID[c] for c in t['text']]], dtype=torch.long)
            tgt = torch.tensor([C.CH2ID[t['target']]], dtype=torch.long)
            L = torch.tensor([len(t['text'])], dtype=torch.long)
            with torch.no_grad():
                o = m.forward_char(chars, tgt, L, mode='full')
            rec['count_logits'] = [float(x) for x in o['count_logits'][0]]
            rec['state'] = {'shape': [65, 128], 'data': [float(x) for x in o['state'][0].reshape(-1)]}
        out.append(rec)
    # ablation values
    abl = {}
    chars = torch.tensor([[C.CH2ID[c] for c in 'strawberry']], dtype=torch.long)
    tgt = torch.tensor([C.CH2ID['r']], dtype=torch.long); L = torch.tensor([10], dtype=torch.long)
    with torch.no_grad():
        for mode in ['full','state_zero','init_zero','answer_zero','input_zero','tape_zero','no_neighbor']:
            o = m.forward_char(chars, tgt, L, mode=mode)
            abl[mode] = int(o['count_logits'][0].argmax().item())
    out.append({'ablation_strawberry_r': abl})
    json.dump(out, open(os.path.join(OUT, 'h5_s_ref.json'), 'w'))
    print('s2 ref done', [(x.get('task',{}).get('task'), x.get('out',{}).get('answer')) if 'task' in x else x.get('ablation_strawberry_r') for x in out])

def ref_r2(ckpt_path):
    sys.path.insert(0, R2_DIR)
    import data_gen_v2 as D
    from h5r_v2_core import H5RSeq2Seq
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = ck['config']
    m = H5RSeq2Seq(cfg['src_vocab'], d=cfg['d'], enc_layers=cfg['enc_layers'], dec_layers=cfg['dec_layers'], nhead=cfg['nhead'], ffn=cfg['ffn'], dropout=0.1)
    m.load_state_dict(ck['state_dict']); m.eval()
    prompts = [
        '草莓里有几个字母 r？',
        'How many r are in strawberry?',
        '字符串 mississippi 里，s 出现了多少次？',
        '从 7 开始，加上 5，所有操作按模 16 计算。',
        '初始时 R0=3，其他寄存器都是 0。依次执行：加上 4。求 R0 的值（模 16）。',
        'Initial R0=2 and R1=9; add 3 to R0.',
        '你好',
    ]
    out = []
    for p in prompts:
        ids = D.encode_prompt(p)
        x = torch.tensor([ids], dtype=torch.long); ln = torch.tensor([len(ids)], dtype=torch.long)
        with torch.no_grad():
            hist = m.generate(x, ln)[0]
        out.append({'prompt': p, 'src_ids': ids, 'route_tokens': hist, 'route': D.decode_route_tokens(hist), 'route_str': (D.route_to_str(D.decode_route_tokens(hist)) if D.decode_route_tokens(hist) else None)})
    json.dump(out, open(os.path.join(OUT, 'h5_r_ref.json'), 'w'), ensure_ascii=False, indent=1)
    for o in out: print('R:', o['prompt'], '->', o['route_str'] if o['route_str'] else o['route_tokens'][:15])

if __name__ == '__main__':
    ck_s2 = os.path.join(OUT, '..', 'ckpt', 'char_early_r1.pt')
    ck_r2 = os.path.join(OUT, '..', 'ckpt', 'rand_r2_copy.pt')
    if len(sys.argv) > 1 and sys.argv[1] == 's2':
        export_s2(ck_s2); ref_s2(ck_s2)
    elif len(sys.argv) > 1 and sys.argv[1] == 'r2':
        export_r2(ck_r2); ref_r2(ck_r2)
    else:
        export_s2(ck_s2); ref_s2(ck_s2); export_r2(ck_r2); ref_r2(ck_r2)
