#!/usr/bin/env python3
"""Export H5-S v2 weights to a self-contained binary+JSON manifest and deterministic reference dump (for Java/ONNX port)."""
import argparse, hashlib, json, os, struct
import torch
import h5s_v2_core as C

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--out_prefix', default='results/h5s_v2_weights'); ap.add_argument('--ref_out', default='results/ref_dump.json'); ap.add_argument('--cpu', action='store_true')
    a = ap.parse_args()
    dev = torch.device('cpu')  # export on CPU for endianness/determinism
    model = C.load_model(a.ckpt, dev); model.eval()
    sd = model.state_dict()
    # float params -> little-endian float32 row-major
    FLOAT_BUFFERS = {'prev_mask', 'next_mask', 'c_pm', 'c_nm', 'r_pm', 'r_nm', 'i_pm', 'i_nm', 'n_pm', 'n_nm'}
    floats = [(k, v.detach().to(torch.float32).contiguous()) for k, v in sd.items() if v.is_floating_point() and k not in FLOAT_BUFFERS]
    buf = bytearray(); tensors = []
    for k, v in floats:
        off = len(buf) // 4
        buf += v.numpy().astype('<f4').tobytes()
        tensors.append({'name': k, 'shape': list(v.shape), 'offset_floats': off, 'count': int(v.numel())})
    bin_path = a.out_prefix + '.bin'; json_path = a.out_prefix + '.json'
    with open(bin_path, 'wb') as f: f.write(bytes(buf))
    # fixed graph buffers (integers) exported as JSON too, for completeness
    buffers = {}
    for k, v in sd.items():
        if (not v.is_floating_point()) or k in FLOAT_BUFFERS: buffers[k] = v.detach().cpu().tolist()
    manifest = {'format': 'h5s-v2-fp32-le-rowmajor', 'config': {'d': model.d, 'hid': model.hid, 'n_cells': model.n_cells},
                'architecture': {'N': C.N, 'D': C.D, 'HID': model.hid, 'TAPE0': C.TAPE0, 'TAPE_N': C.TAPE_N, 'CNT0': C.CNT0, 'CNT_N': C.CNT_N,
                                 'REG0': C.REG0, 'REG_N': C.REG_N, 'STK0': C.STK0, 'STK_N': C.STK_N, 'SCR0': C.SCR0, 'SCR_N': C.SCR_N,
                                 'MAXT': C.MAXT, 'VOCAB': C.VOCAB, 'PAD_ID': C.PAD_ID, 'OPS': C.OPS, 'IR_OPS': C.IR_OPS,
                                 'ASCII': C.ASCII, 'alpha_vocab': list(C.CH2ID.keys())},
                'bin_file': os.path.basename(bin_path), 'bin_bytes': len(buf), 'num_params': int(sum(v.numel() for _, v in floats)),
                'tensors': tensors, 'buffers': buffers,
                'source_ckpt': os.path.abspath(a.ckpt), 'source_ckpt_sha256': sha256(a.ckpt),
                'weight_bin_sha256': hashlib.sha256(bytes(buf)).hexdigest(),
                'linear_layout_note': 'torch.nn.Linear stores weight [out,in] row-major and bias [out]; y = x @ W^T + b',
                'gelu': 'exact erf GELU: 0.5*x*(1+erf(x/sqrt(2)))'}
    json.dump(manifest, open(json_path, 'w'), indent=1)
    # deterministic reference dump (CPU fp32; no autocast)
    cases = []
    def add_char(text, target, want_state=False):
        chars = torch.tensor([[C.CH2ID[c] for c in text]], dtype=torch.long); tgt = torch.tensor([C.CH2ID[target]], dtype=torch.long); L = torch.tensor([len(text)], dtype=torch.long)
        with torch.no_grad(): o = model.forward_char(chars, tgt, L)
        st = C.execute(model, {'task': 'count_char', 'text': text, 'target': target}, dev)
        rec = {'input': {'task': 'count_char', 'text': text, 'target': target}, 'expected_output': st,
               'truth': text.count(target), 'count_logits': [round(float(x), 6) for x in o['count_logits'][0].tolist()]}
        if want_state: rec['final_state_65x128'] = [[round(float(x), 6) for x in row] for row in o['state'][0].tolist()]
        cases.append(rec); return st
    add_char('strawberry', 'r', want_state=True)
    add_char('strawberry', 's')
    add_char('strawberry', 'z')
    add_char('the quick brown fox jumps', 'o')
    add_char('abcdabcdabcdabcdabcdabcd', 'a')
    add_char('a' * 24, 'a')
    add_char('abc123abc', 'a')
    # register cases
    for t in [{'task': 'register', 'init': [0] * 8, 'program': [['set', 0, 7], ['add', 0, 5]]},
              {'task': 'register', 'init': [0] * 8, 'program': [['set', 0, 7], ['add', 0, 5], ['xor', 0, 2]]},
              {'task': 'register', 'init': [3, 14, 7, 0, 1, 15, 9, 2], 'program': [['add', 1, 5], ['sub', 2, 9], ['xor', 3, 6], ['set', 4, 11], ['add', 5, 1], ['xor', 0, 2], ['sub', 6, 3], ['add', 7, 4], ['set', 0, 9], ['add', 0, 6], ['xor', 1, 7], ['sub', 2, 1], ['add', 3, 2], ['xor', 4, 9], ['sub', 5, 4], ['add', 6, 5]]}]:
        ok = sum(t['program'] is not None for _ in [0])
        with torch.no_grad():
            init = torch.tensor([t['init']], dtype=torch.long); prog = torch.tensor([[[C.OP2ID[o], r, a] for o, r, a in t['program']]], dtype=torch.long); L = torch.tensor([len(t['program'])], dtype=torch.long)
            o = model.forward_reg(init, prog, L)
        st = C.execute(model, t, dev)
        cases.append({'input': t, 'expected_output': st, 'reg_logits': [[round(float(x), 6) for x in row] for row in o['reg_logits'][0].tolist()],
                      'final_state_8x128': [[round(float(x), 6) for x in row] for row in o['state'][0].tolist()]})
    # ir cases
    for t in [{'task': 'ir', 'program': [['push', 7], ['dup'], ['add'], ['push', 1], ['pop']]},
              {'task': 'ir', 'program': [['push', 2], ['push', 3], ['push', 4], ['add'], ['add'], ['dup'], ['push', 5], ['xor'], ['swap'], ['sub'], ['push', 9], ['add'], ['push', 1], ['pop'], ['dup'], ['add']]}]:
        pn = [(p[0], p[1] if len(p) > 1 else 0) for p in t['program']]
        with torch.no_grad():
            ops = torch.tensor([[C.IR_OP2ID[o] for o, a in pn]], dtype=torch.long); args = torch.tensor([[a for o, a in pn]], dtype=torch.long); L = torch.tensor([len(pn)], dtype=torch.long)
            o = model.forward_ir(ops, args, L)
        st = C.execute(model, t, dev)
        cases.append({'input': t, 'expected_output': st, 'stack_logits': [[round(float(x), 6) for x in row] for row in o['stack_logits'][0].tolist()],
                      'final_state_4x128': [[round(float(x), 6) for x in row] for row in o['state'][0].tolist()]})
    ref = {'note': 'CPU fp32 forward, no autocast; values rounded to 6 decimals; use expected_output for exact task output',
           'source_ckpt': os.path.abspath(a.ckpt), 'source_ckpt_sha256': manifest['source_ckpt_sha256'], 'cases': cases}
    json.dump(ref, open(a.ref_out, 'w'), indent=1)
    print('WROTE', bin_path, len(buf), 'bytes;', json_path, 'tensors', len(tensors), ';', a.ref_out, 'cases', len(cases), flush=True)
    print('param_count', manifest['num_params'], 'bin_sha256', manifest['weight_bin_sha256'], 'ckpt_sha256', manifest['source_ckpt_sha256'], flush=True)

if __name__ == '__main__':
    main()