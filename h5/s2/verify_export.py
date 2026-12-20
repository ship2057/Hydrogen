#!/usr/bin/env python3
"""Verify exported weights.bin/json + ref_dump.json against the checkpoint on CPU (independent of pickle)."""
import argparse, hashlib, json, struct
import torch
import h5s_v2_core as C

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--prefix', default='results/h5s_v2_weights'); ap.add_argument('--ref', default='results/ref_dump.json')
    a = ap.parse_args()
    man = json.load(open(a.prefix + '.json')); ref = json.load(open(a.ref))
    raw = open(a.prefix + '.bin', 'rb').read()
    assert hashlib.sha256(raw).hexdigest() == man['weight_bin_sha256']
    assert hashlib.sha256(open(a.ckpt, 'rb').read()).hexdigest() == man['source_ckpt_sha256'], 'ckpt sha mismatch'
    m = C.load_model(a.ckpt, 'cpu'); sd = m.state_dict()
    nflt = 0
    for t in man['tensors']:
        off = t['offset_floats'] * 4; cnt = t['count'] * 4
        x = torch.frombuffer(bytearray(raw[off:off + cnt]), dtype=torch.float32).reshape(t['shape'])
        y = sd[t['name']].detach().float()
        assert torch.equal(x, y), 'tensor mismatch ' + t['name']
        nflt += t['count']
    assert nflt == man['num_params'] == sum(p.numel() for p in m.parameters()), (nflt, man['num_params'])
    # ref_dump consistency
    dev = torch.device('cpu')
    for case in ref['cases']:
        st = C.execute(m, case['input'], dev)
        assert st == case['expected_output'], (case['input'], st, case['expected_output'])
    print(f'EXPORT VERIFY OK: {len(man["tensors"])} tensors / {nflt} params match .bin; {len(ref["cases"])} ref_dump cases match execute(); bin_sha {man["weight_bin_sha256"]}; ckpt_sha {man["source_ckpt_sha256"]}')

if __name__ == '__main__':
    main()