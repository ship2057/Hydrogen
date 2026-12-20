#!/usr/bin/env python3
"""Export H5-R v2 checkpoint for Java/APK port: fp32 weights .bin + JSON manifest + deterministic refs."""
import argparse, json, os, struct, sys
import numpy as np
import torch
import data_gen_v2 as D
from h5r_v2_core import H5RSeq2Seq, allowed_next

def out_vocab_names():
    names = ['<pad>', '<bos>', '<eos>', 'T_COUNT', 'T_REG', 'SEP']
    for c in D.PRINT_CHARS: names.append('CHAR:' + c)
    for v in range(D.V): names.append('VAL:%d' % v)
    for o in range(D.OPS): names.append('OP:%d' % o)
    for r in range(D.REG): names.append('REG:%d' % r)
    assert len(names) == D.OUT_VOCAB
    return names

def load_ckpt(path, device='cpu'):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck['config']
    m = H5RSeq2Seq(ck.get('src_vocab', D.SRC_VOCAB), d=cfg['d'], enc_layers=cfg['enc_layers'], dec_layers=cfg['dec_layers'],
                   nhead=cfg['nhead'], ffn=cfg['ffn'], dropout=0.0, max_src=cfg['max_src'], max_tgt=cfg['max_tgt']).to(device)
    m.load_state_dict(ck['state_dict']); m.eval()
    return m, ck

import random as _random

def build_refs():
    fixed = [
     ('lead_cn_strawberry_r', '单词 strawberry 里面有几个字母 r?', {'task': 'count_char', 'text': 'strawberry', 'target': 'r'}),
     ('lead_en_strawberry_r', 'How many times does the letter r appear in the word strawberry?', {'task': 'count_char', 'text': 'strawberry', 'target': 'r'}),
     ('count_quoted', 'Count the occurrences of "r" in "strawberry".', {'task': 'count_char', 'text': 'strawberry', 'target': 'r'}),
     ('count_absent', '单词 mango 里面有几个字母 z?', {'task': 'count_char', 'text': 'mango', 'target': 'z'}),
     ('arith_zh_k2_demo', '初始时 R0=7，其他寄存器都是 0。依次执行：加上 5。求 R0 的值（模 16）。', {'task': 'register', 'init': [0,0,0,0,0,0,0,0], 'program': [[0,0,7],[1,0,5]]}),
     ('arith_en_k2_demo', 'Compute the result modulo 16: start with 7, then add 5.', {'task': 'register', 'init': [0,0,0,0,0,0,0,0], 'program': [[0,0,7],[1,0,5]]}),
    ]
    refs = list(fixed)
    rng = _random.Random(20261220)
    t_en = [t for t in D.REG_TRAIN_T if t['name'] == 't001'][0]
    t_zh = [t for t in D.REG_TRAIN_T if t['name'] == 'c001'][0]
    for nm, tmpl in [('register_en', t_en), ('register_zh', t_zh)]:
        ex = D.sample_register(rng, tmpl, k_override=4)
        refs.append((nm, ex['prompt'], ex['route']))
    a_en = [t for t in D.ARITH_TRAIN_T if t['id'] == 'ae15'][0]
    a_zh = [t for t in D.ARITH_TRAIN_T if t['id'] == 'az01'][0]
    for nm, tmpl in [('arith_en_generated', a_en), ('arith_zh_generated', a_zh)]:
        ex = D.sample_arith(rng, tmpl)
        refs.append((nm, ex['prompt'], ex['route']))
    return refs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='results/h5r_v2_d128_seed20261219.pt')
    ap.add_argument('--out_prefix', default='results/h5r_v2')
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    m, ck = load_ckpt(a.ckpt, a.device)
    sd = m.state_dict()
    tensors = []
    offset = 0
    for name, t in sd.items():
        if t.dtype != torch.float32: continue
        arr = t.detach().cpu().contiguous().numpy().astype('<f4')
        tensors.append({'name': name, 'shape': list(arr.shape), 'offset': offset, 'nbytes': int(arr.nbytes),
                        'dtype': 'float32', 'order': 'row-major', 'endian': 'little'})
        offset += int(arr.nbytes)
    bin_path = a.out_prefix + '_weights.bin'
    with open(bin_path, 'wb') as f:
        for name, t in sd.items():
            if t.dtype != torch.float32: continue
            f.write(t.detach().cpu().contiguous().numpy().astype('<f4').tobytes())
    manifest = {
        'model': 'h5r_v2_pointer_generator_seq2seq', 'checkpoint': a.ckpt, 'config': ck['config'],
        'params': int(sum(p.numel() for p in m.parameters())), 'weights_bin': os.path.basename(bin_path),
        'weights_sha256_dummy': '', 'total_float_bytes': offset, 'tensors': tensors,
        'src_vocab': len(D.ITOS), 'src_itos': D.ITOS, 'out_vocab': D.OUT_VOCAB, 'out_token_names': out_vocab_names(),
        'copy_map': [int(x) for x in D.COPY_MAP], 'copy_map_note': 'src_id -> out_id for copyable tokens, else -1',
        'copy_rule': "copyable: c:<char printable ASCII except |> -> OUT_CHAR(char); n:<k 0..15> -> VAL:k",
        'tokenizer': {
            'bos': D.BOS_ID, 'eos': D.EOS_ID, 'pad': D.PAD_ID, 'unk': D.UNK_ID,
            'rules': ['quotes toggle char-level copy mode', 'whitespace outside quotes dropped; inside quotes collapsed to c:space',
                      'non-ASCII chars -> h:<char> token', 'ASCII alpha run len>=2 in word_vocab and not quoted -> w:<lower>; else char tokens c:<ch>',
                      'digit run in not quoted and value<100 -> n:<value>; else char tokens', 'other printable ASCII -> c:<char>']},
        'route_format': {
            'count_char': 'T_COUNT, SEP, char tokens of text, SEP, char token of target, EOS',
            'register': 'T_REG, 8 value tokens of init, SEP, (OP token, REG token, VALUE token) x K, EOS',
            'count_char_dict': {'task': 'count_char', 'text': 'str', 'target': 'str'},
            'register_dict': {'task': 'register', 'init': '[8 ints 0..15]', 'program': '[[op_int,reg,arg],...] ops 0=set/1=add/2=xor/3=sub'}},
        'pointer_math': {
            'copy_d': m.copy_d, 'scores': 'scores[b,t,l] = dot(copy_q(h[b,t]), copy_k(memory[b,l])) / sqrt(copy_d); pad positions masked -inf; softmax over l',
            'context': 'ctx = sum_l attn[b,t,l] * memory[b,l]',
            'gate': 'gate = sigmoid(gen_gate([h, ctx])) clamped [1e-4, 1-1e-4]',
            'copy_probs': 'for each l with copy_map[src_id[l]]>=0: copy_probs[out_id] += attn[b,t,l]',
            'final_logp': 'logaddexp( log_softmax(gen_logits) + log(gate), log(copy_probs + 1e-12) + log(1-gate) )',
            'decoding': 'greedy with allowed_next state machine (see h5r_v2_core.allowed_next)'},
        'max_src_tokens': 256, 'max_tgt_tokens': 64, 'max_text_out': 32, 'max_K': 16,
        'forced_extra_tokens': {'count_char': 'text chars allowed: printable ASCII except |; target 1 char', 'register': 'K 1..16'}}
    man_path = a.out_prefix + '_manifest.json'
    with open(man_path, 'w') as f: json.dump(manifest, f, ensure_ascii=False, indent=1)
    # deterministic refs
    refs = []
    for name, prompt, gt in build_refs():
        ids = D.encode_prompt(prompt)
        x = torch.tensor([ids], dtype=torch.long, device=a.device)
        ln = torch.tensor([len(ids)], dtype=torch.long, device=a.device)
        hist = m.generate(x, ln)[0]
        route = D.decode_route_tokens(hist)
        refs.append({'name': name, 'prompt': prompt, 'src_ids': ids, 'route_token_ids': hist,
                     'route_dict': route, 'route_str': D.route_to_str(route) if route else None,
                     'gt_route_dict': gt, 'gt_route_str': D.route_to_str(gt) if gt else None})
    ref_path = a.out_prefix + '_refs.json'
    with open(ref_path, 'w') as f: json.dump(refs, f, ensure_ascii=False, indent=1)
    import hashlib
    h = hashlib.sha256(open(bin_path, 'rb').read()).hexdigest()
    manifest['weights_sha256'] = h
    manifest['weights_bytes'] = os.path.getsize(bin_path)
    with open(man_path, 'w') as f: json.dump(manifest, f, ensure_ascii=False, indent=1)
    for r in refs:
        print(r['name'], '->', r['route_str'], '| tokens', r['route_token_ids'][:12], '...', flush=True)
    print('WROTE', bin_path, os.path.getsize(bin_path), 'sha256', h[:16], man_path, ref_path, flush=True)

if __name__ == '__main__':
    main()