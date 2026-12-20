#!/usr/bin/env python3
"""API/contract tests for H5-S v2 runtime execute(). Run: python test_api.py --ckpt results/h5s_v2_seed20261219.pt"""
import argparse, json
import torch
import h5s_v2_core as C

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--cpu', action='store_true'); ap.add_argument('--char_only', action='store_true')
    a = ap.parse_args()
    dev = torch.device('cpu' if a.cpu or not torch.cuda.is_available() else 'cuda')
    m = C.load_model(a.ckpt, dev)
    # count_char: strawberry/r must be exactly 3 + verified
    st = C.execute(m, {'task': 'count_char', 'text': 'strawberry', 'target': 'r'}, dev)
    assert st == {'task': 'count_char', 'text': 'strawberry', 'target': 'r', 'answer': 3, 'verified': True}, st
    assert json.loads(C.state_json(st)) == st
    # line format
    assert C.execute_line(m, 'count_char|strawberry|r', dev)['answer'] == 3
    # absent target, high count, space/punctuation
    for text, tg in [('strawberry', 'z'), ('a' * 24, 'a'), ('hello world', ' '), ('abc123abc', 'a'), ('mississippi', 's')]:
        st = C.execute(m, {'task': 'count_char', 'text': text, 'target': tg}, dev)
        assert st['answer'] == text.count(tg) and st['verified'], (text, tg, st)
    # invalid char task -> abstain
    assert C.execute(m, {'task': 'count_char', 'text': 'abc', 'target': 'ab'}, dev)['task'] == 'abstain'
    assert C.execute(m, {'task': 'count_char', 'text': 'a' * 40, 'target': 'a'}, dev)['task'] == 'abstain'
    if a.char_only:
        print('CHAR API TESTS OK (strawberry/r=3, line format, curated, abstain) on', a.ckpt); return
    # register: ops names / ints / 4-reg pad / arith alias
    st = C.execute(m, {'task': 'register', 'init': [0] * 8, 'program': [['set', 0, 7], ['add', 0, 5], ['xor', 0, 2]]}, dev)
    assert st['registers'] == [14, 0, 0, 0, 0, 0, 0, 0] and st['answer'] == 14 and st['verified'], st
    assert st['program'] == [['set', 0, 7], ['add', 0, 5], ['xor', 0, 2]]
    st2 = C.execute(m, {'task': 'arith', 'init': [0, 0, 0, 0], 'program': [[0, 0, 6], [1, 0, 7]]}, dev)
    assert st2['task'] == 'arith' and st2['init'] == [0] * 8 and st2['answer'] == 13 and st2['verified'], st2
    assert st2['program'] == [['set', 0, 6], ['add', 0, 7]]
    st3 = C.execute(m, {'task': 'register_exec', 'init': [1] * 8, 'program': [['sub', 1, 2], ['xor', 1, 3]]}, dev)
    assert st3['task'] == 'register' and st3['verified'], st3
    assert C.execute_line(m, 'register|0,0,0,0|set:0:5;add:0:3', dev)['answer'] == 8
    # K=16 register example
    prog16 = [['set', 0, 2]] + [['add', 0, 3]] * 15
    st = C.execute(m, {'task': 'register', 'init': [0] * 8, 'program': prog16}, dev)
    truth16 = C.simulate_reg_ref([0] * 8, [(C.OP2ID[o], r_, a_) for o, r_, a_ in prog16])
    # contract: answer = registers[0]; verified = exact all-8-register match (K=16 model accuracy is ~99.8% all-8, reported in eval JSON)
    assert st['answer'] == st['registers'][0] and st['init'] == [0] * 8 and len(st['registers']) == 8, st
    assert st['verified'] == (st['registers'] == truth16), st
    # invalid register -> abstain
    assert C.execute(m, {'task': 'register', 'init': [0] * 8, 'program': [['add', 0, 99]]}, dev)['task'] == 'abstain'
    assert C.execute(m, {'task': 'register', 'init': [0] * 8, 'program': [['bogus', 0, 1]]}, dev)['task'] == 'abstain'
    # ir: top-first stack, answer = stack[0]
    st = C.execute(m, {'task': 'ir', 'program': [['push', 7], ['dup'], ['add'], ['push', 1], ['pop']]}, dev)
    assert st['answer'] == 14 and st['verified'], st
    assert len(st['stack']) == 4 and st['stack'][0] == st['answer'], st
    prog = [['push', 3], ['push', 5], ['sub'], ['push', 2], ['swap']]
    st = C.execute(m, {'task': 'ir', 'program': prog}, dev)
    truth_top = C.simulate_ir_ref([(p[0], p[1] if len(p) > 1 else 0) for p in prog])[0]
    assert st['answer'] == st['stack'][0], st
    assert st['verified'] == (st['answer'] == truth_top), (st, truth_top)
    # unsupported -> abstain
    assert C.execute(m, {'task': 'chat'}, dev) == {'task': 'abstain', 'reason': 'unsupported_task', 'verified': False}
    print('API TESTS OK (char + register/arith + ir + abstain) on', a.ckpt)

if __name__ == '__main__':
    main()