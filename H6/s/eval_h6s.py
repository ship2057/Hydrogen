#!/usr/bin/env python3
"""H6-S v1 evaluation (true-Q7 hypercube): exact verifiers, length/K generalization, ablations,
curated examples, timing. Reuses the H5-S v2 eval conditions/verifiers."""
import argparse, glob, json, statistics, time
import torch
import h6s_core as C

def acc_char(model, cc, mode='full', **kw):
    o = model.forward_char(cc['chars'], cc['target'], cc['L'], mode=mode, **kw)
    return float((o['count_logits'].argmax(-1) == cc['y']).float().mean().item())

def acc_reg(model, rb, mode='full', **kw):
    o = model.forward_reg(rb['init'], rb['prog'], rb['K'], mode=mode, **kw)
    pred = o['reg_logits'].argmax(-1)
    return {'exact_all8': float((pred == rb['y']).all(-1).float().mean().item()),
            'reg0': float((pred[:, 0] == rb['y'][:, 0]).float().mean().item())}

def acc_ir(model, qb, mode='full', **kw):
    o = model.forward_ir(qb['ops'], qb['args'], qb['K'], mode=mode, **kw)
    pred = o['stack_logits'].argmax(-1)
    return {'top': float((pred[:, 0] == qb['stack'][:, 0]).float().mean().item()),
            'all4': float((pred == qb['stack']).all(-1).float().mean().item())}

CHAR_CURATED = [
    ('strawberry', 'r'), ('strawberry', 's'), ('strawberry', 'a'), ('strawberry', 'b'), ('strawberry', 'z'),
    ('mississippi', 's'), ('mississippi', 'i'), ('mississippi', 'p'), ('abracadabra', 'a'), ('bookkeeper', 'e'),
    ('banana', 'a'), ('banana', 'n'), ('hello world', 'l'), ('hello world', ' '), ('abc123abc', 'a'),
    ('The quick brown fox', 'o'), ('The quick brown fox', ' '), ('xyzXYZ', 'X'), ('1234567890', '0'),
    ('a' * 20, 'a'), ('a' * 21, 'a'), ('a' * 24, 'a'), ('a' * 32, 'a'), ('b' * 24, 'b'),
    ('ab' * 12, 'a'), ('abc' * 8, 'c'), ('z', 'z') if False else ('zzzz', 'z'),
]
REG_CURATED = [
    {'task': 'register', 'init': [0] * 8, 'program': [['set', 0, 7], ['add', 0, 5], ['xor', 0, 2]]},
    {'task': 'register', 'init': [0] * 8, 'program': [['set', 1, 9], ['set', 2, 4], ['add', 1, 2], ['sub', 1, 3]]},
    {'task': 'register', 'init': [15, 0, 0, 0, 0, 0, 0, 0], 'program': [['add', 0, 1]]},
    {'task': 'register', 'init': [5, 5, 5, 5, 5, 5, 5, 5], 'program': [['sub', 3, 9], ['xor', 7, 6], ['add', 0, 1], ['set', 1, 0]]},
    {'task': 'arith', 'init': [0] * 8, 'program': [['set', 0, 6], ['add', 0, 7]]},
    {'task': 'register', 'init': [0] * 8, 'program': [['set', 0, 2]] + [['add', 0, 3]] * 15},
]
IR_CURATED = [
    {'task': 'ir', 'program': [['push', 7], ['dup'], ['add'], ['push', 1], ['pop']]},
    {'task': 'ir', 'program': [['push', 3], ['push', 5], ['sub'], ['push', 2], ['swap']]},
    {'task': 'ir', 'program': [['push', 2], ['push', 3], ['push', 4], ['add'], ['add']]},
    {'task': 'ir', 'program': [['push', 1], ['push', 2], ['swap'], ['sub']]},
    {'task': 'ir', 'program': [['push', 6], ['push', 3], ['xor'], ['push', 9], ['add']]},
    {'task': 'ir', 'program': [['push', 4], ['dup'], ['push', 5], ['pop'], ['add']]},
    {'task': 'ir', 'program': [['push', 9], ['push', 2], ['xor'], ['dup'], ['sub'], ['push', 7], ['add']]},
]


def _diameter(adj):
    from collections import deque
    n = len(adj); best = 0
    for s in range(n):
        dist = [-1] * n; dist[s] = 0; dq = deque([s])
        while dq:
            u = dq.popleft()
            for v in adj[u]:
                if dist[v] < 0: dist[v] = dist[u] + 1; dq.append(v)
        best = max(best, max(dist))
    return best


def eval_model(ckpt, device, n, eval_seed):
    model = C.load_model(ckpt, device); model.eval()
    params = sum(p.numel() for p in model.parameters())
    adj = model.adj.cpu().tolist(); deg = sorted(set(len(a) for a in adj)); diameter = _diameter(adj)
    ac = model.active_cells()
    out = {'ckpt': ckpt, 'params': params, 'state_bytes_nominal': model.num_state_bytes(),
           'state_bytes_active': {'char_counter': len(model.cnt_addrs) * C.D * 4, 'char_tape': 32 * C.D * 4, 'reg': 8 * C.D * 4, 'ir': 4 * C.D * 4},
           'active_cells': ac, 'counter_mode': model.counter_mode, 'counter_pos_mode': model.counter_pos_mode,
           'graph': model.graph, 'topology': {'n': len(adj), 'degrees': deg, 'diameter': diameter},
           'arch': 'H6S N=128 d=128 hid=%d graph=%s counter_mode=%s (no attention/KV)' % (model.hid, model.graph, model.counter_mode), 'n': n, 'eval_seed': eval_seed}
    with torch.no_grad():
        # ---------------- char_count
        g = torch.Generator(device=device).manual_seed(eval_seed + 101)
        cc = C.sample_char(n, 4, 20, device, g)
        cr = {'in_dist_len4_20': acc_char(model, cc)}
        for name, lo, hi in [('len21_24', 21, 24), ('len25_28', 25, 28), ('len29_32', 29, 32)]:
            g = torch.Generator(device=device).manual_seed(eval_seed + 102 + lo)
            fl = torch.randint(lo, hi + 1, (n,), device=device, generator=g)
            c2 = C.sample_char(n, lo, hi, device, g, fixed_lengths=fl)
            cr[name] = acc_char(model, c2)
        g = torch.Generator(device=device).manual_seed(eval_seed + 110)
        fl = torch.randint(21, 33, (n,), device=device, generator=g)
        c3 = C.sample_char(n, 21, 32, device, g, fixed_lengths=fl)
        cr['len_gen_21_32'] = acc_char(model, c3)
        cr['per_len_21_32'] = {}
        for L in range(21, 33):
            g = torch.Generator(device=device).manual_seed(eval_seed + 200 + L)
            cL = C.sample_char(max(256, n // 4), L, L, device, g, fixed_lengths=torch.full((max(256, n // 4),), L, dtype=torch.long))
            cr['per_len_21_32'][str(L)] = acc_char(model, cL)
        # balanced check: exact per true-count bucket (0..20) on in-dist data
        o = model.forward_char(cc['chars'], cc['target'], cc['L'])
        pred = o['count_logits'].argmax(-1); ok = (pred == cc['y'])
        cr['per_count_0_20'] = {str(k): float(ok[cc['y'] == k].float().mean().item()) for k in range(21) if int((cc['y'] == k).sum()) > 0}
        # ablations
        cr['ablations'] = {}
        for mode in ['full', 'state_zero', 'init_zero', 'answer_zero', 'input_zero', 'no_neighbor', 'tape_zero']:
            cr['ablations'][mode] = acc_char(model, cc, mode=mode)
        cr['route_noise_u_drop_0.05_noise_0.02'] = acc_char(model, cc, u_drop=0.05, noise=0.02)
        cr['route_noise_strong_u_drop_0.2'] = acc_char(model, cc, u_drop=0.2)
        # curated
        cr['curated'] = []
        for text, target in CHAR_CURATED:
            st = C.execute(model, {'task': 'count_char', 'text': text, 'target': target}, device)
            st['expected'] = text.count(target)
            cr['curated'].append(st)
        cr['strawberry_r'] = next(x for x in cr['curated'] if x['text'] == 'strawberry' and x['target'] == 'r')
        out['char_count'] = cr
        # ---------------- register
        rr = {'per_K': {}}
        for K in range(1, 17):
            g = torch.Generator(device=device).manual_seed(eval_seed + 300 + K)
            rb = C.sample_reg(1024, K, K, device, g, fixed_K=K)
            rr['per_K'][str(K)] = acc_reg(model, rb)
        g = torch.Generator(device=device).manual_seed(eval_seed + 350)
        rb = C.sample_reg(n, 1, 16, device, g)
        rr['mixed_1_16'] = acc_reg(model, rb)
        rr['ablations'] = {}
        for K in (4, 8, 16):
            g = torch.Generator(device=device).manual_seed(eval_seed + 400 + K)
            rbK = C.sample_reg(n, K, K, device, g, fixed_K=K)
            rr['ablations'][f'K{K}'] = {}
            for mode in ['full', 'state_zero', 'init_zero', 'answer_zero', 'input_zero', 'no_neighbor']:
                rr['ablations'][f'K{K}'][mode] = acc_reg(model, rbK, mode=mode)
            rr['ablations'][f'K{K}']['mask_off_route'] = acc_reg(model, rbK, mask_drop=1.0)
            rr['ablations'][f'K{K}']['route_noise'] = acc_reg(model, rbK, u_drop=0.05, noise=0.02, mask_drop=0.05)
        rr['curated'] = []
        for t in REG_CURATED:
            rr['curated'].append(C.execute(model, t, device))
        out['register'] = rr
        # ---------------- ir
        ir = {'per_K': {}}
        for K in (4, 6, 8, 10, 12, 14, 16):
            g = torch.Generator(device=device).manual_seed(eval_seed + 500 + K)
            qb = C.sample_ir(1024, K, K, device, g, fixed_K=K)
            ir['per_K'][str(K)] = acc_ir(model, qb)
        g = torch.Generator(device=device).manual_seed(eval_seed + 550)
        qb = C.sample_ir(n, 4, 16, device, g)
        ir['mixed_4_16'] = acc_ir(model, qb)
        ir['ablations'] = {}
        for K in (8, 16):
            g = torch.Generator(device=device).manual_seed(eval_seed + 600 + K)
            qbK = C.sample_ir(n, K, K, device, g, fixed_K=K)
            ir['ablations'][f'K{K}'] = {}
            for mode in ['full', 'state_zero', 'init_zero', 'answer_zero', 'input_zero', 'no_neighbor']:
                ir['ablations'][f'K{K}'][mode] = acc_ir(model, qbK, mode=mode)
            ir['ablations'][f'K{K}']['route_noise'] = acc_ir(model, qbK, u_drop=0.05, noise=0.02)
        ir['curated'] = []
        for t in IR_CURATED:
            ir['curated'].append(C.execute(model, t, device))
        out['ir'] = ir
        # ---------------- batch=1 latency (single runs, 100 reps each, 20 warmup)
        lat = {}
        def _lat(fn, reps=100):
            ts = []
            for _ in range(20): fn()
            torch.cuda.synchronize() if device.type == 'cuda' else None
            for _ in range(reps):
                t0 = time.perf_counter(); fn(); torch.cuda.synchronize() if device.type == 'cuda' else None; ts.append((time.perf_counter() - t0) * 1000)
            return {'mean_ms': statistics.mean(ts), 'p50_ms': statistics.median(ts)}
        text = 'strawberry'
        chars = torch.tensor([[C.CH2ID[c] for c in text]], dtype=torch.long, device=device); tgt = torch.tensor([C.CH2ID['r']], dtype=torch.long, device=device); L = torch.tensor([len(text)], dtype=torch.long, device=device)
        lat['char_len10_b1'] = _lat(lambda: model.forward_char(chars, tgt, L))
        init = torch.zeros(1, 8, dtype=torch.long, device=device); prog = torch.tensor([[[1, 0, 3], [2, 0, 5], [0, 1, 7], [3, 1, 2]]], dtype=torch.long, device=device); K = torch.tensor([4], dtype=torch.long, device=device)
        lat['reg_K4_b1'] = _lat(lambda: model.forward_reg(init, prog, K))
        ops = torch.tensor([[0, 0, 2, 1, 2, 0, 4]], dtype=torch.long, device=device); args = torch.tensor([[5, 7, 0, 0, 0, 3, 0]], dtype=torch.long, device=device); KK = torch.tensor([7], dtype=torch.long, device=device)
        lat['ir_K7_b1'] = _lat(lambda: model.forward_ir(ops, args, KK))
        out['latency_b1'] = lat
    return out

def mean_std(vals):
    if len(vals) == 1: return {'mean': vals[0], 'std': 0.0, 'n': 1}
    return {'mean': statistics.mean(vals), 'std': statistics.stdev(vals), 'n': len(vals)}

def aggregate(per_seed):
    def collect(path):
        vals = []
        for r in per_seed:
            x = r
            for p in path: x = x[p]
            vals.append(x)
        return mean_std(vals)
    ag = {}
    ag['char_in_dist'] = collect(['char_count', 'in_dist_len4_20'])
    ag['char_len_gen_21_32'] = collect(['char_count', 'len_gen_21_32'])
    ag['char_per_len_21_32'] = {str(L): collect(['char_count', 'per_len_21_32', str(L)]) for L in range(21, 33)}
    ag['char_ablations'] = {m: collect(['char_count', 'ablations', m]) for m in per_seed[0]['char_count']['ablations']}
    ag['reg_per_K'] = {str(K): {k: collect(['register', 'per_K', str(K), k]) for k in ('exact_all8', 'reg0')} for K in range(1, 17)}
    ag['reg_ablations'] = {f'K{K}': {m: {k: collect(['register', 'ablations', f'K{K}', m, k]) for k in ('exact_all8', 'reg0')} for m in per_seed[0]['register']['ablations'][f'K{K}']} for K in (4, 8, 16)}
    ag['ir_per_K'] = {K: {k: collect(['ir', 'per_K', K, k]) for k in ('top', 'all4')} for K in per_seed[0]['ir']['per_K']}
    ag['ir_ablations'] = {f'K{K}': {m: {k: collect(['ir', 'ablations', f'K{K}', m, k]) for k in ('top', 'all4')} for m in per_seed[0]['ir']['ablations'][f'K{K}']} for K in (8, 16)}
    return ag

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=2048); ap.add_argument('--eval_seed', type=int, default=20261220); ap.add_argument('--cpu', action='store_true')
    a = ap.parse_args()
    dev = torch.device('cpu' if a.cpu or not torch.cuda.is_available() else 'cuda')
    ckpts = sorted(glob.glob(a.ckpt)) if any(ch in a.ckpt for ch in '*?[') else [a.ckpt]
    per_seed = []
    for ck in ckpts:
        r = eval_model(ck, dev, a.n, a.eval_seed); per_seed.append(r)
        print('EVAL', ck, 'char_in', round(r['char_count']['in_dist_len4_20'], 4), 'char_len_gen', round(r['char_count']['len_gen_21_32'], 4),
              'strawberry_r', r['char_count']['strawberry_r']['answer'], 'reg_K16', round(r['register']['per_K']['16']['exact_all8'], 4),
              'ir_K16', round(r['ir']['per_K']['16']['top'], 4), 'elapsed?', flush=True)
    out = {'per_seed': per_seed, 'aggregate': aggregate(per_seed), 'ckpts': ckpts, 'n': a.n, 'eval_seed': a.eval_seed}
    json.dump(out, open(a.out, 'w'), indent=1)
    print('WROTE', a.out, flush=True)

if __name__ == '__main__':
    main()
