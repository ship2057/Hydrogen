#!/usr/bin/env python3
"""Evaluate H5-R v2 routes and H5-R -> H5-S v2 end-to-end."""
import argparse, glob, json, math, os, random, sys, time
import numpy as np
import torch
import data_gen_v2 as D
from h5r_v2_core import H5RSeq2Seq

def load_eval(eval_dir, cap=None):
    data = {}
    for split in D.EVAL_SPLITS:
        p = os.path.join(eval_dir, f'eval_{split}.json')
        if not os.path.exists(p): continue
        with open(p) as f: exs = json.load(f)
        if cap is not None: exs = exs[:cap]
        data[split] = exs
    sp = os.path.join(eval_dir, 'eval_special.json')
    special = []
    if os.path.exists(sp):
        with open(sp) as f: special = json.load(f)
    return data, special

def encode_batch(exs):
    srcs = [torch.tensor(D.encode_prompt(ex['prompt']), dtype=torch.long) for ex in exs]
    B = len(srcs); L = max(len(x) for x in srcs)
    src_ids = torch.zeros(B, L, dtype=torch.long); src_lens = torch.tensor([len(x) for x in srcs], dtype=torch.long)
    for j, x in enumerate(srcs): src_ids[j, :len(x)] = x
    return src_ids, src_lens

@torch.no_grad()
def generate_routes(model, exs, device, batch=256):
    model.eval()
    out = []
    for i in range(0, len(exs), batch):
        chunk = exs[i:i + batch]
        src_ids, src_lens = encode_batch(chunk)
        hist = model.generate(src_ids.to(device), src_lens.to(device))
        for h in hist: out.append(h)
    return out

def _k_bucket(k):
    return '1-4' if k <= 4 else ('5-8' if k <= 8 else ('9-15' if k <= 15 else '16'))

def route_metrics(parsed, exs):
    n = len(exs); exact = 0; tok_exact = 0; sim_ans = 0
    fam_n = {}; fam_ok = {}; task_n = {}; task_ok = {}; k_n = {}; k_ok = {}
    f = {'count_text': [0, 0], 'count_target': [0, 0], 'reg_init': [0, 0], 'reg_program': [0, 0], 'reg_k': [0, 0]}
    for p, ex in zip(parsed, exs):
        gt = ex['route']; fam = ex['family']; task = gt['task']
        ok = (p == gt); exact += int(ok)
        fam_n[fam] = fam_n.get(fam, 0) + 1; fam_ok[fam] = fam_ok.get(fam, 0) + int(ok)
        task_n[task] = task_n.get(task, 0) + 1; task_ok[task] = task_ok.get(task, 0) + int(ok)
        if task == 'count_char':
            f['count_text'][1] += 1; f['count_target'][1] += 1
            if p is not None and p.get('task') == 'count_char':
                f['count_text'][0] += int(p.get('text') == gt['text'])
                f['count_target'][0] += int(p.get('target') == gt['target'])
                sim_ans += int(p['text'].count(p['target']) == ex['answer'])
        else:
            f['reg_init'][1] += 1; f['reg_program'][1] += 1; f['reg_k'][1] += 1
            if p is not None and p.get('task') == 'register':
                f['reg_init'][0] += int(p.get('init') == gt['init'])
                f['reg_program'][0] += int(p.get('program') == gt['program'])
                f['reg_k'][0] += int(len(p.get('program', [])) == len(gt['program']))
                sim_ans += int(D.simulate(p['init'], p['program'])[0] == ex['answer'])
        if p is not None and p == gt: tok_exact += 1
        if task == 'register':
            kb = _k_bucket(len(gt['program'])); k_n[kb] = k_n.get(kb, 0) + 1; k_ok[kb] = k_ok.get(kb, 0) + int(ok)
    return {'n': n, 'exact': exact / n, 'tok_exact': tok_exact / n, 'sim_answer_exact': sim_ans / n,
            'by_family': {k: {'n': fam_n[k], 'exact': fam_ok[k] / fam_n[k]} for k in fam_n},
            'by_task': {k: {'n': task_n[k], 'exact': task_ok[k] / task_n[k]} for k in task_n},
            'by_k': {k: {'n': k_n[k], 'exact': k_ok[k] / k_n[k]} for k in sorted(k_n)},
            'field_acc': {k: (v[0] / v[1] if v[1] else None) for k, v in f.items()}}

# ------------------------------------------------------------------ H5-S v2 batched execution (same core/checkpoint API)
def h5s_predict(model, tasks, device, S2, batch=512):
    """Batched execution of H5-S v2 tasks. Same forward_* path/semantics as h5s_v2_core.execute."""
    n = len(tasks); out = [None] * n
    ci = []; ci_chars = []; ci_tgt = []; ci_len = []
    ri = []; ri_init = []; ri_prog = []; ri_len = []
    for i, t in enumerate(tasks):
        if not isinstance(t, dict): continue
        tt = t.get('task')
        if tt == 'count_char':
            text = t.get('text'); target = t.get('target')
            if not isinstance(text, str) or len(text) < 1 or len(text) > S2.MAXT: continue
            if not all(c in S2.CH2ID for c in text): continue
            if not (isinstance(target, str) and len(target) == 1 and target in S2.CH2ID): continue
            ci.append(i); ci_chars.append([S2.CH2ID[c] for c in text]); ci_tgt.append(S2.CH2ID[target]); ci_len.append(len(text))
        elif tt in ('register', 'arith', 'register_exec'):
            init = t.get('init'); prog = t.get('program')
            if not isinstance(init, list) or len(init) not in (4, 8) or not isinstance(prog, list): continue
            if not (1 <= len(prog) <= 16): continue
            init8 = [int(x) for x in init] + [0] * (8 - len(init))
            if any(x < 0 or x >= 16 for x in init8): continue
            ok = True; norm = []
            for ins in prog:
                if not isinstance(ins, (list, tuple)) or len(ins) != 3: ok = False; break
                o, r, a = ins
                if isinstance(o, str):
                    if o.lower() not in S2.OP2ID: ok = False; break
                    oi = S2.OP2ID[o.lower()]
                else:
                    oi = int(o)
                    if oi < 0 or oi >= 4: ok = False; break
                r = int(r); a = int(a)
                if r < 0 or r >= 8 or a < 0 or a >= 16: ok = False; break
                norm.append([oi, r, a])
            if not ok: continue
            ri.append(i); ri_init.append(init8); ri_prog.append(norm); ri_len.append(len(norm))
    with torch.no_grad():
        for st in range(0, len(ci), batch):
            ch = ci_chars[st:st + batch]; tg = ci_tgt[st:st + batch]; ln = ci_len[st:st + batch]
            L = max(ln); B = len(ch)
            chars = torch.zeros(B, L, dtype=torch.long)
            for j, row in enumerate(ch): chars[j, :len(row)] = torch.tensor(row, dtype=torch.long)
            chars = chars.to(device); tgt = torch.tensor(tg, dtype=torch.long, device=device); lens = torch.tensor(ln, dtype=torch.long, device=device)
            logits = model.forward_char(chars, tgt, lens, mode='full')['count_logits']
            pred = logits.argmax(-1).tolist()
            for k, i in enumerate(ci[st:st + batch]): out[i] = {'task': 'count_char', 'answer': int(pred[k]), 'registers': None}
        for st in range(0, len(ri), batch):
            inits = ri_init[st:st + batch]; progs = ri_prog[st:st + batch]; ln = ri_len[st:st + batch]
            L = max(ln); B = len(inits)
            init_t = torch.tensor(inits, dtype=torch.long, device=device)
            prog_t = torch.zeros(B, L, 3, dtype=torch.long)
            for j, row in enumerate(progs): prog_t[j, :len(row)] = torch.tensor(row, dtype=torch.long)
            prog_t = prog_t.to(device); lens = torch.tensor(ln, dtype=torch.long, device=device)
            logits = model.forward_reg(init_t, prog_t, lens, mode='full')['reg_logits']
            regs = logits.argmax(-1).tolist()
            for k, i in enumerate(ri[st:st + batch]): out[i] = {'task': 'register', 'answer': int(regs[k][0]), 'registers': [int(x) for x in regs[k]]}
    return out

def e2e_metrics(preds, exs, S2):
    n = len(exs); ans_ok = 0; reg_ok = 0; reg_n = 0; valid = 0
    fam_n = {}; fam_ans = {}; fam_regok = {}; fam_regn = {}; k_n = {}; k_ok = {}; k_all = {}
    for p, ex in zip(preds, exs):
        fam = ex['family']; fam_n[fam] = fam_n.get(fam, 0) + 1
        fam_ans.setdefault(fam, 0); fam_regn.setdefault(fam, 0); fam_regok.setdefault(fam, 0)
        if ex['route']['task'] == 'register':
            kb = _k_bucket(len(ex['route']['program'])); k_n[kb] = k_n.get(kb, 0) + 1; k_ok.setdefault(kb, 0); k_all.setdefault(kb, 0)
        if p is None: continue
        valid += 1
        gt_ans = ex['answer']
        aok = (p['answer'] == gt_ans); ans_ok += int(aok); fam_ans[fam] += int(aok)
        if ex['route']['task'] == 'register':
            kb = _k_bucket(len(ex['route']['program'])); k_ok[kb] += int(aok)
            reg_n += 1; fam_regn[fam] += 1
            gt_regs = S2.simulate_reg_ref(ex['route']['init'], ex['route']['program'])
            rok = (p['registers'] == gt_regs); reg_ok += int(rok); fam_regok[fam] += int(rok); k_all[kb] += int(rok)
    out = {'n': n, 'valid': valid / n, 'answer_exact': ans_ok / n,
           'allregs_exact': (reg_ok / reg_n) if reg_n else None,
           'by_family': {k: {'n': fam_n[k], 'answer_exact': fam_ans[k] / fam_n[k],
                             'allregs_exact': (fam_regok[k] / fam_regn[k] if fam_regn[k] else None)} for k in fam_n},
           'by_k': {k: {'n': k_n[k], 'answer_exact': k_ok[k] / k_n[k], 'allregs_exact': k_all[k] / k_n[k]} for k in sorted(k_n)}}
    return out

def make_random_tasks(exs, seed=777):
    rng = random.Random(seed)
    pools = {'count_char': [], 'register': []}
    while len(pools['count_char']) < 64 or len(pools['register']) < 64:
        ex = D.sample_train_example(rng)
        key = 'count_char' if ex['family'] == 'count_char' else 'register'
        if len(pools[key]) < 64: pools[key].append(ex['route'])
    tasks = []
    for ex in exs:
        key = 'count_char' if ex['route']['task'] == 'count_char' else 'register'
        tasks.append(pools[key][rng.randrange(len(pools[key]))])
    return tasks

def load_ckpt(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck['config']
    model = H5RSeq2Seq(ck.get('src_vocab', D.SRC_VOCAB), d=cfg['d'], enc_layers=cfg['enc_layers'], dec_layers=cfg['dec_layers'],
                       nhead=cfg['nhead'], ffn=cfg['ffn'], dropout=0.0, max_src=cfg['max_src'], max_tgt=cfg['max_tgt']).to(device)
    model.load_state_dict(ck['state_dict']); model.eval()
    return model, ck

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt_glob', default='results/h5r_v2_d128_seed*.pt')
    ap.add_argument('--ckpt', action='append', default=[])
    ap.add_argument('--eval_dir', default='data')
    ap.add_argument('--out', default='results/h5r_v2_eval.json')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--h5s_dir', default='/ship-ai/Hydrogen/h5/s2')
    ap.add_argument('--h5s_ckpt', default='')
    ap.add_argument('--h5s_device', default='cuda')
    ap.add_argument('--e2e_n', type=int, default=0, help='cap per split for e2e (0 = all)')
    ap.add_argument('--route_n', type=int, default=0, help='cap per split for route eval (0 = all)')
    ap.add_argument('--splits', default='', help='comma list to evaluate (default all)')
    ap.add_argument('--skip_e2e', action='store_true')
    ap.add_argument('--skip_ablation', action='store_true')
    ap.add_argument('--crosscheck', type=int, default=16)
    ap.add_argument('--pred_cache_dir', default='results/pred_cache', help="cache/reuse parsed routes per ckpt/split ('none' disables)")
    args = ap.parse_args()
    dev = torch.device(args.device if (torch.cuda.is_available() or args.device == 'cpu') else 'cpu')
    data, special = load_eval(args.eval_dir, cap=args.route_n if args.route_n > 0 else None)
    if args.splits:
        keep = set(args.splits.split(',')); data = {k: v for k, v in data.items() if k in keep}
    ckpts = list(args.ckpt) + sorted(glob.glob(args.ckpt_glob))
    seen_c = set(); ckpts = [c for c in ckpts if not (c in seen_c or seen_c.add(c))]
    assert ckpts, 'no checkpoints'
    S2 = None; h5s_model = None; h5s_ok = False
    if not args.skip_e2e and args.h5s_ckpt:
        if args.h5s_dir not in sys.path: sys.path.insert(0, args.h5s_dir)
        import h5s_v2_core as S2
        if os.path.exists(args.h5s_ckpt):
            h5s_model = S2.load_model(args.h5s_ckpt, args.h5s_device)
            h5s_ok = True; print('loaded H5-S v2', args.h5s_ckpt, flush=True)
        else:
            print('WARN H5-S ckpt not found:', args.h5s_ckpt, flush=True)
    results = {'args': vars(args), 'h5s_ckpt': args.h5s_ckpt if h5s_ok else None, 'ckpts': {}}
    for ck_path in ckpts:
        name = os.path.splitext(os.path.basename(ck_path))[0]
        model, ck = load_ckpt(ck_path, dev)
        nparams = sum(p.numel() for p in model.parameters())
        print(f'=== {name} params={nparams} d={ck["config"]["d"]} steps={ck.get("steps")}', flush=True)
        rec = {'path': ck_path, 'params': nparams, 'config': ck['config'], 'steps': ck.get('steps'),
               'seed': ck.get('seed'), 'n_train_routes': ck.get('n_train_routes'), 'splits': {}, 'special': []}
        use_cache = args.pred_cache_dir and args.pred_cache_dir != 'none'
        if use_cache: os.makedirs(args.pred_cache_dir, exist_ok=True)
        cache_sp = os.path.join(args.pred_cache_dir, name + '__special.json') if use_cache else None
        parsed_special = None
        if special:
            if cache_sp and os.path.exists(cache_sp):
                parsed_special = json.load(open(cache_sp))
            else:
                sh = generate_routes(model, special, dev, args.batch)
                parsed_special = [D.decode_route_tokens(h) for h in sh]
                if cache_sp: json.dump(parsed_special, open(cache_sp, 'w'))
        for split, exs in data.items():
            t0 = time.time()
            cache_p = os.path.join(args.pred_cache_dir, name + '__' + split + '.json') if use_cache else None
            if cache_p and os.path.exists(cache_p):
                cd = json.load(open(cache_p)); parsed = cd['parsed']; n_tok_exact = cd['tok_exact']; cached = True
            else:
                hist = generate_routes(model, exs, dev, args.batch)
                parsed = [D.decode_route_tokens(h) for h in hist]
                n_tok_exact = sum(1 for h, ex in zip(hist, exs) if h == D.route_to_tokens(ex['route'])) / len(exs)
                if cache_p: json.dump({'parsed': parsed, 'tok_exact': n_tok_exact}, open(cache_p, 'w'))
                cached = False
            rm = route_metrics(parsed, exs)
            rm['token_sequence_exact'] = n_tok_exact
            rm['cached_routes'] = cached
            rec['splits'][split] = {'route': rm}
            print(f'[{name}] {split} route exact={rm["exact"]:.4f} by_family=' + json.dumps({k: round(v["exact"], 4) for k, v in rm['by_family'].items()}) + f' ({time.time()-t0:.1f}s)', flush=True)
            if h5s_ok:
                ne = min(len(exs), args.e2e_n) if args.e2e_n > 0 else len(exs)
                p_ex = parsed[:ne]; e_ex = exs[:ne]
                # cross-check batched vs reference execute() on a few examples
                if args.crosscheck > 0:
                    chk_idx = [i for i, p in enumerate(p_ex) if p is not None][:args.crosscheck]
                    bpred = h5s_predict(h5s_model, [p_ex[i] for i in chk_idx], torch.device(args.h5s_device), S2, batch=64)
                    mism = 0; nchk = 0
                    for j, i in enumerate(chk_idx):
                        st = S2.execute(h5s_model, p_ex[i])
                        if st.get('task') in ('abstain',): continue
                        nchk += 1
                        if st.get('answer') != bpred[j]['answer']: mism += 1
                        if p_ex[i]['task'] == 'register' and st.get('registers') != bpred[j]['registers']: mism += 1
                    rec['splits'][split]['batched_vs_execute'] = {'checked': nchk, 'mismatches': mism}
                pred_routed = h5s_predict(h5s_model, p_ex, torch.device(args.h5s_device), S2, batch=512)
                rec['splits'][split]['e2e_routed'] = e2e_metrics(pred_routed, e_ex, S2)
                pred_oracle = h5s_predict(h5s_model, [ex['route'] for ex in e_ex], torch.device(args.h5s_device), S2, batch=512)
                rec['splits'][split]['e2e_oracle'] = e2e_metrics(pred_oracle, e_ex, S2)
                if not args.skip_ablation:
                    rec['splits'][split]['e2e_route_off'] = e2e_metrics(h5s_predict(h5s_model, [None] * ne, torch.device(args.h5s_device), S2, batch=512), e_ex, S2)
                    rand_tasks = make_random_tasks(e_ex, seed=777 + len(split))
                    rec['splits'][split]['e2e_route_random'] = e2e_metrics(h5s_predict(h5s_model, rand_tasks, torch.device(args.h5s_device), S2, batch=512), e_ex, S2)
                er = rec['splits'][split]['e2e_routed']; eo = rec['splits'][split]['e2e_oracle']
                print(f'   e2e routed={er["answer_exact"]:.4f} oracle={eo["answer_exact"]:.4f} off={rec["splits"][split]["e2e_route_off"]["answer_exact"] if not args.skip_ablation else None} random={rec["splits"][split]["e2e_route_random"]["answer_exact"] if not args.skip_ablation else None}', flush=True)
        if parsed_special is not None:
            parsed_sp = parsed_special
            for item, p in zip(special, parsed_sp):
                ok = (p == item['route'])
                sr = {'name': item['name'], 'prompt': item['prompt'], 'route': p, 'gt_route': item['route'], 'route_exact': ok}
                if h5s_ok:
                    st = S2.execute(h5s_model, p) if p is not None else None
                    sr['h5s_state'] = st
                    sr['e2e_exact'] = bool(st and st.get('answer') == (item['route']['text'].count(item['route']['target']) if item['route']['task'] == 'count_char' else D.simulate(item['route']['init'], item['route']['program'])[0]))
                rec['special'].append(sr)
            print('SPECIAL', json.dumps([{k: s[k] for k in ('name', 'route_exact', 'route') if k in s} | ({'e2e_exact': s['e2e_exact']} if 'e2e_exact' in s else {}) for s in rec['special']], ensure_ascii=False), flush=True)
        results['ckpts'][name] = rec
        with open(args.out, 'w') as f: json.dump(results, f, indent=1)
    # aggregate across checkpoints (mean +/- population std)
    split_names = list(data.keys())
    agg = {}
    for split in split_names:
        recs = [c['splits'][split] for c in results['ckpts'].values() if split in c['splits']]
        a = {'n_ckpts': len(recs)}
        for key in ('exact', 'sim_answer_exact'):
            vals = [r['route'][key] for r in recs]
            a['route_' + key] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals)), 'values': vals}
        for fam in ('count_char', 'register', 'arith'):
            vals = [r['route']['by_family'][fam]['exact'] for r in recs if fam in r['route']['by_family']]
            if vals: a['route_' + fam + '_exact'] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals)), 'values': vals}
        if h5s_ok:
            for cond in ('e2e_routed', 'e2e_oracle', 'e2e_route_off', 'e2e_route_random'):
                vals = [r[cond]['answer_exact'] for r in recs if cond in r]
                if vals: a[cond + '_answer_exact'] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals)), 'values': vals}
                if cond in ('e2e_routed', 'e2e_oracle'):
                    for fam in ('count_char', 'register', 'arith'):
                        vals = [r[cond]['by_family'][fam]['answer_exact'] for r in recs if cond in r and fam in r[cond]['by_family']]
                        if vals: a[f'{cond}_{fam}_answer_exact'] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals)), 'values': vals}
        agg[split] = a
    results['aggregate'] = agg
    with open(args.out, 'w') as f: json.dump(results, f, indent=1)
    print('WROTE', args.out, flush=True)

if __name__ == '__main__':
    main()