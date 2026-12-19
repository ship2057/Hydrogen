#!/usr/bin/env python3
"""Evaluate H5-R -> H5-S end-to-end, plus ablations and the no-H5-R baselines.

Metrics:
  program exact accuracy (all 12 tokens, K=4 instructions)
  H5-R -> H5-S exact final-register accuracy (H5-S argmax vs exact simulator final)
  H5-R -> Python simulator (routing-only, isolates H5-R from H5-S)
  oracle program -> H5-S (upper bound of executor)
  route off (zero program) / route random -> H5-S (H5-R necessity controls)
  direct-answer seq2seq baseline (prompt -> final registers, bypasses H5-R and H5-S)
"""
import argparse, glob, json, os, random, statistics, sys, time
import torch
import data_gen as D
from h5_r_core import H5RSeq2Seq

H5_DIR = '/ship-ai/Hydrogen/h5'
sys.path.insert(0, H5_DIR)
from h5_s_core import H5StateCore  # noqa: E402

def load_router(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    cfg = ck['config']
    m = H5RSeq2Seq(cfg['src_vocab'], d=cfg['d'], enc_layers=cfg['enc_layers'],
                   dec_layers=cfg['dec_layers'], nhead=cfg['nhead'], ffn=cfg['ffn'],
                   mode=cfg['mode']).to(dev)
    m.load_state_dict(ck['state_dict'])
    m.eval()
    return m, ck

def encode_chunk(chunk, stoi, dev):
    src = [D.encode_prompt(ex['prompt'], stoi) for ex in chunk]
    lens = torch.tensor([len(x) for x in src], dtype=torch.long, device=dev)
    L = max(len(x) for x in src)
    ids = torch.zeros(len(chunk), L, dtype=torch.long, device=dev)
    for j, x in enumerate(src):
        ids[j, :len(x)] = torch.tensor(x, dtype=torch.long, device=dev)
    return ids, lens

@torch.no_grad()
def eval_controls(h5s, ds, dev, seed_random=987654321):
    """H5-S execution with oracle / zero / random programs (no H5-R)."""
    n = len(ds)
    init = torch.tensor([ex['init'] for ex in ds], dtype=torch.long, device=dev)
    gt_prog = torch.tensor([ex['prog'] for ex in ds], dtype=torch.long, device=dev)
    gt_final = torch.tensor([ex['final'] for ex in ds], dtype=torch.long, device=dev)
    rng = random.Random(seed_random)
    rand_prog = torch.tensor([[[rng.randrange(D.OPS), rng.randrange(D.R), rng.randrange(D.V)]
                               for _ in range(D.K)] for _ in range(n)], dtype=torch.long, device=dev)
    zero_prog = torch.zeros_like(gt_prog)
    res = {}
    for name, prog in (('oracle', gt_prog), ('route_off_zero', zero_prog), ('route_random', rand_prog)):
        preds = []
        for i in range(0, n, 512):
            logits = h5s(init[i:i + 512], prog[i:i + 512])
            preds.append(logits.argmax(-1))
        pred = torch.cat(preds, 0)
        res[name] = {
            'exact_final_acc': (pred == gt_final).all(-1).float().mean().item(),
            'reg_acc': (pred == gt_final).float().mean().item(),
        }
    return res

@torch.no_grad()
def eval_program_router(model, ds, h5s, dev, stoi, compute_controls=True):
    n = len(ds)
    init_all = torch.tensor([ex['init'] for ex in ds], dtype=torch.long, device=dev)
    gt_prog_all = torch.tensor([ex['prog'] for ex in ds], dtype=torch.long, device=dev)
    gt_final_all = torch.tensor([ex['final'] for ex in ds], dtype=torch.long, device=dev)
    gt_tok_all = gt_prog_all.reshape(n, 12)
    parse_ok = sum(1 for ex in ds if D.parse_init(ex['prompt']) == ex['init'])

    pred_tok = []; pred_prog_list = []; eos_ok = 0
    for i in range(0, n, 256):
        chunk = ds[i:i + 256]
        ids, lens = encode_chunk(chunk, stoi, dev)
        out = model.generate(ids, lens)  # B,13
        pred_tok.append(out[:, :12])
        eos_ok += (out[:, 12] == D.OUT_EOS).sum().item()
        pred_prog_list.extend(out[:, :12].reshape(-1, 4, 3).cpu().tolist())
    pred_tok = torch.cat(pred_tok, 0)  # n,12
    pred_prog = pred_tok.reshape(n, 4, 3)
    prog_exact = (pred_tok == gt_tok_all).all(-1)
    tok_acc = (pred_tok == gt_tok_all).float().mean().item()
    # factor accuracies: op positions 0,3,6,9; target 1,4,7,10; arg 2,5,8,11
    op_acc = (pred_tok[:, 0::3] == gt_tok_all[:, 0::3]).float().mean().item()
    tgt_acc = (pred_tok[:, 1::3] == gt_tok_all[:, 1::3]).float().mean().item()
    arg_acc = (pred_tok[:, 2::3] == gt_tok_all[:, 2::3]).float().mean().item()
    # per-instruction exact
    instr_exact = (pred_prog == gt_prog_all).all(-1).float().mean().item()

    # routing-only: execute predicted program with exact Python simulator
    sim_pred = torch.tensor([D.simulate(ex['init'], p) for ex, p in zip(ds, pred_prog_list)],
                            dtype=torch.long)
    route_sim_exact = (sim_pred == gt_final_all.cpu()).all(-1).float().mean().item()
    route_sim_reg = (sim_pred == gt_final_all.cpu()).float().mean().item()

    # end-to-end: H5-S executes predicted program (with parsed init)
    h5_pred = []
    h5_agree_sim = 0
    for i in range(0, n, 256):
        prog_t = pred_prog[i:i + 256].to(dev)
        logits = h5s(init_all[i:i + 256], prog_t)
        h5_pred.append(logits.argmax(-1).cpu())
    h5_pred = torch.cat(h5_pred, 0)
    e2e_exact = (h5_pred == gt_final_all.cpu()).all(-1).float().mean().item()
    e2e_reg = (h5_pred == gt_final_all.cpu()).float().mean().item()
    h5_agree_sim = (h5_pred == sim_pred).all(-1).float().mean().item()

    per_template = {}
    for j, ex in enumerate(ds):
        t = ex['template']
        rec = per_template.setdefault(t, [0, 0])
        rec[0] += int(bool(prog_exact[j].item())); rec[1] += 1
    per_template = {t: {'exact_acc': c / m, 'n': m} for t, (c, m) in sorted(per_template.items())}
    res = {
        'n': n,
        'parse_acc': parse_ok / n,
        'per_template': per_template,
        'program_exact_acc': prog_exact.float().mean().item(),
        'program_exact_std_err': prog_exact.float().std().item() / (n ** 0.5) if n > 1 else 0.0,
        'program_tok_acc': tok_acc,
        'op_acc': op_acc, 'target_acc': tgt_acc, 'arg_acc': arg_acc,
        'instruction_exact_acc': instr_exact,
        'eos_rate': eos_ok / n,
        'route_sim_exact_acc': route_sim_exact,
        'route_sim_reg_acc': route_sim_reg,
        'e2e_h5s_exact_acc': e2e_exact,
        'e2e_h5s_reg_acc': e2e_reg,
        'h5s_exec_agree_with_sim': h5_agree_sim,
    }
    if compute_controls:
        res['controls'] = eval_controls(h5s, ds, dev)
    return res

@torch.no_grad()
def eval_direct_baseline(model, ds, dev, stoi):
    n = len(ds)
    gt_final_all = torch.tensor([ex['final'] for ex in ds], dtype=torch.long)
    preds = []
    for i in range(0, n, 256):
        chunk = ds[i:i + 256]
        ids, lens = encode_chunk(chunk, stoi, dev)
        out = model.generate(ids, lens)  # B,5
        preds.append(out[:, :4].cpu())
    pred = torch.cat(preds, 0)
    exact = (pred == gt_final_all).all(-1).float().mean().item()
    reg = (pred == gt_final_all).float().mean().item()
    return {'n': n, 'direct_exact_acc': exact, 'direct_reg_acc': reg}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--h5_ckpt', default=os.path.join(H5_DIR, 'results', 'h5_s_seed20261219.pt'))
    ap.add_argument('--program_ckpts', nargs='*', default=[])
    ap.add_argument('--direct_ckpts', nargs='*', default=[])
    ap.add_argument('--program_glob', default='')
    ap.add_argument('--direct_glob', default='')
    ap.add_argument('--n', type=int, default=4096)
    ap.add_argument('--data_seed', type=int, default=20261220)
    ap.add_argument('--splits', default='seen,test_templates,test_paraphrase,test_novel_phrasing')
    ap.add_argument('--out', default='results/h5_r_eval.json')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    dev = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    prog_paths = list(args.program_ckpts)
    dir_paths = list(args.direct_ckpts)
    if args.program_glob:
        prog_paths += sorted(glob.glob(args.program_glob))
    if args.direct_glob:
        dir_paths += sorted(glob.glob(args.direct_glob))
    prog_paths = [p for p in prog_paths if p.endswith('.pt')]
    dir_paths = [p for p in dir_paths if p.endswith('.pt')]

    stoi, vocab = D.build_vocab()
    splits = args.splits.split(',')
    datasets = {s: D.make_dataset(s, args.n, seed=args.data_seed) for s in splits}

    h5s = H5StateCore().to(dev)
    h5s.load_state_dict(torch.load(args.h5_ckpt, map_location=dev))
    h5s.eval()
    h5_params = sum(p.numel() for p in h5s.parameters())

    out = {'config': {'h5_ckpt': args.h5_ckpt, 'h5_params': h5_params, 'n': args.n,
                      'data_seed': args.data_seed, 'splits': splits,
                      'program_ckpts': prog_paths, 'direct_ckpts': dir_paths},
           'h5_params': h5_params, 'runs': {'program': [], 'direct': []}}
    # H5-S controls do not depend on router seed
    out['h5s_controls'] = {s: eval_controls(h5s, datasets[s], dev) for s in splits}

    for p in prog_paths:
        model, ck = load_router(p, dev)
        t0 = time.time()
        per = {s: eval_program_router(model, datasets[s], h5s, dev, stoi) for s in splits}
        rec = {'ckpt': p, 'seed': ck['seed'], 'params': ck['params'],
               'steps': ck['steps'], 'config': ck['config'], 'splits': per,
               'eval_elapsed_s': time.time() - t0}
        out['runs']['program'].append(rec)
        print('PROGRAM', json.dumps({'ckpt': p, 'seed': ck['seed'], 'params': ck['params'],
              'splits': {s: {k: per[s][k] for k in ('program_exact_acc', 'e2e_h5s_exact_acc',
                          'route_sim_exact_acc', 'h5s_exec_agree_with_sim', 'parse_acc')} for s in splits}}), flush=True)
    for p in dir_paths:
        model, ck = load_router(p, dev)
        per = {s: eval_direct_baseline(model, datasets[s], dev, stoi) for s in splits}
        rec = {'ckpt': p, 'seed': ck['seed'], 'params': ck['params'],
               'steps': ck['steps'], 'config': ck['config'], 'splits': per}
        out['runs']['direct'].append(rec)
        print('DIRECT', json.dumps({'ckpt': p, 'seed': ck['seed'], 'splits': per}), flush=True)

    # aggregate mean/std across seeds
    def agg(vals):
        return {'mean': statistics.mean(vals), 'std': statistics.pstdev(vals) if len(vals) > 1 else 0.0,
                'n_seeds': len(vals)}
    out['summary'] = {}
    for kind, keymap in (('program', {
            'program_exact_acc': 'program_exact_acc',
            'e2e_h5s_exact_acc': 'e2e_h5s_exact_acc',
            'route_sim_exact_acc': 'route_sim_exact_acc',
            'h5s_exec_agree_with_sim': 'h5s_exec_agree_with_sim',
            'program_tok_acc': 'program_tok_acc',
            'op_acc': 'op_acc', 'target_acc': 'target_acc', 'arg_acc': 'arg_acc'}),
        ('direct', {'direct_exact_acc': 'direct_exact_acc', 'direct_reg_acc': 'direct_reg_acc'})):
        runs = out['runs'][kind]
        if not runs:
            continue
        out['summary'][kind] = {}
        for s in splits:
            out['summary'][kind][s] = {}
            for k, mk in keymap.items():
                vals = [r['splits'][s][mk] for r in runs]
                out['summary'][kind][s][k] = agg(vals)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=1)
    print('SUMMARY', json.dumps(out['summary']), flush=True)
    print('CONTROLS', json.dumps(out['h5s_controls']), flush=True)
    print('WROTE', args.out, flush=True)

if __name__ == '__main__':
    main()
