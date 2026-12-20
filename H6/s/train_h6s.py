#!/usr/bin/env python3
"""H6-S v1 iterative training (true-Q7 hypercube): same H5-S v2 recipe (inner T-step
state iteration, curriculum, verifier failure mining, replay) with the hypercube adjacency.
No attention/KV/LLM. New weights only."""
import argparse, json, math, os, random, time
import torch, torch.nn.functional as F
import h6s_core as C


DEFAULT_ROUNDS = [
    {'steps': 5000, 'char': [4, 8], 'reg': [1, 6], 'ir': [4, 8]},
    {'steps': 5000, 'char': [4, 12], 'reg': [1, 10], 'ir': [4, 12]},
    {'steps': 5000, 'char': [4, 16], 'reg': [1, 14], 'ir': [4, 16]},
    {'steps': 5000, 'char': [4, 20], 'reg': [1, 16], 'ir': [4, 16]},
]
EARLY_CHAR_ROUNDS = [
    {'steps': 625, 'char': [4, 8], 'reg': [1, 6], 'ir': [4, 8]},
    {'steps': 625, 'char': [4, 12], 'reg': [1, 10], 'ir': [4, 12]},
    {'steps': 625, 'char': [4, 16], 'reg': [1, 14], 'ir': [4, 16]},
    {'steps': 625, 'char': [4, 20], 'reg': [1, 16], 'ir': [4, 16]},
]

def lr_at(step, total, base, warmup):
    if step < warmup: return base * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p))))

@torch.no_grad()
def quick_eval(model, device, gen, n=512):
    model.eval(); res = {}
    cc = C.sample_char(n, 4, 20, device, gen); o = model.forward_char(cc['chars'], cc['target'], cc['L'])
    res['char_in_dist'] = (o['count_logits'].argmax(-1) == cc['y']).float().mean().item()
    fl = torch.randint(21, 33, (n,), device=device, generator=gen)
    cc = C.sample_char(n, 21, 32, device, gen, fixed_lengths=fl); o = model.forward_char(cc['chars'], cc['target'], cc['L'])
    res['char_len_gen_21_32'] = (o['count_logits'].argmax(-1) == cc['y']).float().mean().item()
    for K in (4, 8, 16):
        rb = C.sample_reg(n, K, K, device, gen, fixed_K=K); o = model.forward_reg(rb['init'], rb['prog'], rb['K'])
        res[f'reg_K{K}'] = (o['reg_logits'].argmax(-1) == rb['y']).all(-1).float().mean().item()
    for K in (8, 16):
        qb = C.sample_ir(n, K, K, device, gen, fixed_K=K); o = model.forward_ir(qb['ops'], qb['args'], qb['K'])
        res[f'ir_K{K}'] = (o['stack_logits'][:, 0].argmax(-1) == qb['stack'][:, 0]).float().mean().item()
    model.train(); return res

@torch.no_grad()
def mine_failures(model, device, gen, rounds_rng, tasks, n_per_task=1024):
    """Verifier-driven failure mining: collect wrong instances per task into replay buffers."""
    model.eval(); buf = {}; stats = {}
    for task in tasks:
        fails = None; nfail = 0
        if task == 'char':
            lo, hi = rounds_rng['char']
            cc = C.sample_char(n_per_task, lo, hi, device, gen)
            o = model.forward_char(cc['chars'], cc['target'], cc['L'])
            wrong = (o['count_logits'].argmax(-1) != cc['y'])
            nfail = int(wrong.sum().item())
            if nfail: fails = {'chars': cc['chars'][wrong], 'target': cc['target'][wrong], 'L': cc['L'][wrong], 'y': cc['y'][wrong]}
        elif task == 'reg':
            lo, hi = rounds_rng['reg']
            rb = C.sample_reg(n_per_task, lo, hi, device, gen)
            o = model.forward_reg(rb['init'], rb['prog'], rb['K'])
            wrong = ~(o['reg_logits'].argmax(-1) == rb['y']).all(-1)
            nfail = int(wrong.sum().item())
            if nfail: fails = {'init': rb['init'][wrong], 'prog': rb['prog'][wrong], 'K': rb['K'][wrong], 'y': rb['y'][wrong]}
        else:
            lo, hi = rounds_rng['ir']
            qb = C.sample_ir(n_per_task, lo, hi, device, gen)
            o = model.forward_ir(qb['ops'], qb['args'], qb['K'])
            wrong = (o['stack_logits'][:, 0].argmax(-1) != qb['stack'][:, 0])
            nfail = int(wrong.sum().item())
            if nfail: fails = {'ops': qb['ops'][wrong], 'args': qb['args'][wrong], 'K': qb['K'][wrong], 'stack': qb['stack'][wrong], 'depth': qb['depth'][wrong]}
        stats[task] = nfail / n_per_task
        if fails is not None: buf[task] = fails
    model.train(); return buf, stats

VAR_T_KEYS = {'chars', 'prog', 'ops', 'args'}

def _pad_T(x, T):
    if x.ndim < 2: return x
    d = T - x.shape[1]
    if d <= 0: return x
    return F.pad(x, (0, 0) * (x.ndim - 2) + (0, d))

def merge_buf(old, new, cap=20000):
    if old is None: return {k: v[:cap].clone() for k, v in new.items()}
    T = max(max(old[k].shape[1] for k in VAR_T_KEYS if k in old), max(new[k].shape[1] for k in VAR_T_KEYS if k in new))
    out = {}
    for k in old:
        a, b = old[k], new[k]
        if k in VAR_T_KEYS:
            a = _pad_T(a, T); b = _pad_T(b, T)
        out[k] = torch.cat([a, b], dim=0)[-cap:].clone()
    return out

def replay_batch(buf, task, B, device):
    n = next(iter(buf.values())).shape[0]
    idx = torch.randint(0, n, (B,), device=device)
    return {k: v[idx] for k, v in buf.items()}

def build_batch(task, B, rnd, replay, fail_frac, dev, gen):
    """Always returns exactly B trajectories: n_rep mined failures + (B-n_rep) fresh samples."""
    n_rep = 0
    if replay.get(task) is not None and fail_frac > 0:
        bn = next(iter(replay[task].values())).shape[0]
        n_rep = min(int(round(B * fail_frac)), bn)
    n_fresh = B - n_rep
    fresh = None
    if n_fresh > 0:
        if task == 'char': fresh = C.sample_char(n_fresh, rnd['char'][0], rnd['char'][1], dev, gen)
        elif task == 'reg': fresh = C.sample_reg(n_fresh, rnd['reg'][0], rnd['reg'][1], dev, gen)
        else: fresh = C.sample_ir(n_fresh, rnd['ir'][0], rnd['ir'][1], dev, gen)
    if n_rep == 0: return fresh, False
    rep = replay_batch(replay[task], task, n_rep, dev)
    if n_fresh == 0: return rep, True
    T = max(max(fresh[k].shape[1] for k in VAR_T_KEYS if k in fresh), max(rep[k].shape[1] for k in VAR_T_KEYS if k in rep))
    out = {}
    for k in rep:  # replay keys are the batch keys actually needed for the loss
        a, b = fresh[k], rep[k]
        if k in VAR_T_KEYS: a = _pad_T(a, T); b = _pad_T(b, T)
        out[k] = torch.cat([a, b], dim=0)
    return out, True

def compute_loss(model, task, batch, args, train=True):
    if task == 'char':
        o = model.forward_char(batch['chars'], batch['target'], batch['L'], noise=args.noise, u_drop=args.u_drop)
        loss = F.cross_entropy(o['count_logits'].float(), batch['y'])
        if args.tape_w > 0 and o['tape_logits'] is not None:
            B, T = batch['chars'].shape
            mask = torch.arange(T, device=batch['chars'].device)[None, :] < batch['L'][:, None]
            tl = o['tape_logits'].float()
            loss = loss + args.tape_w * F.cross_entropy(tl[mask], batch['chars'][mask])
        return loss
    if task == 'reg':
        o = model.forward_reg(batch['init'], batch['prog'], batch['K'], noise=args.noise, u_drop=args.u_drop, mask_drop=args.mask_drop)
        return F.cross_entropy(o['reg_logits'].float().reshape(-1, C.V), batch['y'].reshape(-1))
    o = model.forward_ir(batch['ops'], batch['args'], batch['K'], noise=args.noise, u_drop=args.u_drop)
    sl = o['stack_logits'].float()
    loss = F.cross_entropy(sl[:, 0, :], batch['stack'][:, 0])
    if args.stack_w > 0:
        # supervise all 4 stack cells (unused slots have target 0) so the explicit final stack state is exact
        loss = loss + args.stack_w * F.cross_entropy(sl.reshape(-1, C.V), batch['stack'].reshape(-1))
    return loss

def run(args):
    torch.manual_seed(args.seed); random.seed(args.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    all_rounds = json.loads(args.rounds_json) if args.rounds_json else (EARLY_CHAR_ROUNDS if args.early_char else DEFAULT_ROUNDS)
    tasks = [t for t in args.tasks.split(',') if t]
    prev = None; start_round = 0; base_steps = 0; base_traj = {t: 0 for t in tasks}; history = []
    if args.resume and os.path.exists(args.out) and os.path.exists(args.out.replace('.pt', '_train.json')):
        prev = json.load(open(args.out.replace('.pt', '_train.json')))
        uniq = {int(x['round']): x for x in prev['rounds']}
        history = [uniq[k] for k in sorted(uniq)]
        start_round = (max(uniq) + 1) if uniq else 0
        base_steps = int(prev['steps']); base_traj = {t: int(prev.get('traj', {}).get(t, 0)) for t in tasks}
    rounds = all_rounds[start_round:]
    total_steps = sum(r['steps'] for r in all_rounds)
    m = C.H6S(d=args.d, hid=args.hid, n_cells=C.N, graph=args.graph, graph_seed=args.graph_seed, counter_mode=args.counter_mode, counter_pos_mode=args.counter_pos_mode).to(dev); m.train(); m.use_ckpt = True
    if start_round > 0:
        ck0 = torch.load(args.out, map_location=dev, weights_only=False)
        miss, unexp = m.load_state_dict(ck0['state_dict'], strict=False)
        bad = [k for k in miss if not (k.startswith('adj') or k.endswith('_nbr') or k.endswith('_readout') or k.endswith('_addrs') or k == 'tape_addr_idx')]
        if bad or unexp: raise RuntimeError(f'resume mismatch {miss} {unexp}')
        print(f'RESUMED from {args.out} at round {start_round}, base_steps {base_steps}, base_traj {base_traj}', flush=True)
    params = sum(p.numel() for p in m.parameters())
    print('H6-S', 'graph', args.graph, 'counter_mode', args.counter_mode, 'counter_pos_mode', args.counter_pos_mode, 'params', params, 'state_bytes_nominal', m.num_state_bytes(), 'state_bytes_active',
          {'char_counter': len(m.cnt_addrs) * args.d * 4, 'char_tape': 32 * args.d * 4, 'reg': 8 * args.d * 4, 'ir': 4 * args.d * 4},
          'active_cells', {'counter': m.cnt_addrs, 'tape': m.tape_addrs, 'reg': C.REG_ADDRS, 'ir': C.IR_ADDRS},
          'device', dev, 'tasks', tasks, flush=True)
    print('free/total GB', [round(x / 1e9, 2) for x in torch.cuda.mem_get_info()] if dev.type == 'cuda' else 'cpu', flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.95))
    gen = torch.Generator(device=dev); gen.manual_seed(args.seed + 1 + start_round * 17)
    sched_gen = torch.Generator(device='cpu'); sched_gen.manual_seed(args.seed + 2 + start_round * 17)
    probs = torch.tensor([{'char': 0.4, 'reg': 0.4, 'ir': 0.2}[t] for t in tasks]); probs = probs / probs.sum()
    traj = dict(base_traj); replay = {t: None for t in tasks}; hist = history
    step = base_steps; t0 = time.time(); round_meta = history
    for ri_rel, rnd in enumerate(rounds):
        ri = start_round + ri_rel
        r_buf, fail_stats = mine_failures(m, dev, gen, rnd, tasks, n_per_task=args.mine_n) if ri > 0 else ({t: None for t in tasks}, {})
        for task in tasks:
            if r_buf.get(task) is not None: replay[task] = merge_buf(replay[task], r_buf[task], cap=args.replay_cap)
        if ri > 0:
            print(f'[round {ri} start] mined failure rates {fail_stats}; replay sizes ' + str({t: (0 if replay[t] is None else next(iter(replay[t].values())).shape[0]) for t in tasks}), flush=True)
        # deterministic per-round task schedule (char 40% / reg 40% / ir 20% when all 3 tasks enabled)
        if len(tasks) == 1:
            counts = {tasks[0]: rnd['steps']}
        else:
            pr = {'char': 0.4, 'reg': 0.4, 'ir': 0.2}
            counts = {t: int(rnd['steps'] * pr[t]) for t in tasks}
            rem = rnd['steps'] - sum(counts.values()); k = 0
            while rem > 0: counts[tasks[k % len(tasks)]] += 1; rem -= 1; k += 1
        seq = [t for t in tasks for _ in range(counts[t])]
        perm = torch.randperm(len(seq), generator=sched_gen).tolist(); seq = [seq[i] for i in perm]
        rs = {'round': ri, 'steps': rnd['steps'], 'char': rnd['char'], 'reg': rnd['reg'], 'ir': rnd['ir'], 'fail_stats': fail_stats, 'replay_sizes': {t: (0 if replay[t] is None else next(iter(replay[t].values())).shape[0]) for t in tasks}, 'task_steps': counts}
        for si in range(rnd['steps']):
            lr = lr_at(step, total_steps, args.lr, args.warmup)
            for pg in opt.param_groups: pg['lr'] = lr
            task = seq[si]
            if task == 'char': lb = args.char_batch
            elif task == 'reg': lb = args.reg_batch
            else: lb = args.ir_batch
            batch, is_replay = build_batch(task, lb, rnd, replay, args.fail_frac, dev, gen)
            bs = next(iter(batch.values())).shape[0]; traj[task] += bs
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(args.amp and dev.type == 'cuda')):
                loss = compute_loss(m, task, batch, args)
            opt.zero_grad(set_to_none=True); loss.backward()
            if args.clip > 0: torch.nn.utils.clip_grad_norm_(m.parameters(), args.clip)
            opt.step(); step += 1
            if step % args.log_every == 0:
                print(f'step {step}/{total_steps} r{ri} task={task}{"(replay)" if is_replay else ""} loss {loss.item():.4f} lr {lr:.2e} elapsed {time.time()-t0:.0f}s', flush=True)
        m.eval(); qe = quick_eval(m, dev, gen, n=args.quick_n); m.train()
        rs['quick_eval'] = qe; rs['traj'] = dict(traj); rs['elapsed_s'] = time.time() - t0
        round_meta.append(rs)
        print(f'[round {ri} end] {json.dumps(qe)} traj={traj} elapsed={time.time()-t0:.0f}s', flush=True)
        ck = {'state_dict': m.state_dict(), 'config': {'d': args.d, 'hid': args.hid, 'n_cells': C.N, 'graph': args.graph, 'graph_seed': args.graph_seed, 'counter_mode': args.counter_mode, 'counter_pos_mode': args.counter_pos_mode},
              'meta': {'seed': args.seed, 'steps': step, 'traj': dict(traj), 'tasks': tasks, 'rounds': round_meta,
                       'params': params, 'state_bytes_nominal': m.num_state_bytes(), 'graph': args.graph, 'graph_seed': args.graph_seed, 'counter_mode': args.counter_mode, 'counter_pos_mode': args.counter_pos_mode, 'version': 'h6s-v1', 'arch': 'H6S'}}
        torch.save(ck, args.out)
        json.dump({'seed': args.seed, 'steps': step, 'traj': traj, 'params': params, 'rounds': round_meta, 'elapsed_s': time.time() - t0},
                  open(args.out.replace('.pt', '_train.json'), 'w'), indent=1)
    print('DONE total_traj', traj, 'total', sum(traj.values()), 'elapsed', time.time() - t0, flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=20261219)
    ap.add_argument('--tasks', default='char,reg,ir')
    ap.add_argument('--early_char', action='store_true')
    ap.add_argument('--rounds_json', default='')
    ap.add_argument('--d', type=int, default=C.D); ap.add_argument('--hid', type=int, default=C.HID)
    ap.add_argument('--char_batch', type=int, default=512); ap.add_argument('--reg_batch', type=int, default=512); ap.add_argument('--ir_batch', type=int, default=512)
    ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--warmup', type=int, default=300); ap.add_argument('--clip', type=float, default=1.0)
    ap.add_argument('--noise', type=float, default=0.02); ap.add_argument('--u_drop', type=float, default=0.05); ap.add_argument('--mask_drop', type=float, default=0.05)
    ap.add_argument('--tape_w', type=float, default=0.1); ap.add_argument('--stack_w', type=float, default=0.25)
    ap.add_argument('--fail_frac', type=float, default=0.25); ap.add_argument('--mine_n', type=int, default=1024); ap.add_argument('--replay_cap', type=int, default=20000)
    ap.add_argument('--quick_n', type=int, default=512); ap.add_argument('--log_every', type=int, default=500)
    ap.add_argument('--amp', type=int, default=1); ap.add_argument('--resume', action='store_true'); ap.add_argument('--graph', default='hypercube', choices=['hypercube', 'random']); ap.add_argument('--graph_seed', type=int, default=12345)
    ap.add_argument('--counter_mode', default='q6', choices=['q6', 'snake33'])
    ap.add_argument('--counter_pos_mode', default='learned', choices=['learned', 'none'])
    ap.add_argument('--out', default='results/h6s.pt')
    a = ap.parse_args(); run(a)
