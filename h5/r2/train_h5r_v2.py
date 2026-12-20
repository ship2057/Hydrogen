#!/usr/bin/env python3
"""Train H5-R v2 router (new pointer-generator seq2seq, from scratch) on >=2M routes."""
import argparse, json, math, os, random, time
import numpy as np
import torch
import torch.nn.functional as F
import data_gen_v2 as D
from h5r_v2_core import H5RSeq2Seq

def load_train_data(data_dir):
    import glob
    files = sorted(glob.glob(os.path.join(data_dir, 'shard_*.npz')))
    assert files, 'no shards in ' + data_dir
    inps = []; tgts = []; hashes = []; inp_offsets = []; tgt_offsets = []
    n = 0; in_base = 0; tg_base = 0
    for f in files:
        d = np.load(f)
        inps.append(d['inp'].astype(np.int64)); tgts.append(d['tgt'].astype(np.int64))
        io = d['inp_off'].astype(np.int64); to = d['tgt_off'].astype(np.int64)
        inp_offsets.append(io[:-1] + in_base); tgt_offsets.append(to[:-1] + tg_base)
        in_base += int(io[-1]); tg_base += int(to[-1]); n += len(io) - 1
        hashes.append(d['hashes'].astype(np.uint64))
    inp = torch.from_numpy(np.concatenate(inps)); tgt = torch.from_numpy(np.concatenate(tgts))
    inp_off = torch.from_numpy(np.concatenate(inp_offsets + [np.array([in_base], dtype=np.int64)]))
    tgt_off = torch.from_numpy(np.concatenate(tgt_offsets + [np.array([tg_base], dtype=np.int64)]))
    return inp, inp_off, tgt, tgt_off, n, np.concatenate(hashes)

def make_batch(idx, inp, inp_off, tgt, tgt_off, device):
    B = len(idx)
    srcs = [inp[int(inp_off[i]):int(inp_off[i + 1])] for i in idx]
    tgts = [tgt[int(tgt_off[i]):int(tgt_off[i + 1])] for i in idx]
    Ls = max(len(x) for x in srcs); Lt = max(len(y) for y in tgts)
    src_ids = torch.zeros(B, Ls, dtype=torch.long)
    src_lens = torch.tensor([len(x) for x in srcs], dtype=torch.long)
    tgt_ids = torch.zeros(B, Lt, dtype=torch.long)
    for j in range(B):
        src_ids[j, :len(srcs[j])] = srcs[j]
        tgt_ids[j, :len(tgts[j])] = tgts[j]
    return src_ids.to(device), src_lens.to(device), tgt_ids.to(device)

def loss_fn(model, src_ids, src_lens, tgt, amp=False):
    dev = src_ids.device
    tgt_in = torch.cat([torch.full((tgt.shape[0], 1), D.OUT_BOS, dtype=torch.long, device=dev), tgt[:, :-1]], dim=1)
    src_map = model.copy_map[src_ids] if hasattr(model, 'copy_map') else None
    if amp and dev.type == 'cuda':
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(src_ids, src_lens, tgt_in, src_map=src_map)
    else:
        logits = model(src_ids, src_lens, tgt_in, src_map=src_map)
    logits = logits.float()
    loss = F.cross_entropy(logits.reshape(-1, D.OUT_VOCAB), tgt.reshape(-1), ignore_index=D.OUT_PAD)
    with torch.no_grad():
        pred = logits.argmax(-1); m = tgt != D.OUT_PAD
        tok_acc = (pred[m] == tgt[m]).float().mean().item()
    return loss, tok_acc

def encode_eval(exs, max_len=256):
    srcs = [torch.tensor(D.encode_prompt(ex['prompt'], max_len), dtype=torch.long) for ex in exs]
    B = len(srcs); L = max(len(x) for x in srcs)
    src_ids = torch.zeros(B, L, dtype=torch.long); src_lens = torch.tensor([len(x) for x in srcs], dtype=torch.long)
    for j, x in enumerate(srcs): src_ids[j, :len(x)] = x
    return src_ids, src_lens

@torch.no_grad()
def eval_examples(model, exs, device, batch=256, limit=None):
    model.eval()
    if limit is not None: exs = exs[:limit]
    correct = 0; tok_ok = 0; tok_tot = 0; by = {}; fam_ok = {}; fam_n = {}
    for i in range(0, len(exs), batch):
        chunk = exs[i:i + batch]
        src_ids, src_lens = encode_eval(chunk)
        src_ids = src_ids.to(device); src_lens = src_lens.to(device)
        hist = model.generate(src_ids, src_lens)
        for ex, h in zip(chunk, hist):
            parsed = D.decode_route_tokens(h)
            gt_toks = D.route_to_tokens(ex['route'])
            ok = (parsed == ex['route']); correct += int(ok)
            L = min(len(h), len(gt_toks))
            tok_ok += sum(1 for a, b in zip(h[:L], gt_toks[:L]) if a == b)
            tok_tot += max(len(gt_toks), len(h))
            fam = ex['family']; fam_n[fam] = fam_n.get(fam, 0) + 1; fam_ok[fam] = fam_ok.get(fam, 0) + int(ok)
            by_task = ex['route']['task']; by.setdefault(by_task, [0, 0]); by[by_task][0] += int(ok); by[by_task][1] += 1
    model.train()
    return {'n': len(exs), 'exact': correct / len(exs), 'tok_acc': tok_ok / max(1, tok_tot),
            'by_family': {k: {'n': fam_n[k], 'exact': fam_ok[k] / fam_n[k]} for k in fam_n},
            'by_task': {k: {'n': v[1], 'exact': v[0] / v[1]} for k, v in by.items()}}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default='data')
    ap.add_argument('--eval_dir', default='data')
    ap.add_argument('--seed', type=int, default=20261219)
    ap.add_argument('--steps', type=int, default=4096)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--lr', type=float, default=1.5e-3)
    ap.add_argument('--warmup', type=int, default=200)
    ap.add_argument('--min_lr_frac', type=float, default=0.03)
    ap.add_argument('--weight_decay', type=float, default=0.01)
    ap.add_argument('--d', type=int, default=128)
    ap.add_argument('--enc_layers', type=int, default=2)
    ap.add_argument('--dec_layers', type=int, default=2)
    ap.add_argument('--nhead', type=int, default=4)
    ap.add_argument('--ffn', type=int, default=256)
    ap.add_argument('--dropout', type=float, default=0.05)
    ap.add_argument('--amp', action='store_true')
    ap.add_argument('--count_frac', type=float, default=0.30, help='family-balanced batches: fraction count_char; rest register/arith')
    ap.add_argument('--k_curriculum_steps', type=int, default=1200)
    ap.add_argument('--k_short_max', type=int, default=8)
    ap.add_argument('--eval_every', type=int, default=1024)
    ap.add_argument('--eval_n', type=int, default=192)
    ap.add_argument('--save_every', type=int, default=512, help='save snapshot results/<name>_stepXXXX.pt at each eval')
    ap.add_argument('--log_every', type=int, default=128)
    ap.add_argument('--out', default='results/h5r_v2_d128_seed20261219.pt')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    dev = torch.device(args.device if (torch.cuda.is_available() or args.device == 'cpu') else 'cpu')
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    inp, inp_off, tgt, tgt_off, N, hashes = load_train_data(args.data_dir)
    first_tok = tgt[tgt_off[:-1]].numpy()
    tgt_lens = (tgt_off[1:] - tgt_off[:-1]).numpy()
    count_idx = np.where(first_tok == D.OUT_T_COUNT)[0]
    reg_idx = np.where(first_tok == D.OUT_T_REG)[0]
    reg_k = (tgt_lens[reg_idx] - 11) // 3
    reg_short = reg_idx[reg_k <= args.k_short_max]; reg_long = reg_idx[reg_k > args.k_short_max]
    print(f'loaded N={N} routes count={len(count_idx)} regfam={len(reg_idx)} (K<={args.k_short_max}: {len(reg_short)}, K>{args.k_short_max}: {len(reg_long)}) inp_tokens={len(inp)} tgt_tokens={len(tgt)} dev={dev}', flush=True)
    model = H5RSeq2Seq(D.SRC_VOCAB, d=args.d, enc_layers=args.enc_layers, dec_layers=args.dec_layers,
                       nhead=args.nhead, ffn=args.ffn, dropout=args.dropout).to(dev)
    nparams = sum(p.numel() for p in model.parameters())
    print(f'H5-R v2 params={nparams} seed={args.seed} config={model.config()}', flush=True)
    eval_data = {}
    for split in ['seen', 'test_templates', 'test_paraphrase', 'test_novel_phrasing', 'test_distractor', 'test_unseen_words', 'test_long_text', 'test_arith_expr']:
        p = os.path.join(args.eval_dir, f'eval_{split}.json')
        if os.path.exists(p):
            with open(p) as f: eval_data[split] = json.load(f)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=args.weight_decay)
    def lr_at(step):
        if step <= args.warmup: return args.lr * step / max(1, args.warmup)
        p = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
        return args.lr * (args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * p)))
    rng = np.random.default_rng(args.seed + 17)
    def sample_idx(step):
        n_count = int(round(args.batch * args.count_frac)); n_reg = args.batch - n_count
        ci = rng.choice(count_idx, size=n_count, replace=True)
        if step <= args.k_curriculum_steps and len(reg_short) > 0:
            if rng.random() < 0.85: ri = rng.choice(reg_short, size=n_reg, replace=True)
            else: ri = rng.choice(reg_idx, size=n_reg, replace=True)
        else:
            ri = rng.choice(reg_idx, size=n_reg, replace=True)
        idx = np.concatenate([ci, ri]); rng.shuffle(idx); return idx
    t0 = time.time(); hist = []; running_loss = 0.0; running_acc = 0.0; run_n = 0
    for step in range(1, args.steps + 1):
        for g in opt.param_groups: g['lr'] = lr_at(step)
        idx = sample_idx(step)
        src_ids, src_lens, tgt_ids = make_batch(idx, inp, inp_off, tgt, tgt_off, dev)
        loss, tok_acc = loss_fn(model, src_ids, src_lens, tgt_ids, amp=args.amp)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running_loss += loss.item(); running_acc += tok_acc; run_n += 1
        if step % args.log_every == 0 or step == 1 or step == args.steps:
            print(f'step {step}/{args.steps} lr {lr_at(step):.2e} loss {running_loss/run_n:.4f} tok_acc {running_acc/run_n:.4f} elapsed {time.time()-t0:.1f}s', flush=True)
            running_loss = 0.0; running_acc = 0.0; run_n = 0
        if (step % args.eval_every == 0 or step == args.steps) and eval_data:
            ev = {}
            for split, exs in eval_data.items():
                ev[split] = eval_examples(model, exs, dev, limit=args.eval_n)
            rec = {'step': step, 'eval': ev, 'elapsed_s': time.time() - t0}
            hist.append(rec)
            if args.save_every > 0 and step % args.save_every == 0 and step != args.steps:
                snap = args.out.replace('.pt', f'_step{step}.pt')
                torch.save({'state_dict': model.state_dict(), 'config': model.config(), 'seed': args.seed,
                            'steps': step, 'src_vocab': D.SRC_VOCAB, 'itos': D.ITOS, 'mode': 'h5r_v2_pg',
                            'snapshot_of': args.out, 'args': vars(args)}, snap)
                print('SAVED', snap, flush=True)
            print('EVAL', json.dumps({k: {'exact': round(v['exact'], 4), 'by_family': {f: round(x['exact'], 4) for f, x in v['by_family'].items()}} for k, v in ev.items()}), flush=True)
    final = {}
    if eval_data:
        for split, exs in eval_data.items(): final[split] = eval_examples(model, exs, dev, limit=args.eval_n)
    ckpt = {'state_dict': model.state_dict(), 'config': model.config(), 'seed': args.seed, 'steps': args.steps,
            'batch': args.batch, 'lr': args.lr, 'params': nparams, 'mode': 'h5r_v2_pg', 'src_vocab': D.SRC_VOCAB,
            'itos': D.ITOS, 'final_eval': final, 'history': hist, 'elapsed_s': time.time() - t0,
            'data_dir': args.data_dir, 'n_train_routes': int(N), 'args': vars(args)}
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    torch.save(ckpt, args.out)
    res = {'mode': 'h5r_v2_pg', 'seed': args.seed, 'params': nparams, 'config': model.config(), 'steps': args.steps,
           'batch': args.batch, 'lr': args.lr, 'n_train_routes': int(N), 'elapsed_s': time.time() - t0,
           'final_eval': final, 'history': hist, 'out': args.out, 'args': vars(args)}
    with open(args.out.replace('.pt', '.json'), 'w') as f: json.dump(res, f, indent=1)
    print('DONE', json.dumps({k: res[k] for k in ('mode', 'seed', 'params', 'steps', 'n_train_routes', 'elapsed_s')}), flush=True)

if __name__ == '__main__':
    main()