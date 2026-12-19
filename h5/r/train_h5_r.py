#!/usr/bin/env python3
"""Train H5-R (mode=program) or the direct-answer baseline (mode=direct)."""
import argparse, json, math, os, random, time
import torch
import torch.nn.functional as F
import data_gen as D
from h5_r_core import H5RSeq2Seq, allowed_output_mask, out_len

def make_batch(rng, template_names, split, batch, stoi):
    exs = [D.sample_example(rng, template_names, split) for _ in range(batch)]
    src = [D.encode_prompt(ex['prompt'], stoi) for ex in exs]
    src_lens = torch.tensor([len(x) for x in src], dtype=torch.long)
    L = max(len(x) for x in src)
    src_ids = torch.zeros(batch, L, dtype=torch.long)
    for i, x in enumerate(src):
        src_ids[i, :len(x)] = torch.tensor(x, dtype=torch.long)
    if mode == 'program':
        ys = [D.prog_tokens(ex['prog']) + [D.OUT_EOS] for ex in exs]
    else:
        ys = [D.final_tokens(ex['final']) + [D.OUT_EOS] for ex in exs]
    tgt = torch.tensor(ys, dtype=torch.long)
    return src_ids, src_lens, tgt, exs

def loss_fn(model, src_ids, src_lens, tgt):
    dev = src_ids.device
    tgt_in = torch.cat([torch.full((tgt.shape[0], 1), D.OUT_BOS, dtype=torch.long, device=dev), tgt[:, :-1]], dim=1)
    logits = model(src_ids, src_lens, tgt_in)  # B,T,19
    allowed = allowed_output_mask(model.mode, dev)  # T,19
    logits = logits.masked_fill(~allowed[None, :, :], -1e9)
    loss = F.cross_entropy(logits.reshape(-1, D.OUT_VOCAB), tgt.reshape(-1))
    pred = logits.argmax(-1)
    tok_acc = (pred == tgt).float().mean().item()
    return loss, tok_acc, pred

@torch.no_grad()
def quick_eval(model, stoi, eval_data, batch=256):
    model.eval()
    out = {}
    for split, exs in eval_data.items():
        correct = 0; tok_ok = 0; tok_tot = 0
        for i in range(0, len(exs), batch):
            chunk = exs[i:i + batch]
            src = [D.encode_prompt(ex['prompt'], stoi) for ex in chunk]
            src_lens = torch.tensor([len(x) for x in src], dtype=torch.long, device=dev)
            L = max(len(x) for x in src)
            src_ids = torch.zeros(len(chunk), L, dtype=torch.long, device=dev)
            for j, x in enumerate(src):
                src_ids[j, :len(x)] = torch.tensor(x, dtype=torch.long, device=dev)
            pred = model.generate(src_ids, src_lens)  # B,steps incl EOS
            if model.mode == 'program':
                pt = pred[:, :12]
                gt = torch.tensor([D.prog_tokens(ex['prog']) for ex in chunk], dtype=torch.long, device=dev)
                correct += (pt == gt).all(-1).sum().item()
                tok_ok += (pt == gt).sum().item(); tok_tot += pt.numel()
            else:
                pt = pred[:, :4]
                gt = torch.tensor([D.final_tokens(ex['final']) for ex in chunk], dtype=torch.long, device=dev)
                correct += (pt == gt).all(-1).sum().item()
                tok_ok += (pt == gt).sum().item(); tok_tot += pt.numel()
        out[split] = {'exact_acc': correct / len(exs), 'tok_acc': tok_ok / max(1, tok_tot), 'n': len(exs)}
    model.train()
    return out

def main():
    global dev, mode
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='program', choices=['program', 'direct'])
    ap.add_argument('--seed', type=int, default=20261219)
    ap.add_argument('--steps', type=int, default=6000)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--warmup', type=int, default=300)
    ap.add_argument('--min_lr_frac', type=float, default=0.05)
    ap.add_argument('--weight_decay', type=float, default=0.01)
    ap.add_argument('--d', type=int, default=128)
    ap.add_argument('--enc_layers', type=int, default=2)
    ap.add_argument('--dec_layers', type=int, default=2)
    ap.add_argument('--nhead', type=int, default=4)
    ap.add_argument('--ffn', type=int, default=256)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--eval_every', type=int, default=1000)
    ap.add_argument('--eval_n', type=int, default=256)
    ap.add_argument('--log_every', type=int, default=100)
    ap.add_argument('--out', default='results/h5_r_seed20261219.pt')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    mode = args.mode
    dev = torch.device(args.device if torch.cuda.is_available() or args.device == 'cpu' else 'cpu')
    torch.manual_seed(args.seed); random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    stoi, vocab = D.build_vocab()
    model = H5RSeq2Seq(len(vocab), d=args.d, enc_layers=args.enc_layers, dec_layers=args.dec_layers,
                       nhead=args.nhead, ffn=args.ffn, dropout=args.dropout, mode=args.mode).to(dev)
    nparams = sum(p.numel() for p in model.parameters())
    print(f'H5-R mode={args.mode} params={nparams} seed={args.seed} dev={dev} vocab={len(vocab)}', flush=True)

    # fixed held-out eval subsets (never used for training)
    eval_data = {}
    for split in ('seen', 'test_templates', 'test_paraphrase', 'test_novel_phrasing'):
        eval_data[split] = D.make_dataset(split, args.eval_n, seed=20261220)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=args.weight_decay)
    def lr_at(step):
        if step <= args.warmup:
            return args.lr * step / max(1, args.warmup)
        p = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
        return args.lr * (args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * p)))

    rng = random.Random(args.seed * 7919 + 17)
    train_names = D.TRAIN_TEMPLATES
    t0 = time.time(); hist = []
    for step in range(1, args.steps + 1):
        for g in opt.param_groups:
            g['lr'] = lr_at(step)
        src_ids, src_lens, tgt, _ = make_batch(rng, train_names, 'seen', args.batch, stoi)
        src_ids = src_ids.to(dev); src_lens = src_lens.to(dev); tgt = tgt.to(dev)
        loss, tok_acc, _ = loss_fn(model, src_ids, src_lens, tgt)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.log_every == 0 or step == 1 or step == args.steps:
            print(f'step {step}/{args.steps} lr {lr_at(step):.2e} loss {loss.item():.4f} tok_acc {tok_acc:.3f} elapsed {time.time()-t0:.1f}s', flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            ev = quick_eval(model, stoi, eval_data)
            rec = {'step': step, 'train_loss': loss.item(), 'train_tok_acc': tok_acc, 'eval': ev, 'elapsed_s': time.time() - t0}
            hist.append(rec)
            print('EVAL', json.dumps(rec), flush=True)

    final = quick_eval(model, stoi, eval_data)
    ckpt = {'state_dict': model.state_dict(), 'config': model.config(), 'seed': args.seed,
            'steps': args.steps, 'batch': args.batch, 'lr': args.lr, 'mode': args.mode,
            'params': nparams, 'vocab': vocab, 'final_eval': final, 'history': hist,
            'elapsed_s': time.time() - t0}
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    torch.save(ckpt, args.out)
    res = {'mode': args.mode, 'seed': args.seed, 'params': nparams, 'steps': args.steps,
           'batch': args.batch, 'lr': args.lr, 'elapsed_s': time.time() - t0,
           'final_eval': final, 'history': hist, 'out': args.out}
    with open(args.out.replace('.pt', '.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print('DONE', json.dumps({k: res[k] for k in ('mode', 'seed', 'params', 'steps', 'elapsed_s', 'final_eval')}), flush=True)

if __name__ == '__main__':
    main()
