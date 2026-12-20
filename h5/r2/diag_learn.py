#!/usr/bin/env python3
import time, numpy as np, torch, torch.nn.functional as F, random
import data_gen_v2 as D
from h5r_v2_core import H5RSeq2Seq
from train_h5r_v2 import load_train_data, make_batch, loss_fn, eval_examples

dev = torch.device('cuda')
inp, inp_off, tgt, tgt_off, N, hashes = load_train_data('data')
first_tok = np.array([int(tgt[int(tgt_off[i])]) for i in range(N)])
idx_count = np.where(first_tok == D.OUT_T_COUNT)[0]
idx_reg = np.where(first_tok == D.OUT_T_REG)[0]
print('N', N, 'count', len(idx_count), 'reg-family', len(idx_reg), flush=True)

def run(name, pool, steps, lr=1e-3, batch=256, fixed=False, eval_n=64):
    torch.manual_seed(1); np.random.seed(1); random.seed(1)
    model = H5RSeq2Seq(D.SRC_VOCAB, d=128, enc_layers=2, dec_layers=2, nhead=4, ffn=256, dropout=0.1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.01)
    rng = np.random.default_rng(0)
    fixed_idx = rng.choice(pool, size=batch, replace=False) if fixed else None
    t0 = time.time()
    for step in range(1, steps + 1):
        cur_lr = lr * min(1.0, step / 100.0)
        for g in opt.param_groups: g['lr'] = cur_lr
        idx = fixed_idx if fixed else rng.choice(pool, size=batch, replace=False)
        src_ids, src_lens, tgt_ids = make_batch(idx, inp, inp_off, tgt, tgt_off, dev)
        loss, tok_acc = loss_fn(model, src_ids, src_lens, tgt_ids)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step in (1, 25, 50, 100, 200, 300, 400, 600, steps):
            print(f'[{name}] step {step} loss {loss.item():.4f} tok_acc {tok_acc:.4f} elapsed {time.time()-t0:.1f}s', flush=True)
    # eval on 64 random held-out-like examples from pool (seen templates for family pools), plus eval json if available
    exs = []
    import json, os
    for sp in ['seen']:
        p = f'data/eval_{sp}.json'
        if os.path.exists(p):
            with open(p) as f: allx = json.load(f)
            if name == 'count': exs = [x for x in allx if x['family'] == 'count_char'][:eval_n]
            elif name == 'register': exs = [x for x in allx if x['family'] == 'register'][:eval_n]
            elif name == 'arith': exs = [x for x in allx if x['family'] == 'arith'][:eval_n]
            else: exs = allx[:eval_n]
            break
    if exs:
        ev = eval_examples(model, exs, dev, batch=64)
        print(f'[{name}] EVAL', {k: ev[k] for k in ('n', 'exact', 'tok_acc')}, flush=True)
    return model

# 1) overfit a fixed batch of mixed examples
pool_all = np.arange(N)
run('overfit_fixed256', np.arange(N), 120, fixed=True, batch=256, eval_n=64)
run('count_only', idx_count, 300, eval_n=64)
run('register_only', idx_reg, 300, eval_n=64)
# arith subset: register family with init zeros all and first program op set reg0: approximate first 60000 reg examples
run('arith_only', idx_reg[::10], 200, eval_n=64)