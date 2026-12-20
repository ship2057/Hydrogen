#!/usr/bin/env python3
"""Transformer baselines for H5-S v2 tasks (one-shot encoder, attention; ~0.5M params, new weights)."""
import argparse, json, math, time
import torch, torch.nn as nn, torch.nn.functional as F
import h5s_v2_core as C

class TFChar(nn.Module):
    def __init__(self, d=128, layers=3, heads=4, ffn=384, dropout=0.0):
        super().__init__()
        self.char_emb = nn.Embedding(C.VOCAB, d); self.target_emb = nn.Embedding(C.VOCAB, d)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02); self.pos = nn.Embedding(C.MAXT + 2, d)
        enc = nn.TransformerEncoderLayer(d_model=d, nhead=heads, dim_feedforward=ffn, dropout=dropout, activation='gelu', batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d); self.head = nn.Linear(d, C.CNT_N)
    def forward(self, chars, target, lengths):
        B, T = chars.shape
        x = self.char_emb(chars) + self.target_emb(target)[:, None, :] + self.pos.weight[1:T + 1][None]
        cls = self.cls.expand(B, 1, -1) + self.pos.weight[0]
        x = torch.cat([cls, x], dim=1)
        pad = torch.arange(T, device=chars.device)[None, :] >= lengths[:, None]
        mask = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=chars.device), pad], dim=1)
        x = self.enc(x, src_key_padding_mask=mask)
        return self.head(self.norm(x[:, 0]))

class TFReg(nn.Module):
    def __init__(self, d=128, layers=3, heads=4, ffn=384, dropout=0.0):
        super().__init__()
        self.reg_emb = nn.Embedding(C.V, d); self.init_pos = nn.Embedding(C.R_REGS, d)
        self.op_emb = nn.Embedding(len(C.OPS), d); self.tgt_emb = nn.Embedding(C.R_REGS, d); self.arg_emb = nn.Embedding(C.V, d)
        self.ins_pos = nn.Embedding(16, d)
        enc = nn.TransformerEncoderLayer(d_model=d, nhead=heads, dim_feedforward=ffn, dropout=dropout, activation='gelu', batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d); self.head = nn.Linear(d, C.V)
    def forward(self, init, prog, K):
        B, T, _ = prog.shape
        r = self.reg_emb(init) + self.init_pos.weight[None]
        ins = (self.op_emb(prog[..., 0]) + self.tgt_emb(prog[..., 1]) + self.arg_emb(prog[..., 2]) + self.ins_pos.weight[:T][None])
        x = torch.cat([r, ins], dim=1)
        pad = torch.arange(T, device=prog.device)[None, :] >= K[:, None]
        mask = torch.cat([torch.zeros(B, C.R_REGS, dtype=torch.bool, device=prog.device), pad], dim=1)
        x = self.enc(x, src_key_padding_mask=mask)
        return self.head(self.norm(x[:, :C.R_REGS]))

class TFIR(nn.Module):
    def __init__(self, d=128, layers=3, heads=4, ffn=384, dropout=0.0):
        super().__init__()
        self.op_emb = nn.Embedding(len(C.IR_OPS), d); self.arg_emb = nn.Embedding(C.V, d); self.pos = nn.Embedding(17, d)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model=d, nhead=heads, dim_feedforward=ffn, dropout=dropout, activation='gelu', batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d); self.head = nn.Linear(d, C.V)
    def forward(self, ops, args, K):
        B, T = ops.shape
        x = self.op_emb(ops) + self.arg_emb(args) + self.pos.weight[1:T + 1][None]
        cls = self.cls.expand(B, 1, -1) + self.pos.weight[0]
        x = torch.cat([cls, x], dim=1)
        pad = torch.arange(T, device=ops.device)[None, :] >= K[:, None]
        mask = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=ops.device), pad], dim=1)
        x = self.enc(x, src_key_padding_mask=mask)
        return self.head(self.norm(x[:, 0]))

def lr_at(step, total, base, warmup):
    if step < warmup: return base * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p))))

def run(args):
    torch.manual_seed(args.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    task = args.task
    m = {'char': TFChar, 'reg': TFReg, 'ir': TFIR}[task](d=args.d, layers=args.layers, heads=args.heads, ffn=args.ffn).to(dev); m.train()
    params = sum(p.numel() for p in m.parameters())
    print(f'TF baseline task={task} params={params} dev={dev}', flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.95))
    gen = torch.Generator(device=dev); gen.manual_seed(args.seed + 1)
    if task == 'char':
        ranges = [(4, 8), (4, 12), (4, 16), (4, 20)]; steps = [args.steps // 4] * 4
    elif task == 'reg':
        ranges = [(1, 6), (1, 10), (1, 14), (1, 16)]; steps = [args.steps // 4] * 4
    else:
        ranges = [(4, 8), (4, 12), (4, 16), (4, 16)]; steps = [args.steps // 4] * 4
    total = sum(steps); step = 0; t0 = time.time(); traj = 0
    for ri, (rg, ns) in enumerate(zip(ranges, steps)):
        for _ in range(ns):
            lr = lr_at(step, total, args.lr, args.warmup)
            for pg in opt.param_groups: pg['lr'] = lr
            if task == 'char':
                b = C.sample_char(args.batch, rg[0], rg[1], dev, gen); y = b['y']
            elif task == 'reg':
                b = C.sample_reg(args.batch, rg[0], rg[1], dev, gen); y = b['y']
            else:
                b = C.sample_ir(args.batch, rg[0], rg[1], dev, gen); y = b['stack'][:, 0]
            traj += args.batch
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                if task == 'char': logits = m(b['chars'], b['target'], b['L'])
                elif task == 'reg': logits = m(b['init'], b['prog'], b['K'])
                else: logits = m(b['ops'], b['args'], b['K'])
            loss = F.cross_entropy(logits.float().reshape(-1, C.CNT_N if task == 'char' else C.V), y.reshape(-1))
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); step += 1
            if step % args.log_every == 0:
                print(f'step {step}/{total} r{ri} loss {loss.item():.4f} elapsed {time.time()-t0:.0f}s', flush=True)
        m.eval(); ev = quick_eval_tf(m, task, dev, 512, args.seed + 7); m.train()
        print(f'[round {ri}] {json.dumps(ev)} elapsed {time.time()-t0:.0f}s', flush=True)
    m.eval(); res = eval_tf(m, task, dev, args.eval_n, args.eval_seed)
    res.update({'task': task, 'seed': args.seed, 'params': params, 'steps': step, 'traj': traj, 'elapsed_s': time.time() - t0,
                'arch': f'TransformerEncoder layers={args.layers} d={args.d} heads={args.heads} ffn={args.ffn} one-shot attention (no KV cache)'})
    torch.save({'state_dict': m.state_dict(), 'config': {'d': args.d, 'layers': args.layers, 'heads': args.heads, 'ffn': args.ffn}, 'meta': res}, args.out)
    json.dump(res, open(args.out.replace('.pt', '.json'), 'w'), indent=1)
    print('RESULT', json.dumps({k: v for k, v in res.items() if k not in ('char', 'reg', 'ir')})[:600], flush=True)

@torch.no_grad()
def quick_eval_tf(m, task, dev, n, gseed):
    g = torch.Generator(device=dev).manual_seed(gseed)
    if task == 'char':
        c = C.sample_char(n, 4, 20, dev, g); return {'char_in_dist': float((m(c['chars'], c['target'], c['L']).argmax(-1) == c['y']).float().mean().item())}
    if task == 'reg':
        rb = C.sample_reg(n, 8, 8, dev, g, fixed_K=8); return {'reg_K8': float((m(rb['init'], rb['prog'], rb['K']).argmax(-1) == rb['y']).all(-1).float().mean().item())}
    qb = C.sample_ir(n, 8, 8, dev, g, fixed_K=8); return {'ir_K8': float((m(qb['ops'], qb['args'], qb['K']).argmax(-1) == qb['stack'][:, 0]).float().mean().item())}

@torch.no_grad()
def eval_tf(m, task, dev, n, eval_seed):
    out = {}
    if task == 'char':
        g = torch.Generator(device=dev).manual_seed(eval_seed + 101); c = C.sample_char(n, 4, 20, dev, g)
        out['in_dist_len4_20'] = float((m(c['chars'], c['target'], c['L']).argmax(-1) == c['y']).float().mean().item())
        for name, lo, hi in [('len21_24', 21, 24), ('len25_28', 25, 28), ('len29_32', 29, 32)]:
            g = torch.Generator(device=dev).manual_seed(eval_seed + 102 + lo); fl = torch.randint(lo, hi + 1, (n,), device=dev, generator=g)
            c2 = C.sample_char(n, lo, hi, dev, g, fixed_lengths=fl); out[name] = float((m(c2['chars'], c2['target'], c2['L']).argmax(-1) == c2['y']).float().mean().item())
        g = torch.Generator(device=dev).manual_seed(eval_seed + 110); fl = torch.randint(21, 33, (n,), device=dev, generator=g)
        c3 = C.sample_char(n, 21, 32, dev, g, fixed_lengths=fl); out['len_gen_21_32'] = float((m(c3['chars'], c3['target'], c3['L']).argmax(-1) == c3['y']).float().mean().item())
        out['per_len_21_32'] = {}
        for L in range(21, 33):
            g = torch.Generator(device=dev).manual_seed(eval_seed + 200 + L); cL = C.sample_char(max(256, n // 4), L, L, dev, g, fixed_lengths=torch.full((max(256, n // 4),), L, dtype=torch.long))
            out['per_len_21_32'][str(L)] = float((m(cL['chars'], cL['target'], cL['L']).argmax(-1) == cL['y']).float().mean().item())
    elif task == 'reg':
        for K in range(1, 17):
            g = torch.Generator(device=dev).manual_seed(eval_seed + 300 + K); rb = C.sample_reg(1024, K, K, dev, g, fixed_K=K)
            pred = m(rb['init'], rb['prog'], rb['K']).argmax(-1)
            out[f'K{K}'] = {'exact_all8': float((pred == rb['y']).all(-1).float().mean().item()), 'reg0': float((pred[:, 0] == rb['y'][:, 0]).float().mean().item())}
    else:
        for K in (4, 6, 8, 10, 12, 14, 16):
            g = torch.Generator(device=dev).manual_seed(eval_seed + 500 + K); qb = C.sample_ir(1024, K, K, dev, g, fixed_K=K)
            out[f'K{K}'] = {'top': float((m(qb['ops'], qb['args'], qb['K']).argmax(-1) == qb['stack'][:, 0]).float().mean().item())}
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=['char', 'reg', 'ir'], required=True); ap.add_argument('--seed', type=int, default=20261219)
    ap.add_argument('--steps', type=int, default=8000); ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--d', type=int, default=128); ap.add_argument('--layers', type=int, default=3); ap.add_argument('--heads', type=int, default=4); ap.add_argument('--ffn', type=int, default=384)
    ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--warmup', type=int, default=300)
    ap.add_argument('--eval_n', type=int, default=2048); ap.add_argument('--eval_seed', type=int, default=20261220)
    ap.add_argument('--log_every', type=int, default=1000); ap.add_argument('--out', default='results/tf.pt')
    a = ap.parse_args(); run(a)