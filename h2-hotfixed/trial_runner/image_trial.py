#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Image-hypercube trial worker for the H2-hotfixed parallel trial runner.

Invoked by trial_runner as:  python image_trial.py --config <json> --out <dir>
Reads H2 128 data read-only (default /ship-ai/Hydrogen/h2/h1_ref/data), imports the
H2 baseline model code read-only from h2_base/hypercube_core (never modifies it),
trains/mutates a config for a short budget, writes <out>/metrics.json incrementally
for runner early-stop, and at the end runs ablations/audit and writes result.json.
Writes its checkpoint under <out>/model.pt (or <model_dir>/<trial_id>.pt if given).
"""
from __future__ import annotations
import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
DEFAULT_BASE_CORE = str(HERE.parent / 'h2_base' / 'hypercube_core')
DEFAULT_DATA_DIR = '/ship-ai/Hydrogen/h2/h1_ref/data'


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _ssim_window():
    sigma = 1.5
    z = 0.0
    for di in range(-5, 6):
        for dj in range(-5, 6):
            z += math.exp(-(di * di + dj * dj) / (2.0 * sigma * sigma))
    w = np.zeros((11, 11), dtype=np.float64)
    for di in range(-5, 6):
        for dj in range(-5, 6):
            w[di + 5, dj + 5] = math.exp(-(di * di + dj * dj) / (2.0 * sigma * sigma)) / z
    return w


_SSIM_W = _ssim_window()
_SSIM_W_T = None


def ssim_rgb(pred, target):
    global _SSIM_W_T
    if _SSIM_W_T is None:
        _SSIM_W_T = torch.tensor(_SSIM_W, dtype=torch.float32).view(1, 1, 11, 11).repeat(3, 1, 1, 1)
    x = torch.from_numpy(np.ascontiguousarray(np.asarray(pred, dtype=np.float32))).permute(2, 0, 1).unsqueeze(0)
    y = torch.from_numpy(np.ascontiguousarray(np.asarray(target, dtype=np.float32))).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        mu_x = F.conv2d(x, _SSIM_W_T, groups=3); mu_y = F.conv2d(y, _SSIM_W_T, groups=3)
        sx2 = F.conv2d(x * x, _SSIM_W_T, groups=3) - mu_x * mu_x
        sy2 = F.conv2d(y * y, _SSIM_W_T, groups=3) - mu_y * mu_y
        sxy = F.conv2d(x * y, _SSIM_W_T, groups=3) - mu_x * mu_y
        c1 = 1e-4; c2 = 9e-4
        smap = ((2.0 * mu_x * mu_y + c1) * (2.0 * sxy + c2)) / ((mu_x * mu_x + mu_y * mu_y + c1) * (sx2 + sy2 + c2))
    return float(smap.mean().item())


def metrics_u8(a_u8, b_u8):
    a = np.asarray(a_u8, dtype=np.float64) / 255.0
    b = np.asarray(b_u8, dtype=np.float64) / 255.0
    mse = float(np.mean((a - b) ** 2))
    psnr = float('inf') if mse == 0.0 else float(10.0 * math.log10(1.0 / mse))
    return mse, psnr, ssim_rgb(a.astype(np.float32), b.astype(np.float32))


def scene_layout(sc):
    if sc['mode'] == 'pair':
        return 3
    if sc.get('count', 1) == 2:
        return 4
    if sc.get('position') == 'left':
        return 1
    if sc.get('position') == 'right':
        return 2
    return 0


def load_items(data_dir, split, lang=None, even_only=False):
    data_dir = Path(data_dir)
    root = data_dir.parent
    scenes = [json.loads(l) for l in open(data_dir / f'scenes_{split}.jsonl', encoding='utf-8')]
    items = []
    for i, sc in enumerate(scenes):
        if even_only and i % 2 != 0:
            continue
        lay = scene_layout(sc)
        tgt = sc.get('targets', {}).get('128')
        if not tgt:
            tgt = f"data/images128/{split}/{sc['id']}.png"
        p_img = Path(tgt) if Path(tgt).is_absolute() else root / tgt
        for p in sc['prompts']:
            if lang and p['lang'] != lang:
                continue
            items.append({
                'scene_id': sc['id'], 'lang': p['lang'], 'layout': lay,
                'token_ids': p['token_ids'], 'token_targets': p['token_targets'],
                'img_path': str(p_img),
            })
    return items


def preload(items, size=128):
    arr = np.zeros((len(items), 3, size, size), dtype=np.uint8)
    for i, it in enumerate(items):
        im = Image.open(it['img_path']).convert('RGB')
        if im.size != (size, size):
            im = im.resize((size, size), Image.BILINEAR)
        arr[i] = np.asarray(im, dtype=np.uint8).transpose(2, 0, 1)
    return torch.from_numpy(arr)


def item_key(it):
    return f"{it['scene_id']}_{it['lang']}"


def make_eval_batch(chunk, device):
    from model_h2 import make_batch
    return make_batch([{k: it[k] for k in ('token_ids', 'token_targets', 'layout')} for it in chunk], device=str(device))


@torch.no_grad()
def eval_model(model, items, images_u8, target_u8, device, batch_size=32, ablate=None, collect_routes=False):
    model.eval()
    u8s = {}
    stats = {}
    psnrs, ssims, mses = [], [], []
    route_acc = {'q': [], 'r': [], 'e': [], 'qmask': [], 'rmask': [], 'eff_sup': []}
    ret_acc = {'n': 0, 'top1': 0, 'top2': 0}
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        batch = make_eval_batch(chunk, device)
        out = model(batch, ablate=ablate)
        imgs = out['image'].detach().clamp(0, 1).cpu()
        u8 = (imgs * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
        for i, it in enumerate(chunk):
            k = item_key(it)
            u8s[k] = u8[i]
            mse, psnr, ssim = metrics_u8(u8[i], target_u8[k])
            mses.append(mse); psnrs.append(psnr); ssims.append(ssim)
        if collect_routes and out.get('q_all') is not None:
            route_acc['q'].append(out['q_all'].detach().cpu())
            route_acc['r'].append(out['r_all'].detach().cpu())
            route_acc['e'].append(out['eff_all'].detach().cpu())
            route_acc['qmask'].append(out['qmask'].detach().cpu())
            route_acc['rmask'].append(out['rmask'].detach().cpu())
            route_acc['eff_sup'].append(out['eff_sup'].detach().cpu())
        if out['ret'] is not None:
            tidx = out['ret']['top_idx'].detach().cpu()
            for i, it in enumerate(chunk):
                slots = [int(t['slot']) for t in it['token_targets'][:8]]
                for qi, s in enumerate(slots):
                    idx = [int(tidx[i, qi, 0]), int(tidx[i, qi, 1])]
                    ret_acc['n'] += 1
                    ret_acc['top1'] += int(idx[0] == s)
                    ret_acc['top2'] += int(s in idx)
    stats['psnr'] = float(np.mean(psnrs)) if psnrs else 0.0
    stats['ssim'] = float(np.mean(ssims)) if ssims else 0.0
    stats['mse'] = float(np.mean(mses)) if mses else 0.0
    if ret_acc['n']:
        stats['ret_top1'] = ret_acc['top1'] / ret_acc['n']
        stats['ret_top2'] = ret_acc['top2'] / ret_acc['n']
    if collect_routes and route_acc['q']:
        q = torch.cat(route_acc['q'], 0)  # [N,T,n,D]
        r = torch.cat(route_acc['r'], 0)
        e = torch.cat(route_acc['e'], 0)
        qm = torch.cat(route_acc['qmask'], 0)
        rm = torch.cat(route_acc['rmask'], 0)
        es = torch.cat(route_acc['eff_sup'], 0)
        for tag, p, mask in (('q', q, qm), ('r', r, rm), ('e', e, es)):
            active = mask.sum(-1) > 1  # [N]
            if active.any():
                pa = p[active].float()  # [Na,T,n,D]
                H = -(pa * pa.clamp_min(1e-9).log()).sum(-1)  # [Na,T,n]
                top1 = pa.argmax(-1)
                D = pa.shape[-1]
                # per-sample top1 freq over T,n
                oh = F.one_hot(top1, D).float().mean(dim=(1, 2))  # [Na,D]
                stats['ent_' + tag] = float(H.mean())
                stats['maxp_' + tag] = float(pa.max(-1).values.mean())
                stats['cell_nonmajority_' + tag] = float((1.0 - oh.max(-1).values).mean())
                stats['top1_dims_' + tag] = float((oh > 0.01).sum(-1).float().mean())
                if tag == 'e':
                    freq = oh.mean(0)
                    stats['top1_freq_e'] = [round(float(x), 5) for x in freq.tolist()]
                    g = pa.mean(dim=(1, 2))  # [Na,D]
                    stats['prompt_eff_l1'] = float((g - g.mean(0)).abs().mean())
                    stats['top1_dims_used_e'] = int((freq > 0.01).sum())
    return u8s, stats


def audit(model, items, images_u8, target_u8, device, batch_size=32):
    res = {}
    base_u8, base = eval_model(model, items, images_u8, target_u8, device, batch_size, ablate=None, collect_routes=True)
    res.update(base)
    res['params'] = sum(p.numel() for p in model.parameters())
    for ab in ('permute_memory', 'sparse', 'random_routing', 'fixed_routing', 'no_exec', 'no_memory', 'no_pair', 'random_retrieval', 'broken_compress'):
        ab_u8, ab_st = eval_model(model, items, images_u8, target_u8, device, batch_size, ablate=ab)
        res[ab + '_psnr'] = ab_st['psnr']
        res[ab + '_ssim'] = ab_st['ssim']
        if ab == 'sparse':
            res['sparse_identical'] = int(sum(1 for k in base_u8 if np.array_equal(base_u8[k], ab_u8[k])))
            res['sparse_n'] = len(base_u8)
    return res


def emit(out_dir, obj):
    atomic_json(Path(out_dir) / 'metrics.json', obj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    conf = json.load(open(args.config))
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(out_dir / 'config_used.json', conf)
    trial_id = conf.get('trial_id', out_dir.name)
    family = 'image'
    mode = conf.get('mode', 'train')
    base_core = conf.get('base_core') or os.environ.get('H2_BASE_CORE') or DEFAULT_BASE_CORE
    data_dir = conf.get('data_dir') or DEFAULT_DATA_DIR
    sys.path.insert(0, base_core)
    from model_h2 import H2Model, default_config, make_batch
    from train_h2 import compute_losses, run_val  # noqa: F401 (run_val unused)

    dev_name = conf.get('device', 'cuda')
    if dev_name == 'cuda' and not torch.cuda.is_available():
        dev_name = 'cpu'
    device = torch.device(dev_name)
    threads = int(conf.get('threads', 4))
    torch.set_num_threads(threads)
    seed = int(conf.get('seed', 20261219))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)

    # ---- data: eval set = 150 zh even test scenes; targets are the real 128 images
    eval_items = load_items(data_dir, 'test', lang='zh', even_only=True)[:150]
    eval_imgs = preload(eval_items)
    target_u8 = {item_key(it): eval_imgs[i].numpy().transpose(1, 2, 0).copy() for i, it in enumerate(eval_items)}

    t0 = time.time()

    # ---- baseline evaluation mode (read-only checkpoint from h2_base)
    if mode == 'baseline_eval':
        ck = torch.load(conf['ckpt'], map_location='cpu', weights_only=False)
        model = H2Model(ck['cfg'], len(ck['vocab']['tokens']))
        model.load_state_dict(ck['state_dict'])
        model.to(device).eval()
        res = audit(model, eval_items, eval_imgs, target_u8, device, batch_size=int(conf.get('batch', 32)))
        res.update({'trial_id': trial_id, 'family': family, 'mode': 'baseline_eval', 'step': 0, 'done': True,
                    'primary_metric': res['psnr'], 'higher_is_better': True, 'elapsed_s': round(time.time() - t0, 2),
                    'ckpt': conf['ckpt'], 'T': model.T, 'variant': model.cfg.get('variant', 'full')})
        atomic_json(out_dir / 'result.json', res)
        emit(out_dir, res)
        print('[image_trial] baseline', json.dumps({k: res[k] for k in ('psnr', 'ssim', 'permute_memory_psnr', 'sparse_psnr')}), flush=True)
        return

    # ---- training mode
    variant = conf.get('variant', 'full')
    assert variant in ('full', 'no_comp', 'no_mem'), variant
    cfg = default_config(128, variant)
    for k in ('T', 'route_tau', 'route_ent_floor', 'route_ent_ceil', 'route_ent_lambda', 'route_lb_lambda',
              'route_cell_lambda', 'mem_addr_key_scale', 'mem_addr_val_scale', 'mem_addr_seed',
              'mem_perm_seed', 'route_seed'):
        if k in conf:
            v = conf[k]
            if k in ('T', 'route_ent_floor', 'route_ent_ceil', 'route_tau', 'mem_addr_key_scale', 'mem_addr_val_scale', 'route_ent_lambda', 'route_lb_lambda', 'route_cell_lambda'):
                v = float(v) if k not in ('T',) else int(v)
            cfg[k] = v
    cfg['seed'] = seed
    # keep ceil >= floor
    if cfg['route_ent_ceil'] < cfg['route_ent_floor']:
        cfg['route_ent_ceil'] = cfg['route_ent_floor']
    vocab = json.load(open(Path(data_dir) / 'vocab.json', encoding='utf-8'))
    V = len(vocab['tokens'])
    model = H2Model(cfg, V).to(device)
    nparams = sum(p.numel() for p in model.parameters())

    train_items_all = load_items(data_dir, 'train')
    max_items = int(conf.get('max_train_items', 6000) or 0)
    if max_items and len(train_items_all) > max_items:
        rng = random.Random(1234)
        idx = sorted(rng.sample(range(len(train_items_all)), max_items))
        train_items = [train_items_all[i] for i in idx]
    else:
        train_items = train_items_all
    train_imgs = preload(train_items)

    steps = int(conf.get('steps', 400))
    batch_size = int(conf.get('batch', 32))
    lr = float(conf.get('lr', 1e-3)); min_lr = float(conf.get('min_lr', 5e-5))
    warmup = int(conf.get('warmup', max(20, steps // 8)))
    wd = float(conf.get('weight_decay', 0.01))
    eval_every = int(conf.get('eval_every', 100))
    lambdas = {'l1': 0.2, 'ret': 0.2, 'pair': 0.2, 'layout': 0.2,
               'route_ent': float(conf.get('route_ent_lambda', cfg['route_ent_lambda'])),
               'route_lb': float(conf.get('route_lb_lambda', cfg['route_lb_lambda'])),
               'route_cell': float(conf.get('route_cell_lambda', cfg['route_cell_lambda']))}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.999))

    def lr_at(step):
        if step < warmup:
            return lr * (step + 1) / max(1, warmup)
        t = (step - warmup) / max(1, steps - warmup)
        return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * min(1.0, t)))

    def train_batch(samples):
        tok = torch.zeros(len(samples), 16, dtype=torch.long)
        cpos = torch.zeros(len(samples), 8, dtype=torch.long)
        cmask = torch.zeros(len(samples), 8, dtype=torch.bool)
        qkind = torch.full((len(samples), 8), -1, dtype=torch.long)
        tslot = torch.full((len(samples), 8), -1, dtype=torch.long)
        tobj = torch.full((len(samples), 8), -1, dtype=torch.long)
        tbg = torch.full((len(samples), 8), -1, dtype=torch.long)
        imgs = []
        layouts = []
        for b, s in enumerate(samples):
            ids = s['token_ids'][:16]
            tok[b, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            for qi, t in enumerate(s['token_targets'][:8]):
                cpos[b, qi] = t['index']; cmask[b, qi] = True
                qkind[b, qi] = 0 if t['kind'] == 'shape' else 1
                tslot[b, qi] = t['slot']
                if t['kind'] == 'shape':
                    tobj[b, qi] = t['obj_slot']; tbg[b, qi] = -1
                else:
                    if t['role'] == 'bgcolor':
                        tobj[b, qi] = -1; tbg[b, qi] = 1
                    else:
                        tobj[b, qi] = t['obj_slot']; tbg[b, qi] = 0
            imgs.append(s['image'])
            layouts.append(int(s.get('layout', 0)))
        batch = {'token_ids': tok, 'content_pos': cpos, 'content_mask': cmask, 'query_kind': qkind,
                 'target_slot': tslot, 'target_obj': tobj, 'target_is_bg': tbg,
                 'layout': torch.tensor(layouts, dtype=torch.long),
                 'images': torch.stack(imgs, 0)}
        batch = {k: v.to(device) for k, v in batch.items()}
        batch['images'] = batch['images'].float()
        return batch

    def run_eval(step, done=False):
        u8s, st = eval_model(model, eval_items, eval_imgs, target_u8, device, batch_size=batch_size)
        obj = {'trial_id': trial_id, 'family': family, 'mode': 'train', 'step': step, 'done': done,
               'primary_metric': st['psnr'], 'higher_is_better': True,
               'psnr': st['psnr'], 'ssim': st['ssim'], 'mse': st['mse'], 'params': nparams,
               'elapsed_s': round(time.time() - t0, 2),
               'ms_per_step': round(1000.0 * (time.time() - t0) / max(1, step), 2) if step else 0.0,
               'T': cfg['T'], 'variant': variant}
        if 'ret_top1' in st:
            obj['ret_top1'] = st['ret_top1']; obj['ret_top2'] = st['ret_top2']
        emit(out_dir, obj)
        return obj

    model.train()
    step = 0
    best_psnr = -1e9
    best_step = 0
    best_state = None
    run_eval(0)
    order = list(range(len(train_items)))
    ptr = 0
    t_train0 = time.time()
    while step < steps:
        if ptr >= len(order):
            random.shuffle(order); ptr = 0
        idx = order[ptr:ptr + batch_size]
        ptr += batch_size
        if len(idx) < batch_size:
            random.shuffle(order); ptr = 0
            idx = order[ptr:ptr + batch_size]; ptr += batch_size
        samples = []
        for j in idx:
            it = train_items[j]
            samples.append({'token_ids': it['token_ids'], 'token_targets': it['token_targets'],
                            'layout': it['layout'], 'image': train_imgs[j].float() / 255.0})
        for g in opt.param_groups:
            g['lr'] = lr_at(step)
        batch = train_batch(samples)
        out = model(batch)
        L, st = compute_losses(model, out, batch, lambdas)
        opt.zero_grad(set_to_none=True)
        L.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % eval_every == 0 or step == steps:
            model.eval()
            obj = run_eval(step)
            if obj['psnr'] > best_psnr:
                best_psnr = obj['psnr']; best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.train()
    train_elapsed = time.time() - t_train0
    # choose best (last eval may be best); ensure state
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    audit2 = audit(model, eval_items, eval_imgs, target_u8, device, batch_size=batch_size)
    model_dir = conf.get('model_dir') or os.environ.get('H2_TRIAL_MODEL_DIR') or ''
    ckpt_path = ''
    if model_dir:
        Path(model_dir).mkdir(parents=True, exist_ok=True)
        ckpt_path = str(Path(model_dir) / f'image_{trial_id}.pt')
        torch.save({'trial_id': trial_id, 'cfg': cfg, 'vocab': vocab, 'state_dict': best_state,
                    'step': best_step, 'metrics': audit2, 'config': conf}, ckpt_path)
    result = {'trial_id': trial_id, 'family': family, 'mode': 'train', 'done': True,
              'primary_metric': audit2['psnr'], 'higher_is_better': True,
              'best_step': best_step, 'steps': steps, 'params': nparams, 'T': cfg['T'], 'variant': variant,
              'train_elapsed_s': round(train_elapsed, 2), 'elapsed_s': round(time.time() - t0, 2),
              'ms_per_step': round(1000.0 * train_elapsed / max(1, steps), 2),
              'ckpt_path': ckpt_path, 'n_train_items': len(train_items),
              'eval_set': '150 zh even test scenes (real 128 targets, uint8-quantized PSNR/SSIM)'}
    result.update(audit2)
    atomic_json(out_dir / 'result.json', result)
    emit(out_dir, result)
    print(f'[image_trial] {trial_id} done step={best_step} psnr={result["psnr"]:.3f} ssim={result["ssim"]:.4f} '
          f'permute={result["permute_memory_psnr"]:.3f} sparse={result["sparse_psnr"]:.3f} '
          f'sparse_id={result.get("sparse_identical","?")} elapsed={result["elapsed_s"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
