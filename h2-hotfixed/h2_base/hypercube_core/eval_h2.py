#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Hydrogen H2 evaluation: PSNR/SSIM, inference ablations, routing + memory audits, pred/debug export.

Run on the remote dev host (GPU0):
  HIP_VISIBLE_DEVICES=0 python hypercube_core/eval_h2.py \
      --ckpt-full models/hypercube/h2_128_full_r1_best.pt \
      --ckpt-no-mem models/hypercube/h2_128_no_mem_best.pt \
      --ckpt-no-comp models/hypercube/h2_128_no_comp_best.pt

Outputs (all under results/hypercube/):
  preds/h2_image/<scene>_zh.png           (150 zh even scenes, full)
  preds/h2_image_<tag>/<scene>_zh.png     (150 zh even scenes, ablation/variant)
  preds/h2_full_300zh/, preds/h2_full_600all/
  debug/...                               (per-image routing/retrieval JSON)
  tables/*.csv, permutation_info.json, README.md
Mirrors the 150-zh preds to results/eval/preds/h2_image*/ for eval-agent LPIPS/CLIP.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
H2_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from model_h2 import H2Model, default_config, make_batch, N_SLOTS, N_QUERIES
from data_h2 import load_scenes, scene_layout, REF_DATA

OUT_ROOT = H2_ROOT / 'results' / 'hypercube'
EVAL_PREDS = H2_ROOT / 'results' / 'eval' / 'preds'
TABLES = OUT_ROOT / 'tables'

LAYOUT_NAMES = {0: 'center', 1: 'left', 2: 'right', 3: 'pair', 4: 'count2'}
TEACHER_LIMS = "LPIPS/CLIP done by eval-agent on eval host (UNRUN here)."


# ---------------------------------------------------------------- image metrics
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
    """11x11 Gaussian sigma=1.5 valid-conv SSIM per RGB channel (same as H1 eval_common)."""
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
    ssim = ssim_rgb(a.astype(np.float32), b.astype(np.float32))
    return mse, psnr, ssim


def load_rgb_u8(path):
    return np.asarray(Image.open(path).convert('RGB'), dtype=np.uint8)


def save_rgb_u8(arr, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


# ---------------------------------------------------------------- items
def build_items(subset):
    scenes = load_scenes('test')
    items = []
    def add(sc, p):
        tgt = sc.get('targets', {}).get('128')
        if not tgt:
            tgt = f"data/images128/test/{sc['id']}.png"
        items.append({
            'scene_id': sc['id'], 'lang': p['lang'], 'text': p['text'],
            'token_ids': p['token_ids'], 'token_targets': p['token_targets'],
            'layout': scene_layout(sc), 'mode': sc['mode'], 'image_u8_path': str(H2_ROOT / 'h1_ref' / tgt),
        })
    if subset == '150_even_zh':
        for i, sc in enumerate(scenes):
            if i % 2 == 0:
                p = [x for x in sc['prompts'] if x['lang'] == 'zh'][0]
                add(sc, p)
    elif subset == '300_zh':
        for sc in scenes:
            for p in sc['prompts']:
                if p['lang'] == 'zh':
                    add(sc, p)
    elif subset == '600_all':
        for sc in scenes:
            for p in sc['prompts']:
                add(sc, p)
    else:
        raise ValueError(subset)
    return items


def item_key(it):
    return f"{it['scene_id']}_{it['lang']}"


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = ck['cfg']
    vocab = ck['vocab']
    V = len(vocab['tokens'])
    model = H2Model(cfg, V)
    model.load_state_dict(ck['state_dict'])
    model.to(device)
    model.eval()
    return model, ck


# ---------------------------------------------------------------- prediction
def _consume(model, out, items, ablate, collect_debug):
    """Return list of u8 preds, debug list, retrieval aggregate counts."""
    imgs = out['image'].detach().clamp(0, 1).cpu()
    u8 = (imgs * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
    B = len(items)
    ret = out['ret']
    perm = model.mem_perm.cpu().tolist()
    agg = {'n_q': 0, 'top1': 0, 'top2': 0, 'payload_top1': 0, 'payload_top2': 0}
    layout_pred = out['layout'].detach().cpu().tolist()
    q_all = out.get('q_all'); r_all = out.get('r_all'); e_all = out.get('eff_all')
    qmask = out['qmask'].detach().cpu(); rmask = out['rmask'].detach().cpu(); eff_sup = out['eff_sup'].detach().cpu()
    dbg = []
    for b in range(B):
        it = items[b]
        d = {'scene': it['scene_id'], 'lang': it['lang'], 'layout_true': it['layout'],
             'mode': it['mode'], 'layout_pred': int(layout_pred[b]), 'ablate': ablate}
        tgt_slots = [int(t['slot']) for t in it['token_targets'][:N_QUERIES]]
        if ret is not None:
            tidx = ret['top_idx'][b].detach().cpu()  # [Q,2]
            tw = ret['top_w'][b].detach().cpu()
            d['top_idx'] = tidx.tolist()
            d['top_w'] = [[round(float(x), 4) for x in row] for row in tw.tolist()]
            d['mem_target_slots'] = tgt_slots
            match1, match2, pay1, pay2 = [], [], [], []
            for qi, slot in enumerate(tgt_slots):
                idx0 = int(tidx[qi, 0]); idx = [int(tidx[qi, 0]), int(tidx[qi, 1])]
                m1 = int(idx0 == slot); m2 = int(slot in idx)
                if ablate == 'permute_memory':
                    p1 = int(perm[idx0] == slot); p2 = int(any(perm[j] == slot for j in idx))
                else:
                    p1 = m1; p2 = m2
                match1.append(m1); match2.append(m2); pay1.append(p1); pay2.append(p2)
                agg['n_q'] += 1; agg['top1'] += m1; agg['top2'] += m2
                agg['payload_top1'] += p1; agg['payload_top2'] += p2
            d['mem_top1_match'] = match1; d['mem_top2_match'] = match2
            d['mem_payload_top1'] = pay1
        if collect_debug and q_all is not None:
            for tag, P, mask in (('q', q_all, qmask), ('r', r_all, rmask), ('e', e_all, eff_sup)):
                p = P[b].detach().cpu().float()  # [T,n,D]
                active = mask[b].sum().item() > 1
                if not active:
                    continue
                H = -(p * p.clamp_min(1e-9).log()).sum(-1)  # [T,n]
                top1 = p.argmax(-1)  # [T,n]
                freq = torch.bincount(top1.reshape(-1), minlength=model.D).float() / top1.numel()
                d['ent_' + tag] = round(float(H.mean()), 5)
                d['maxp_' + tag] = round(float(p.max(-1).values.mean()), 5)
                d['top1_freq_' + tag] = [round(float(x), 5) for x in freq.tolist()]
                d['cell_nonmajority_' + tag] = round(float(1.0 - freq.max()), 5)
                d['top1_dims_' + tag] = int((freq > 0.01).sum())
                d['mean_p_' + tag] = [round(float(x), 5) for x in p.mean(dim=(0, 1)).tolist()]
        if collect_debug:
            dbg.append(d)
    return [u8[i] for i in range(B)], dbg, agg


def predict(model, items, ablate=None, device='cuda', batch_size=32, collect_debug=False):
    """ablate: None or inference ablation name ('shuffled_routing' handled specially)."""
    model.eval()
    preds = {}
    dbg = []
    agg_tot = {'n_q': 0, 'top1': 0, 'top2': 0, 'payload_top1': 0, 'payload_top2': 0}
    t0 = time.time()
    with torch.no_grad():
        if ablate in ('shuffled_routing', 'cell_shuffled_routing'):
            batch = make_batch(items, device=str(device))
            out_full = model(batch)
            override = []
            for t in range(model.T):
                q = out_full['q_all'][:, t]; r = out_full['r_all'][:, t]
                if ablate == 'shuffled_routing':
                    q = q.roll(shifts=1, dims=0); r = r.roll(shifts=1, dims=0)
                else:
                    g = torch.Generator(device='cpu'); g.manual_seed(424242 + t)
                    perm = torch.randperm(model.n_cells, generator=g).to(q.device)
                    q = q[:, perm, :]; r = r[:, perm, :]
                override.append((q, r, None))
            out = model(batch, route_override=override)
            u8s, dbg, agg = _consume(model, out, items, ablate, collect_debug)
            for i in range(len(items)):
                preds[item_key(items[i])] = u8s[i]
            for k in agg_tot:
                agg_tot[k] += agg[k]
        else:
            for start in range(0, len(items), batch_size):
                chunk = items[start:start + batch_size]
                batch = make_batch(chunk, device=str(device))
                out = model(batch, ablate=ablate)
                u8s, dbg_b, agg = _consume(model, out, chunk, ablate, collect_debug)
                dbg.extend(dbg_b)
                for i in range(len(chunk)):
                    preds[item_key(chunk[i])] = u8s[i]
                for k in agg_tot:
                    agg_tot[k] += agg[k]
    return preds, dbg, agg_tot, time.time() - t0


# ---------------------------------------------------------------- routing aggregation
def _aggregate_routing(dbg_by_tag):
    """dbg_by_tag: dict tag -> list of per-sample debug dicts (for one subset)."""
    rows = []
    top1_rows = []
    per_sample_rows = []
    for tag, dbg in dbg_by_tag.items():
        if not dbg or 'ent_e' not in dbg[0]:
            continue
        def mean_of(key):
            vals = [d[key] for d in dbg if key in d]
            return (float(np.mean(vals)), float(np.std(vals))) if vals else (float('nan'), float('nan'))
        def mean_lists(key):
            ls = [d[key] for d in dbg if key in d]
            return np.mean(np.array(ls), axis=0) if ls else None
        row = {'tag': tag, 'n': len(dbg)}
        for tagk in ('q', 'r', 'e'):
            for key in ('ent_', 'maxp_', 'cell_nonmajority_', 'top1_dims_'):
                m, s = mean_of(key + tagk)
                row[key + tagk + '_mean'] = round(m, 5)
                row[key + tagk + '_std'] = round(s, 5)
        # prompt-dependence of mean effective routing
        effs = [np.array(d['mean_p_e']) for d in dbg if 'mean_p_e' in d]
        if effs:
            E = np.array(effs); g = E.mean(0)
            row['prompt_eff_l1'] = round(float(np.abs(E - g).mean()), 5)
            # top-1 frequency std across prompts (averaged over dims)
            t1 = np.array([d['top1_freq_e'] for d in dbg if 'top1_freq_e' in d])
            row['top1_prompt_std'] = round(float(t1.std(axis=0).mean()), 5)
            row['top1_dims_used_e'] = int((t1.mean(0) > 0.01).sum())
        rows.append(row)
        # top1 distributions
        fq = mean_lists('top1_freq_q'); fr = mean_lists('top1_freq_r'); fe = mean_lists('top1_freq_e')
        D = len(fe) if fe is not None else 0
        for d in range(D):
            top1_rows.append({'tag': tag, 'dim': d,
                              'q_freq': round(float(fq[d]), 5) if fq is not None else '',
                              'r_freq': round(float(fr[d]), 5) if fr is not None else '',
                              'e_freq': round(float(fe[d]), 5)})
        for d in dbg:
            ps = {'tag': tag, 'scene': d['scene'], 'lang': d['lang'], 'layout_true': d['layout_true'],
                  'layout_pred': d['layout_pred']}
            for tagk in ('q', 'r', 'e'):
                for key in ('ent_', 'maxp_', 'cell_nonmajority_', 'top1_dims_'):
                    ps[key + tagk] = d.get(key + tagk, '')
            ps['prompt_eff_l1'] = round(float(np.abs(np.array(d['mean_p_e']) - np.mean([np.array(x['mean_p_e']) for x in dbg if 'mean_p_e' in x], axis=0)).mean()), 5) if 'mean_p_e' in d else ''
            per_sample_rows.append(ps)
    return rows, top1_rows, per_sample_rows


def _write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with open(path, 'w', newline='') as f:
            f.write('')
        return
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ---------------------------------------------------------------- main
def main():
    global OUT_ROOT, EVAL_PREDS, TABLES
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt-full', default=str(H2_ROOT / 'models' / 'hypercube' / 'h2_128_full_r2_best.pt'))
    ap.add_argument('--ckpt-no-mem', default=str(H2_ROOT / 'models' / 'hypercube' / 'h2_128_no_mem_r2_best.pt'))
    ap.add_argument('--ckpt-no-comp', default=str(H2_ROOT / 'models' / 'hypercube' / 'h2_128_no_comp_r2_best.pt'))
    ap.add_argument('--skip-variants', action='store_true')
    ap.add_argument('--skip-600', action='store_true')
    ap.add_argument('--skip-eval-mirror', action='store_true')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--h1-baseline-dir', default=str(OUT_ROOT / 'baseline_h1' / 'even150_zh'))
    ap.add_argument('--h1-baseline-600-dir', default=str(OUT_ROOT / 'baseline_h1' / 'all600'))
    ap.add_argument('--only-tables-from-disk', action='store_true', help='skip model runs; recompute metrics from existing PNGs')
    ap.add_argument('--out-root', default=str(OUT_ROOT))
    args = ap.parse_args()
    OUT_ROOT = Path(args.out_root); TABLES = OUT_ROOT / 'tables'
    EVAL_PREDS = OUT_ROOT / 'eval_mirror' if str(args.out_root) != str(H2_ROOT / 'results' / 'hypercube') else H2_ROOT / 'results' / 'eval' / 'preds'
    if args.device == 'cuda' and not torch.cuda.is_available():
        print('[warn] cuda unavailable, using cpu', flush=True); args.device = 'cpu'
    dev = torch.device(args.device)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    EVAL_PREDS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    model_full, ck_full = load_model(args.ckpt_full, dev)
    print(f'[eval] full ckpt={args.ckpt_full} step={ck_full.get("step")} params={sum(p.numel() for p in model_full.parameters()):,}', flush=True)
    variants = {}
    if not args.skip_variants:
        for vt, path in (('no_mem', args.ckpt_no_mem), ('no_comp', args.ckpt_no_comp)):
            if Path(path).exists():
                m, ck = load_model(path, dev)
                variants[vt] = (m, ck)
                print(f'[eval] variant {vt} ckpt={path} step={ck.get("step")} params={sum(p.numel() for p in m.parameters()):,}', flush=True)
            else:
                print(f'[eval] variant {vt} ckpt missing: {path} (UNRUN)', flush=True)

    # ---- permutation info / mapping
    perm = model_full.mem_perm.cpu().tolist()
    inv = [0] * len(perm)
    for new_i, old_i in enumerate(perm):
        inv[old_i] = new_i
    perm_info = {
        'seed': model_full.cfg['mem_perm_seed'],
        'construction': 'SplitMix64 Fisher-Yates (same as H1 reference); new_slot i receives payload of old_slot perm[i]',
        'mapping_new_to_old_payload': perm,
        'mapping_old_payload_to_new_slot': inv,
        'addr_key_norm_mean': round(float(model_full.addr_key.norm(dim=-1).mean()), 5),
        'addr_val_norm_mean': round(float(model_full.addr_val.flatten(1).norm(dim=-1).mean()), 5),
        'note': 'Address rows (addr_key, addr_val) are fixed buffers and are NOT permuted by permute_memory.',
    }
    with open(OUT_ROOT / 'permutation_info.json', 'w') as f:
        json.dump(perm_info, f, indent=2)
    pm_rows = []
    for i in range(len(perm)):
        pm_rows.append({'new_slot': i, 'old_payload_slot': perm[i], 'old_slot_to_new': inv[i],
                        'addr_key_l2': round(float(model_full.addr_key[i].norm()), 5),
                        'addr_val_l2': round(float(model_full.addr_val[i].flatten().norm()), 5)})
    _write_csv(TABLES / 'permutation_mapping.csv', pm_rows, ['new_slot', 'old_payload_slot', 'old_slot_to_new', 'addr_key_l2', 'addr_val_l2'])

    # ---- subsets
    items150 = build_items('150_even_zh')
    items300 = build_items('300_zh')
    items600 = build_items('600_all')
    targets = {item_key(it): load_rgb_u8(it['image_u8_path']) for it in items600}
    print(f'[eval] items: 150zh={len(items150)} 300zh={len(items300)} 600all={len(items600)}', flush=True)

    INF_TAGS_150 = ['no_exec', 'no_pair', 'shuffled_pair', 'fixed_pair', 'random_retrieval', 'permute_memory',
                    'sparse', 'random_routing', 'fixed_routing', 'shuffled_routing', 'cell_shuffled_routing',
                    'uniform_routing', 'route_no_ctx', 'route_no_cell', 'no_memory', 'broken_compress']
    TAG_KIND = {'full': 'main', 'no_mem': 'trained_variant', 'no_comp': 'trained_variant'}
    for t in INF_TAGS_150:
        TAG_KIND[t] = 'inference_intervention'
    # tag order for tables: full, variants, interventions
    ORDER_150 = ['full'] + [v for v in ('no_mem', 'no_comp') if v in variants or args.skip_variants is False] + INF_TAGS_150

    def dir_tag(tag):
        return 'h2_image' if tag == 'full' else f'h2_image_{tag}'

    per_image_rows = []
    summary_rows = []
    layout_rows = []
    sparse_rows = []
    diff_rows = []
    mem_rows = []
    routing_summary_rows = []
    routing_top1_rows = []
    routing_ps_rows = []
    debug_150 = {}
    retr_150 = {}

    def evaluate_tag(tag, ablate, model, items, subset_label, save_preds_to=None, mirror_eval=False,
                     do_dbg=True, kind=None, ref_psnr=None, ref_ssim=None):
        preds, dbg, agg, dt = predict(model, items, ablate=ablate, device=str(dev), batch_size=args.batch, collect_debug=do_dbg)
        # save PNGs
        if save_preds_to is not None:
            for it in items:
                save_rgb_u8(preds[item_key(it)], save_preds_to / f'{item_key(it)}.png')
            if mirror_eval:
                for it in items:
                    save_rgb_u8(preds[item_key(it)], EVAL_PREDS / save_preds_to.name / f'{item_key(it)}.png')
        # debug json
        if do_dbg and dbg:
            ddir = OUT_ROOT / 'debug' / dir_tag(tag) if subset_label != '300_zh' else OUT_ROOT / 'debug' / f'h2_full_{subset_label}'
            ddir.mkdir(parents=True, exist_ok=True)
            for d in dbg:
                with open(ddir / f"{d['scene']}_{d['lang']}.json", 'w') as f:
                    json.dump(d, f)
        # metrics vs targets
        psnrs, ssims, mses = [], [], []
        for it in items:
            k = item_key(it)
            pred_u8 = load_rgb_u8(save_preds_to / f'{k}.png') if save_preds_to is not None else preds[k]
            mse, psnr, ssim = metrics_u8(pred_u8, targets[k])
            psnrs.append(psnr); ssims.append(ssim); mses.append(mse)
            per_image_rows.append({'tag': tag, 'kind': kind, 'subset': subset_label, 'scene': it['scene_id'],
                                   'lang': it['lang'], 'layout': it['layout'],
                                   'layout_name': LAYOUT_NAMES[it['layout']],
                                   'psnr': round(psnr, 5), 'ssim': round(ssim, 5), 'mse': round(mse, 7)})
        psnr_mean = float(np.mean(psnrs)); ssim_mean = float(np.mean(ssims))
        summary_rows.append({
            'tag': tag, 'kind': kind, 'subset': subset_label, 'n': len(items),
            'psnr_mean': round(psnr_mean, 5), 'psnr_std': round(float(np.std(psnrs)), 5),
            'ssim_mean': round(ssim_mean, 5), 'ssim_std': round(float(np.std(ssims)), 5),
            'delta_psnr_vs_full': '' if ref_psnr is None else round(psnr_mean - ref_psnr, 5),
            'delta_ssim_vs_full': '' if ref_ssim is None else round(ssim_mean - ref_ssim, 5),
        })
        # layout breakdown
        for lay in sorted(set(it['layout'] for it in items)):
            vals_p = [p for p, it in zip(psnrs, items) if it['layout'] == lay]
            vals_s = [s for s, it in zip(ssims, items) if it['layout'] == lay]
            layout_rows.append({'tag': tag, 'subset': subset_label, 'layout': lay, 'layout_name': LAYOUT_NAMES[lay],
                                'n': len(vals_p), 'psnr_mean': round(float(np.mean(vals_p)), 5),
                                'ssim_mean': round(float(np.mean(vals_s)), 5)})
        # memory retrieval aggregate
        if agg['n_q'] > 0:
            mem_rows.append({'tag': tag, 'subset': subset_label, 'n_queries': agg['n_q'],
                             'top1_slot_acc': round(agg['top1'] / agg['n_q'], 5),
                             'top2_slot_acc': round(agg['top2'] / agg['n_q'], 5),
                             'payload_top1_acc': round(agg['payload_top1'] / agg['n_q'], 5),
                             'payload_top2_acc': round(agg['payload_top2'] / agg['n_q'], 5)})
        print(f'[eval] {subset_label:12s} {tag:16s} n={len(items):3d} PSNR={psnr_mean:.3f} SSIM={ssim_mean:.4f} ({dt:.1f}s)', flush=True)
        return preds, dbg, psnr_mean, ssim_mean

    # ================= 150 zh even scenes: all tags =================
    print('[eval] ===== 150 zh even scenes =====', flush=True)
    save_dir = OUT_ROOT / 'preds' / dir_tag('full')
    _, dbg, full_psnr150, full_ssim150 = evaluate_tag('full', None, model_full, items150, '150_even_zh',
                                                      save_preds_to=save_dir, mirror_eval=True, do_dbg=True,
                                                      kind='main')
    debug_150['full'] = dbg
    full_preds150 = {item_key(it): load_rgb_u8(save_dir / f'{item_key(it)}.png') for it in items150}
    ref_p150, ref_s150 = full_psnr150, full_ssim150

    for vt, (vm, vck) in variants.items():
        evaluate_tag(vt, None, vm, items150, '150_even_zh', save_preds_to=OUT_ROOT / 'preds' / dir_tag(vt),
                     mirror_eval=True, do_dbg=True, kind='trained_variant', ref_psnr=ref_p150, ref_ssim=ref_s150)
    for tag in INF_TAGS_150:
        evaluate_tag(tag, tag, model_full, items150, '150_even_zh', save_preds_to=OUT_ROOT / 'preds' / dir_tag(tag),
                     mirror_eval=True, do_dbg=True, kind='inference_intervention', ref_psnr=ref_p150, ref_ssim=ref_s150)

    # ---- ablation vs full diffs / sparse vs full
    for tag in ['full'] + [v for v in ('no_mem', 'no_comp') if v in variants] + INF_TAGS_150:
        d = OUT_ROOT / 'preds' / dir_tag(tag)
        if not d.exists():
            continue
        eq = 0; diffs = []; flips = 0; psnrs_vs = []
        for it in items150:
            k = item_key(it)
            a = full_preds150[k]
            b = load_rgb_u8(d / f'{k}.png')
            if np.array_equal(a, b):
                eq += 1
            dif = np.abs(a.astype(np.int16) - b.astype(np.int16))
            diffs.append(float(dif.mean())); flips += int((dif > 0).any(-1).sum())
            mse, psnr, _ = metrics_u8(b, a)
            psnrs_vs.append(psnr)
        diff_rows.append({'tag': tag, 'n': len(items150), 'n_byte_identical': eq,
                          'mean_abs_u8_diff': round(float(np.mean(diffs)), 4),
                          'pixels_changed_frac': round(flips / (len(items150) * 128 * 128), 6),
                          'psnr_vs_full': round(float(np.mean(psnrs_vs)), 5) if np.isfinite(np.mean(psnrs_vs)) else 'inf'})
        if tag == 'sparse':
            for it in items150:
                k = item_key(it)
                a = full_preds150[k]; b = load_rgb_u8(d / f'{k}.png')
                dif = np.abs(a.astype(np.int16) - b.astype(np.int16))
                mse, psnr, _ = metrics_u8(b, a)
                sparse_rows.append({'scene': it['scene_id'], 'layout': it['layout'],
                                    'byte_identical': int(np.array_equal(a, b)),
                                    'mean_abs_u8_diff': round(float(dif.mean()), 4),
                                    'max_abs_u8_diff': int(dif.max()),
                                    'changed_pixels_frac': round(float((dif > 0).any(-1).mean()), 6),
                                    'psnr_sparse_vs_full': round(psnr, 5) if np.isfinite(psnr) else 'inf'})
    _write_csv(TABLES / 'sparse_vs_full.csv', sparse_rows)
    _write_csv(TABLES / 'ablation_vs_full.csv', diff_rows)
    # sparse routing-level difference (from debug_150)
    dbg_sp = debug_150.get('sparse'); 
    if dbg_sp:
        n_sp = 0; n_eff_changed = 0
        for a, b in zip(debug_150['full'], dbg_sp):
            fa = np.array(a['top1_freq_e']); fb = np.array(b['top1_freq_e'])
            if np.abs(fa - fb).max() > 1e-6:
                n_eff_changed += 1
            n_sp += 1
        print(f'[eval] sparse: samples with changed eff top1 distribution = {n_eff_changed}/{n_sp}', flush=True)

    # ================= 300 zh + 600 all: full =================
    print('[eval] ===== 300 zh =====', flush=True)
    save300 = OUT_ROOT / 'preds' / 'h2_full_300zh'
    _, dbg300, p300, s300 = evaluate_tag('full', None, model_full, items300, '300_zh',
                                         save_preds_to=save300, do_dbg=True, kind='main')
    debug_150['full_300zh'] = dbg300
    if not args.skip_600:
        print('[eval] ===== 600 all =====', flush=True)
        save600 = OUT_ROOT / 'preds' / 'h2_full_600all'
        evaluate_tag('full', None, model_full, items600, '600_all', save_preds_to=save600,
                     do_dbg=False, kind='main')

    # ================= routing tables =================
    rs150, rt150, rps150 = _aggregate_routing({k: v for k, v in debug_150.items() if k != 'full_300zh'})
    rs300, rt300, rps300 = _aggregate_routing({'full': debug_150['full_300zh']})
    for r in rs150: r['subset'] = '150_even_zh'
    for r in rs300: r['subset'] = '300_zh'
    for r in rt150: r['subset'] = '150_even_zh'
    for r in rt300: r['subset'] = '300_zh'
    for r in rps150: r['subset'] = '150_even_zh'
    for r in rps300: r['subset'] = '300_zh'
    routing_summary_rows = rs150 + rs300
    routing_top1_rows = rt150 + rt300
    routing_ps_rows = rps150 + rps300
    _write_csv(TABLES / 'routing_summary.csv', routing_summary_rows)
    _write_csv(TABLES / 'routing_top1.csv', routing_top1_rows)
    _write_csv(TABLES / 'routing_per_sample.csv', routing_ps_rows)
    _write_csv(TABLES / 'memory_retrieval.csv', mem_rows)
    _write_csv(TABLES / 'metrics_per_image.csv', per_image_rows)
    _write_csv(TABLES / 'metrics_summary.csv', summary_rows)
    _write_csv(TABLES / 'metrics_by_layout.csv', layout_rows)

    # ================= H1 baseline paired (if present) =================
    h1dir = Path(args.h1_baseline_dir)
    if h1dir.exists() and any(h1dir.glob('*_zh.png')):
        h1_psnrs, h1_ssims, h2_psnrs, h2_ssims, paired = [], [], [], [], []
        for it in items150:
            k = item_key(it)
            p = h1dir / f'{k}.png'
            if not p.exists():
                continue
            a = load_rgb_u8(p); b = full_preds150[k]; t = targets[k]
            m1, p1, s1 = metrics_u8(a, t); m2, p2, s2 = metrics_u8(b, t)
            h1_psnrs.append(p1); h1_ssims.append(s1); h2_psnrs.append(p2); h2_ssims.append(s2)
            paired.append({'scene': it['scene_id'], 'layout': it['layout'], 'layout_name': LAYOUT_NAMES[it['layout']],
                           'h1_psnr': round(p1, 5), 'h2_psnr': round(p2, 5), 'delta_psnr_h2_minus_h1': round(p2 - p1, 5),
                           'h1_ssim': round(s1, 5), 'h2_ssim': round(s2, 5), 'delta_ssim_h2_minus_h1': round(s2 - s1, 5)})
        if paired:
            _write_csv(TABLES / 'h2_vs_h1_150zh.csv', paired)
            d = np.array([r['delta_psnr_h2_minus_h1'] for r in paired]); ds = np.array([r['delta_ssim_h2_minus_h1'] for r in paired])
            hs = [{'comparison': 'H2_full_vs_H1_128_baseline', 'subset': '150_even_zh', 'n': len(paired),
                   'h1_psnr_mean': round(float(np.mean(h1_psnrs)), 5), 'h2_psnr_mean': round(float(np.mean(h2_psnrs)), 5),
                   'delta_psnr_mean': round(float(np.mean(d)), 5), 'delta_psnr_median': round(float(np.median(d)), 5),
                   'h2_psnr_wins': int((d > 1e-6).sum()), 'h2_psnr_losses': int((d < -1e-6).sum()),
                   'h1_ssim_mean': round(float(np.mean(h1_ssims)), 5), 'h2_ssim_mean': round(float(np.mean(h2_ssims)), 5),
                   'delta_ssim_mean': round(float(np.mean(ds)), 5),
                   'note': 'H1 baseline = H1-128 full preds on same 150 zh even scenes (evaluated with this script metrics).'}]
            _write_csv(TABLES / 'h2_vs_h1_summary.csv', hs)
            print('[eval] H1 baseline paired:', hs[0], flush=True)

    # ================= H1 baseline 600 (optional) =================
    h1dir600 = Path(args.h1_baseline_600_dir)
    if not args.skip_600 and h1dir600.exists() and any(h1dir600.glob('*_zh.png')):
        rows = []
        for it in items600:
            k = item_key(it)
            p = h1dir600 / f'{k}.png'
            if not p.exists():
                continue
            a = load_rgb_u8(p); b = load_rgb_u8(OUT_ROOT / 'preds' / 'h2_full_600all' / f'{k}.png'); t = targets[k]
            _, p1, s1 = metrics_u8(a, t); _, p2, s2 = metrics_u8(b, t)
            rows.append({'scene': it['scene_id'], 'lang': it['lang'], 'layout': it['layout'], 'h1_psnr': round(p1, 5),
                         'h2_psnr': round(p2, 5), 'delta_psnr_h2_minus_h1': round(p2 - p1, 5),
                         'h1_ssim': round(s1, 5), 'h2_ssim': round(s2, 5), 'delta_ssim_h2_minus_h1': round(s2 - s1, 5)})
        if rows:
            _write_csv(TABLES / 'h2_vs_h1_600all.csv', rows)
            d = np.array([r['delta_psnr_h2_minus_h1'] for r in rows]); ds = np.array([r['delta_ssim_h2_minus_h1'] for r in rows])
            print(f'[eval] H1 baseline 600all: n={len(rows)} h1_psnr={np.mean([r["h1_psnr"] for r in rows]):.3f} '
                  f'h2_psnr={np.mean([r["h2_psnr"] for r in rows]):.3f} delta={d.mean():.3f} delta_ssim={ds.mean():.5f}', flush=True)

    print('[eval] done', flush=True)


if __name__ == '__main__':
    main()
