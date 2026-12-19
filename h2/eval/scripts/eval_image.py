#!/usr/bin/env python3
"""H2 image evaluation (run LOCALLY on the eval host; H1 scripts/weights used read-only).

Protocol:
  * 150 zh even scenes of the H1 test split (t0000, t0002, ..., t0298), same scene ids and zh
    prompts as H1 full_sub150; H1-128 baseline preds = local H1 results/preds/full/<id>_zh.png.
  * H2 preds: rsynced from remote /ship-ai/Hydrogen/h2/results/hypercube/preds/ (dirs:
    h2_image/ for full, h2_image_<tag>/ for ablations; also accepts h2_image_full).
  * Metrics per variant vs real target128: PSNR, SSIM (H1 definitions), LPIPS-Alex (H1 cache),
    CLIPScore / CLIP cosine (Chinese-CLIP, zh prompt), plus paired H2-vs-H1 PSNR/SSIM/LPIPS.
  * Win rates vs H1 baseline per scene (PSNR/SSIM higher, LPIPS/CLIP cosine better).
  * Ablations reported against h2_image_full (delta PSNR/SSIM/LPIPS); H1 baseline row included.
  * FID is NOT run for H2 image (not requested); CPU only on this host.
"""
import argparse, importlib.util, json, math, sys, time
from pathlib import Path

# H1 analysis modules are imported READ-ONLY from the local H1 checkout.
DEFAULT_H1_ROOT = Path('/home/ship-2057/dsh-space/tai/hydrogen_h1')

# Canonical H2 image variants delivered by hypercube-agent (lead + agent, 10:50 CST):
#   full: h2_image / h2_image_full
#   ablations: no_exec, no_memory, no_comp, no_pair, shuffled_pair, fixed_pair, random_retrieval,
#              permute_memory, sparse, random_routing, fixed_routing, shuffled_routing,
#              broken_compress, no_mem
# H2 design directions (vs H1): permute_memory MUST DROP (fixed address rows + permuted payload -> bindings break), sparse differs from full, routing ablations drop, shuffled_routing is a direct content-conditioning control. `--variants auto` discovers delivered dirs.
IMAGE_VARIANTS = ['h2_image_full', 'h2_image_no_exec', 'h2_image_no_memory', 'h2_image_no_comp',
                  'h2_image_no_pair', 'h2_image_shuffled_pair', 'h2_image_fixed_pair',
                  'h2_image_random_retrieval', 'h2_image_permute_memory', 'h2_image_sparse',
                  'h2_image_random_routing', 'h2_image_fixed_routing', 'h2_image_shuffled_routing',
                  'h2_image_cell_shuffled_routing', 'h2_image_route_no_cell', 'h2_image_route_no_ctx',
                  'h2_image_uniform_routing', 'h2_image_broken_compress', 'h2_image_no_mem']


def write_csv(path, fieldnames, rows):
    import csv
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)


def r4(x):
    return None if x is None else round(float(x), 4)


def mean(xs):
    xs = [float(x) for x in xs if x is not None and x != '' and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else None


def find_variant_dir(root, variant):
    root = Path(root)
    cands = [variant]
    if variant == 'h2_image_full':
        cands += ['h2_image', 'full']
    else:
        cands += [variant.replace('h2_image_', ''), 'h2_image_' + variant.replace('h2_image_', '')]
    for c in cands:
        d = root / c
        if d.is_dir() and any(d.glob('*.png')):
            return d
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--h2-preds-root', default='/tmp/h2_eval/h2_preds')
    ap.add_argument('--h1-root', default=str(DEFAULT_H1_ROOT))
    ap.add_argument('--out-dir', default='/tmp/h2_eval/out')
    ap.add_argument('--variants', default='auto', help="'auto' = discover delivered h2_image* dirs + h1_128; or comma list")
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--skip-clip', action='store_true')
    ap.add_argument('--skip-lpips', action='store_true')
    ap.add_argument('--no-h1-baseline', action='store_true')
    args = ap.parse_args()
    H1_ROOT = Path(args.h1_root)
    H1_ANALYSIS = H1_ROOT / 'analysis'
    sys.path.insert(0, str(H1_ANALYSIS))
    import eval_common as H1C
    import eval_lpips as H1LP
    import eval_clip as H1CL
    import torch
    torch.set_num_threads(int(args.threads))
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    scenes = [json.loads(l) for l in (H1_ROOT / 'data' / 'scenes_test.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    even = [s for s in scenes if int(s['id'][1:]) % 2 == 0]
    print(f'[image] scenes={len(even)} (zh even subset of test split)', flush=True)
    h1_dir = H1_ROOT / 'results' / 'preds' / 'full'
    t0 = time.time()
    per_variant = {}
    variant_info = {}
    if args.variants.strip() == 'auto':
        root = Path(args.h2_preds_root)
        requested = []
        if root.is_dir():
            for d in sorted(p for p in root.iterdir() if p.is_dir() and any(p.glob('*.png'))):
                # only 150-image H2 variants (h2_image*), plus optional h2cli H1-dispatch dir
                if not (d.name == 'h2_image' or d.name.startswith('h2_image_') or d.name == 'h1_128_via_h2cli'):
                    continue
                nm = 'h2_image_full' if d.name in ('h2_image', 'h2_image_full') else d.name
                if nm not in requested:
                    requested.append(nm)
        # keep canonical order first, then any extra discovered
        ordered = [v for v in IMAGE_VARIANTS if v in requested] + [v for v in requested if v not in IMAGE_VARIANTS]
        requested = ordered
        if not args.no_h1_baseline:
            requested.append('h1_128')
        print(f'[image] auto-discovered variants: {requested}', flush=True)
    else:
        requested = [v for v in args.variants.split(',') if v]
    for v in requested:
        if v == 'h1_128':
            per_variant[v] = {s['id']: str(h1_dir / f"{s['id']}_zh.png") for s in even if (h1_dir / f"{s['id']}_zh.png").exists()}
            variant_info[v] = {'dir': str(h1_dir), 'status': 'ok' if len(per_variant[v]) == len(even) else 'PARTIAL'}
            continue
        d = find_variant_dir(args.h2_preds_root, v)
        if d is None:
            per_variant[v] = {}
            variant_info[v] = {'dir': None, 'status': 'UNRUN', 'note': 'pred dir not found under ' + str(args.h2_preds_root)}
            continue
        m = {s['id']: str(d / f"{s['id']}_zh.png") for s in even if (d / f"{s['id']}_zh.png").exists()}
        per_variant[v] = m
        variant_info[v] = {'dir': str(d), 'status': 'ok' if len(m) == len(even) else 'PARTIAL', 'n': len(m),
                           'note': '' if len(m) == len(even) else f'{len(even)-len(m)} preds missing'}
    # ---- image metrics vs target + paired vs H1
    rows = []
    for v in requested:
        if not per_variant.get(v):
            continue
        for s in even:
            sid = s['id']; p = per_variant[v].get(sid)
            if not p:
                continue
            tgt = H1C.target_path(s, 128)
            h1p = str(h1_dir / f"{sid}_zh.png")
            mse, psnr, ssim = H1C.pair_metrics_paths(p, str(tgt), size=128)
            rec = {'variant': v, 'scene_id': sid, 'prompt': H1C.prompt_map(s)['zh'], 'image': p,
                   'target': str(tgt), 'mse': round(mse, 6), 'psnr': round(psnr, 4), 'ssim': round(ssim, 4)}
            if v != 'h1_128' and (h1_dir / f"{sid}_zh.png").exists():
                vmse, vpsnr, vssim = H1C.pair_metrics_paths(p, h1p, size=128)
                rec.update({'vs_h1_mse': round(vmse, 6), 'vs_h1_psnr': round(vpsnr, 4), 'vs_h1_ssim': round(vssim, 4)})
            rows.append(rec)
        print(f'[image] PSNR/SSIM {v}: {len(per_variant[v])} imgs ({time.time()-t0:.0f}s)', flush=True)
    # ---- LPIPS vs target + vs H1
    if not args.skip_lpips:
        pairs = []
        for v in requested:
            for s in even:
                p = per_variant.get(v, {}).get(s['id'])
                if not p:
                    continue
                pairs.append({'variant': v, 'scene_id': s['id'], 'image': p, 'target': str(H1C.target_path(s, 128)), 'pair': 'target'})
                if v != 'h1_128' and (h1_dir / f"{s['id']}_zh.png").exists():
                    pairs.append({'variant': v, 'scene_id': s['id'], 'image': p, 'target': str(h1_dir / f"{s['id']}_zh.png"), 'pair': 'h1'})
        print(f'[image] LPIPS pairs={len(pairs)} (threads={args.threads})', flush=True)
        lp = H1LP.score_pairs(pairs, device='cpu', threads=args.threads, batch=16)
        lp_target = {(r['variant'], r['scene_id']): float(r['lpips']) for r in lp if r.get('pair') == 'target' and r.get('status') == 'ok'}
        lp_h1 = {(r['variant'], r['scene_id']): float(r['lpips']) for r in lp if r.get('pair') == 'h1' and r.get('status') == 'ok'}
        for r in rows:
            r['lpips'] = r4(lp_target.get((r['variant'], r['scene_id'])))
            r['vs_h1_lpips'] = r4(lp_h1.get((r['variant'], r['scene_id'])))
    else:
        for r in rows:
            r['lpips'] = None; r['vs_h1_lpips'] = None
    # ---- CLIPScore (Chinese-CLIP, zh prompt) on predictions
    if not args.skip_clip:
        cpairs = []
        for v in requested:
            for s in even:
                p = per_variant.get(v, {}).get(s['id'])
                if not p:
                    continue
                cpairs.append({'variant': v, 'scene_id': s['id'], 'lang': 'zh', 'image': p,
                               'prompt': H1C.prompt_map(s)['zh'], 'tag': v})
        print(f'[image] CLIP zh pairs={len(cpairs)} (threads={args.threads})', flush=True)
        cl = H1CL.score_pairs(cpairs, device='cpu', threads=args.threads, batch=16)
        cl_map = {(r['variant'], r['scene_id']): r for r in cl if r.get('status') == 'ok'}
        for r in rows:
            c = cl_map.get((r['variant'], r['scene_id']))
            r['clip_cos'] = r4(c['cosine']) if c else None
            r['clipscore'] = r4(c['clipscore']) if c else None
    else:
        for r in rows:
            r['clip_cos'] = None; r['clipscore'] = None
    # ---- byte-identity vs h2_image_full (H2 design checks: permute_memory/sparse must NOT be identical)
    import hashlib
    def _sha(p):
        try:
            return hashlib.sha256(Path(p).read_bytes()).hexdigest()
        except Exception:  # noqa: BLE001
            return None
    full_sha = {sid: _sha(p) for sid, p in per_variant.get('h2_image_full', {}).items()}
    for r in rows:
        if r['variant'] in ('h1_128', 'h2_image_full'):
            r['identical_to_full'] = ''
        else:
            r['identical_to_full'] = int(bool(full_sha.get(r['scene_id']) and _sha(r['image']) == full_sha.get(r['scene_id'])))
    # ---- per-scene H1 baseline values (for win rates)
    h1_by_scene = {}
    if 'h1_128' in per_variant and per_variant['h1_128']:
        for r in rows:
            if r['variant'] == 'h1_128':
                h1_by_scene[r['scene_id']] = r
    for r in rows:
        b = h1_by_scene.get(r['scene_id'])
        if r['variant'] != 'h1_128' and b:
            r['win_psnr'] = int(r['psnr'] is not None and b.get('psnr') is not None and r['psnr'] > b['psnr'])
            r['win_ssim'] = int(r['ssim'] is not None and b.get('ssim') is not None and r['ssim'] > b['ssim'])
            r['win_lpips'] = int(r['lpips'] is not None and b.get('lpips') is not None and r['lpips'] < b['lpips'])
            r['win_clip'] = int(r['clip_cos'] is not None and b.get('clip_cos') is not None and r['clip_cos'] > b['clip_cos'])
            r['d_psnr_vs_h1'] = r4(r['psnr'] - b['psnr']) if (b.get('psnr') is not None) else None
            r['d_ssim_vs_h1'] = r4(r['ssim'] - b['ssim']) if (b.get('ssim') is not None) else None
            r['d_lpips_vs_h1'] = r4(r['lpips'] - b['lpips']) if (r.get('lpips') is not None and b.get('lpips') is not None) else None
    rcols = ['variant', 'scene_id', 'prompt', 'image', 'target', 'mse', 'psnr', 'ssim', 'lpips', 'clip_cos', 'clipscore',
             'vs_h1_mse', 'vs_h1_psnr', 'vs_h1_ssim', 'vs_h1_lpips', 'd_psnr_vs_h1', 'd_ssim_vs_h1', 'd_lpips_vs_h1',
             'win_psnr', 'win_ssim', 'win_lpips', 'win_clip', 'identical_to_full']
    write_csv(out_dir / 'image_rows.csv', rcols, rows)
    # ---- summary per variant
    full_rows = [r for r in rows if r['variant'] == 'h2_image_full']
    full_mean = {k: mean([r.get(k) for r in full_rows if r.get(k) is not None]) for k in ('psnr', 'ssim', 'lpips', 'clip_cos', 'clipscore')}
    summary = []
    for v in requested:
        rs = [r for r in rows if r['variant'] == v]
        if not rs:
            summary.append({'variant': v, 'n': 0, 'status': 'UNRUN', 'dir': None, 'note': variant_info.get(v, {}).get('note', 'no predictions')})
            continue
        def m(k):
            return r4(mean([r.get(k) for r in rs if r.get(k) is not None]))
        d = {'variant': v, 'n': len(rs), 'status': variant_info.get(v, {}).get('status', 'ok'), 'dir': variant_info.get(v, {}).get('dir'),
             'note': variant_info.get(v, {}).get('note', ''),
             'psnr_mean': m('psnr'), 'ssim_mean': m('ssim'), 'mse_mean': m('mse'), 'lpips_mean': m('lpips'),
             'clip_cos_mean': m('clip_cos'), 'clipscore_mean': m('clipscore'),
             'vs_h1_psnr_mean': m('vs_h1_psnr'), 'vs_h1_ssim_mean': m('vs_h1_ssim'), 'vs_h1_lpips_mean': m('vs_h1_lpips'),
             'win_psnr_rate': m('win_psnr'), 'win_ssim_rate': m('win_ssim'), 'win_lpips_rate': m('win_lpips'), 'win_clip_rate': m('win_clip'),
             'identical_to_full_rate': m('identical_to_full')}
        if v != 'h1_128' and full_mean['psnr'] is not None and d['psnr_mean'] is not None:
            for k in ('psnr', 'ssim', 'lpips', 'clip_cos', 'clipscore'):
                d[f'delta_{k}_vs_full'] = r4(d[f'{k}_mean'] - full_mean[k]) if (d[f'{k}_mean'] is not None and full_mean[k] is not None) else None
        summary.append(d)
    scols = ['variant', 'n', 'status', 'psnr_mean', 'ssim_mean', 'mse_mean', 'lpips_mean', 'clip_cos_mean', 'clipscore_mean',
             'vs_h1_psnr_mean', 'vs_h1_ssim_mean', 'vs_h1_lpips_mean', 'win_psnr_rate', 'win_ssim_rate', 'win_lpips_rate', 'win_clip_rate',
             'delta_psnr_vs_full', 'delta_ssim_vs_full', 'delta_lpips_vs_full', 'delta_clip_cos_vs_full', 'delta_clipscore_vs_full', 'identical_to_full_rate', 'dir', 'note']
    write_csv(out_dir / 'image.csv', scols, summary)
    for s in summary:
        print(f"[image] {s['variant']}: n={s['n']} status={s['status']} PSNR={s.get('psnr_mean')} SSIM={s.get('ssim_mean')} LPIPS={s.get('lpips_mean')} CLIPcos={s.get('clip_cos_mean')} vsH1_PSNR={s.get('vs_h1_psnr_mean')} winPSNR={s.get('win_psnr_rate')}", flush=True)
    print(f'[image] done in {time.time()-t0:.1f}s -> {out_dir}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())