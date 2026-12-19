#!/usr/bin/env python3
"""Hydrogen H1 evaluation orchestrator.

Consumes:
  * data/scenes_test.jsonl + data/images{128,256}/test targets
  * results/preds/<tag>/<scene_id>_<lang>.png  (lead-produced Go CLI outputs)
  * eval-only weights in ~/.cache/hydrogen_eval; attribute classifiers in analysis/classifier/
  * tesseract_img/** READ-ONLY (v4 baseline run by eval_v4_compare.py with cwd=/tmp)

Writes CSVs + README under results/metrics/ (and blind pack under results/blind_pack/):
  main.csv, per_variant.csv, per_concept.csv, per_language.csv, v4_compare.csv, fid.csv,
  clip.csv, attr.csv, lpips.csv, image_metrics.csv, attr_targets.csv, attr_summary.csv,
  lpips_summary.csv, v4_capability.csv, v4_compare_testprompts.csv, v4_attr.csv,
  v4_attr_testprompts.csv, v4_clip.csv, v4_lpips.csv, v4_fid.csv, v4_evidence.json,
  run_manifest.json, README.md

Main FID protocol (lead-confirmed): native FID = zh prompts (300 generated) vs 300 real targets
at 128 (equal n); en prompts (300 vs 300) supplementary; H1-256 same. Small-n caveat + real
split-half baseline reported. Ablation FIDs use zh (300 vs 300).

Usage: python3 run_eval.py [--threads 4] [--skip-v4] [--skip-fid] [--skip-lpips] [--skip-blind]
"""
import argparse, json, math, os, subprocess, sys, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C
import eval_clip
import eval_fid
import eval_lpips
import eval_attr
import attr_model as AM

MAIN_TAGS = ['full', 'full_256']
CHECKPOINT_TAGS = ['full_s750']
TRAINED_VARIANTS = ['no_mem', 'no_comp', 'mlp_only', 'no_mem_no_comp', 'no_mem_broken_compress', 'no_comp_no_memory']
INTERVENTION_TAGS = ['no_exec', 'random_routing', 'fixed_routing', 'sparse', 'no_memory',
                     'random_retrieval', 'broken_compress', 'no_pair', 'shuffled_pair',
                     'fixed_pair', 'permute_memory']
VALID_TAGS = MAIN_TAGS + CHECKPOINT_TAGS + TRAINED_VARIANTS + INTERVENTION_TAGS
FULL_CLIP_TAGS = set(MAIN_TAGS) | set(TRAINED_VARIANTS) | {'full_s750', 'full_sub150'}
# FID is computed for main tags, the 5 trained variants, full_s750 and full_sub150 only;
# the 11 inference-intervention tags are recorded as UNRUN in fid.csv (compute budget).
FID_TAGS = set(FULL_CLIP_TAGS)
ATTR_KEYS = ['shape_acc', 'shape_single_acc', 'shape_pair_any_acc', 'shape_pair_left_acc',
             'color_acc', 'color_single_acc', 'color_pair_any_acc', 'color_pair_left_acc',
             'bg_acc', 'count_acc']


def tag_kind(tag):
    if tag in ('full_sub150',):
        return 'main_subset'
    if tag in MAIN_TAGS:
        return 'main'
    if tag in CHECKPOINT_TAGS:
        return 'checkpoint'
    if tag in TRAINED_VARIANTS:
        return 'trained_variant'
    if tag in INTERVENTION_TAGS:
        return 'inference_intervention'
    return 'unknown'


def discover_tags(preds_dir, scenes, wanted=None, allow_unknown=False):
    pdir = Path(preds_dir)
    if not pdir.exists():
        raise SystemExit(f'preds dir not found: {pdir}')
    names = sorted(p.name for p in pdir.iterdir() if p.is_dir())
    unknown = [n for n in names if n not in VALID_TAGS]
    if wanted:
        tags = [t.strip() for t in wanted.split(',') if t.strip()]
        for t in tags:
            if t not in names:
                print(f'[eval] WARNING: requested tag {t!r} has no dir under {pdir}', flush=True)
    else:
        tags = [n for n in names if n in VALID_TAGS]
        if allow_unknown:
            tags += unknown
    if unknown:
        print(f'[eval] unknown pred dirs (not in agreed tag list; ignored unless --allow-unknown): {unknown}', flush=True)
    info, recs_by_tag, missing_by_tag = {}, {}, {}
    for tag in tags:
        d = pdir / tag
        if not d.is_dir():
            continue
        recs = []
        expected_names = set()
        for s in scenes:
            for lang in ('zh', 'en'):
                fn = f"{s['id']}_{lang}.png"
                expected_names.add(fn)
                p = d / fn
                if p.exists():
                    recs.append({'tag': tag, 'scene': s, 'lang': lang, 'image': str(p), 'size': C.image_size(p)[0]})
        sizes = Counter(r['size'] for r in recs)
        langs = tuple(l for l in ('zh', 'en') if any(r['lang'] == l for r in recs))
        # Planned counts (lead, 22:58): main `full`/`full_256` = 600 (300 scenes x zh/en);
        # second-pass budget: ablations/variants and `full_s750` = 150 zh prompts (same 150-prompt
        # subset for the same-budget checkpoint comparison).
        if tag in ('full', 'full_256'):
            exp_names = {f"{s['id']}_{l}.png" for s in scenes for l in (langs or ('zh', 'en'))}
            exp_n = len(exp_names)
            missing = [n for n in sorted(exp_names) if not (d / n).exists()][:10]
        else:
            exp_names = {f"{s['id']}_{l}.png" for s in scenes for l in (langs or ('zh', 'en'))}
            exp_n = 150
            missing = []
        extra = [p.name for p in d.glob('*.png') if p.name not in exp_names]
        info[tag] = {'kind': tag_kind(tag), 'size': sizes.most_common(1)[0][0] if sizes else None,
                     'sizes': dict(sizes), 'langs': list(langs), 'n_images': len(recs),
                     'n_expected': exp_n, 'n_missing': max(0, exp_n - len(recs)), 'n_extra': len(extra),
                     'missing': missing, 'extra': extra[:10]}
        recs_by_tag[tag] = recs
        if info[tag]['n_missing']:
            print(f'[eval] WARNING {tag}: {info[tag]["n_missing"]}/{info[tag]["n_expected"]} expected preds missing', flush=True)
        if info[tag]['n_extra']:
            print(f'[eval] WARNING {tag}: {info[tag]["n_extra"]} unexpected PNGs (e.g. {extra[:3]})', flush=True)
    return [t for t in tags if t in info and info[t]['n_images'] > 0], info, recs_by_tag, unknown


def compute_image_metrics(recs):
    rows = []
    for r in recs:
        s = r['scene']; sz = r['size']
        if sz in (128, 256):
            tp = C.target_path(s, sz)
            if not tp.exists():
                tp = C.target_path(s, 128 if sz == 256 else 256)
        else:
            tp = C.target_path(s, 128)
        a = C.load_rgb_array(r['image']); b = C.load_rgb_array(tp)
        if a.shape != b.shape:
            b = C.resize_array(b, a.shape[0])
        mse, psnr, ssim = C.pair_metrics_arrays(a, b)
        rows.append({'tag': r['tag'], 'scene_id': s['id'], 'lang': r['lang'], 'size': sz,
                     'metric_size': int(a.shape[0]), 'target': C.rel_to_h1(tp),
                     'mse': C.r6(mse), 'psnr': (round(psnr, 4) if math.isfinite(psnr) else 'inf'), 'ssim': C.r4(ssim)})
    return rows


def select_for_subset(scenes, n):
    if n is None or n <= 0 or n >= len(scenes):
        return scenes, False
    step = max(1, len(scenes) // n)
    return scenes[::step][:n], True


def _recs_for_subset(recs, scenes, n):
    """Filter recs to a deterministic spread subset of scenes (n per language) for subset tags."""
    if n is None or n <= 0 or n >= len(scenes):
        return list(recs), False
    sel, _ = select_for_subset(scenes, n)
    ids = {s['id'] for s in sel}
    return [r for r in recs if r['scene']['id'] in ids], True


def run_clip(tags, scenes, info, recs_by_tag, dev, threads, out_dir, subset_others=0):
    pairs = []
    for tag in tags:
        n = None if tag in FULL_CLIP_TAGS else subset_others
        recs, is_sub = _recs_for_subset(recs_by_tag[tag], scenes, n)
        for r in recs:
            pairs.append({'tag': tag, 'scene_id': r['scene']['id'], 'lang': r['lang'], 'image': r['image'],
                          'prompt': C.prompt_map(r['scene'])[r['lang']], 'subset': int(is_sub)})
    print(f'[eval] CLIP: {len(pairs)} image-text pairs (device={dev}, threads={threads})', flush=True)
    rows = eval_clip.score_pairs(pairs, device=dev, threads=threads, batch=16)
    cols = ['tag', 'scene_id', 'lang', 'image', 'prompt', 'subset', 'status', 'cosine', 'clipscore', 'encoder', 'error']
    C.write_csv(out_dir / 'clip.csv', cols, rows)
    return rows


def run_lpips(tags, scenes, info, recs_by_tag, threads, out_dir, subset_others=0):
    pairs = []
    for tag in tags:
        n = None if tag in FULL_CLIP_TAGS else subset_others
        recs, is_sub = _recs_for_subset(recs_by_tag[tag], scenes, n)
        for r in recs:
            s = r['scene']; asz = r['size']
            tsz = 256 if asz == 256 else 128
            tgt = C.target_path(s, tsz)
            if not tgt.exists():
                tgt = C.target_path(s, 128)
            pairs.append({'tag': tag, 'scene_id': s['id'], 'lang': r['lang'], 'image': r['image'],
                          'target': str(tgt), 'target_size': tsz, 'subset': int(is_sub)})
    print(f'[eval] LPIPS-Alex: {len(pairs)} pairs (threads={threads})', flush=True)
    rows = eval_lpips.score_pairs(pairs, device='cpu', threads=threads, batch=16)
    cols = ['tag', 'scene_id', 'lang', 'image', 'target', 'target_size', 'size', 'lpips', 'subset', 'status', 'error', 'resized_gen']
    C.write_csv(out_dir / 'lpips.csv', cols, rows)
    return rows


def run_fid(tags, scenes, info, recs_by_tag, dev, out_dir, skip=False, baseline_rows=None):
    cols = ['name', 'tag', 'size', 'lang', 'status', 'fid', 'n_gen', 'n_real', 'feat_dim', 'resize', 'note']
    if skip:
        rows = [{'name': 'fid_all', 'tag': 'all', 'size': '', 'lang': '', 'status': 'UNRUN', 'fid': None,
                 'n_gen': '', 'n_real': '', 'feat_dim': '', 'resize': '', 'note': '--skip-fid requested'}]
        C.write_csv(out_dir / 'fid_h1.csv', cols, rows)
        return rows
    print(f'[eval] FID: loading InceptionV3 on {dev}', flush=True)
    model = eval_fid.load_inception(dev)
    real_cache = {}

    def target_feats(tps):
        need = sorted({p for p in tps if p not in real_cache})
        if need:
            feats = eval_fid.extract_features(need, model, device=dev, batch=32, resize=299)
            for p, f in zip(need, feats):
                real_cache[p] = f
        return np.stack([real_cache[p] for p in tps], 0)

    rows = list(baseline_rows or [])
    for sz in ((128, 256) if not baseline_rows else ()):
        tps = [str(C.target_path(s, sz)) for s in scenes if C.target_path(s, sz).exists()]
        if len(tps) >= 4:
            feats = target_feats(tps)
            ev, od = feats[0::2], feats[1::2]
            fid = eval_fid.compute_fid_from_features(ev, od)
            rows.append({'name': f'real_split_half_{sz}', 'tag': 'baseline', 'size': sz, 'lang': '', 'status': 'ok',
                         'fid': round(fid, 4), 'n_gen': len(ev), 'n_real': len(od), 'feat_dim': int(feats.shape[1]), 'resize': 299,
                         'note': f'finite-sample baseline: real test targets at {sz} split even vs odd ({len(ev)} vs {len(od)}); expected FID magnitude at n~150'})
            print(f'[eval][fid] real_split_half_{sz}: {fid:.4f}', flush=True)
    for tag in tags:
        sz = info[tag]['size']
        langs = tuple(info[tag].get('langs') or ['zh'])
        tsize = sz if sz in (128, 256) else 128
        feats_by_lang, tps_by_lang = {}, {}
        for lang in langs:
            recs = [r for r in recs_by_tag[tag] if r['lang'] == lang]
            if len(recs) < 2:
                rows.append({'name': f'{tag}_{sz}_{lang}', 'tag': tag, 'size': sz, 'lang': lang, 'status': 'UNRUN', 'fid': None,
                             'n_gen': len(recs), 'n_real': 0, 'feat_dim': '', 'resize': 299, 'note': 'insufficient generated images'})
                continue
            tps = [str(C.target_path(r['scene'], tsize)) for r in recs]
            gf = eval_fid.extract_features([r['image'] for r in recs], model, device=dev, batch=32, resize=299)
            rf = target_feats(tps)
            fid = eval_fid.compute_fid_from_features(gf, rf)
            feats_by_lang[lang] = gf; tps_by_lang[lang] = tps
            rows.append({'name': f'{tag}_{sz}_{lang}', 'tag': tag, 'size': sz, 'lang': lang, 'status': 'ok',
                         'fid': round(fid, 4), 'n_gen': len(recs), 'n_real': len(tps), 'feat_dim': int(gf.shape[1]), 'resize': 299,
                         'note': f'gen = {tag} {sz} {lang} prompts ({len(recs)} imgs) vs matched real target {tsize} images (equal n)'})
            print(f'[eval][fid] {tag}_{sz}_{lang}: {fid:.4f} (n={len(recs)} vs {len(tps)})', flush=True)
        if 'zh' in feats_by_lang and 'en' in feats_by_lang:
            gf = np.concatenate([feats_by_lang['zh'], feats_by_lang['en']], 0)
            rf = target_feats(tps_by_lang['zh'] + tps_by_lang['en'])
            fid = eval_fid.compute_fid_from_features(gf, rf)
            rows.append({'name': f'{tag}_{sz}_all', 'tag': tag, 'size': sz, 'lang': 'all', 'status': 'ok',
                         'fid': round(fid, 4), 'n_gen': int(len(gf)), 'n_real': int(len(rf)), 'feat_dim': int(gf.shape[1]), 'resize': 299,
                         'note': 'gen = zh+en concatenated; real = paired targets repeated per language (equal n; targets repeated twice) - supplementary'})
            print(f'[eval][fid] {tag}_{sz}_all: {fid:.4f} (n={len(gf)} vs {len(rf)})', flush=True)
    del model
    C.write_csv(out_dir / 'fid_h1.csv', cols, rows)
    return rows

def merge_fid(out_dir):
    cols = ['name', 'tag', 'size', 'lang', 'status', 'fid', 'n_gen', 'n_real', 'feat_dim', 'resize', 'note']
    h1 = C.read_csv(out_dir / 'fid_h1.csv') if (out_dir / 'fid_h1.csv').exists() else []
    v4 = C.read_csv(out_dir / 'v4_fid.csv') if (out_dir / 'v4_fid.csv').exists() else []
    merged = list(h1)
    for r in v4:
        merged.append({'name': r.get('name', ''), 'tag': 'v4', 'size': '', 'lang': '', 'status': r.get('status', ''),
                       'fid': r.get('fid', ''), 'n_gen': r.get('n_gen', ''), 'n_real': r.get('n_real', ''),
                       'feat_dim': r.get('feat_dim', ''), 'resize': r.get('resize', ''), 'note': r.get('note', '')})
    C.write_csv(out_dir / 'fid.csv', cols, merged)
    return merged


def mean_of(rows, field):
    vals = []
    for r in rows:
        v = r.get(field)
        if v in (None, '', 'nan'):
            continue
        try:
            fv = float(v)
        except Exception:  # noqa: BLE001
            continue
        if math.isfinite(fv):
            vals.append(fv)
    return round(float(np.mean(vals)), 4) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preds-dir', default=str(C.PREDS_DIR))
    ap.add_argument('--scenes', default=str(C.DATA_DIR / 'scenes_test.jsonl'))
    ap.add_argument('--tags', default=None, help='comma list; default auto-discover valid tags')
    ap.add_argument('--allow-unknown', action='store_true')
    ap.add_argument('--out-dir', default=str(C.METRICS_DIR))
    ap.add_argument('--device', default='auto')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--clip-subset-others', type=int, default=100, help='per language for inference-intervention tags; 0 = full')
    ap.add_argument('--lpips-subset-others', type=int, default=0, help='per language for inference-intervention tags; 0 = full (default)')
    ap.add_argument('--skip-clip', action='store_true')
    ap.add_argument('--skip-fid', action='store_true')
    ap.add_argument('--skip-lpips', action='store_true')
    ap.add_argument('--skip-attr', action='store_true')
    ap.add_argument('--skip-v4', action='store_true')
    ap.add_argument('--skip-blind', action='store_true')
    ap.add_argument('--skip-readme', action='store_true')
    ap.add_argument('--h1-cli', default=None)
    ap.add_argument('--h1-model', default=None)
    ap.add_argument('--reuse-from', default=None, help='reuse heavy per-tag rows (image/attr/clip/lpips/fid) already computed in this dir; only new tags are computed')
    args = ap.parse_args()
    C.ensure_dirs()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    scenes = [json.loads(l) for l in Path(args.scenes).read_text(encoding='utf-8').splitlines() if l.strip()]
    print(f'[eval] scenes={len(scenes)} preds={args.preds_dir} out={out_dir}', flush=True)
    tags, info, recs_by_tag, unknown = discover_tags(args.preds_dir, scenes, wanted=args.tags, allow_unknown=args.allow_unknown)
    if not tags:
        print('[eval] ERROR: no prediction tags found; nothing to evaluate', flush=True)
        return 1
    print(f'[eval] tags: {[(t, info[t]["kind"], info[t]["size"], info[t]["n_images"]) for t in tags]}', flush=True)

    # ---- derive same-budget full subset: full preds restricted to the 150 zh scenes used by ablations ----
    # (lead: ablations/variants = every 2nd scene, zh; full_sub150 = full model on the same 150 scene ids)
    if 'full' in recs_by_tag and 'full_sub150' not in recs_by_tag:
        ref_tag = None
        for cand in ['no_exec', 'random_routing', 'fixed_routing', 'sparse', 'no_memory', 'random_retrieval',
                     'broken_compress', 'no_pair', 'shuffled_pair', 'fixed_pair', 'permute_memory',
                     'full_s750', 'no_mem', 'no_comp', 'mlp_only', 'no_mem_broken_compress', 'no_comp_no_memory']:
            if cand in recs_by_tag and 0 < len(recs_by_tag[cand]) < 600:
                ref_tag = cand
                break
        if ref_tag is not None:
            sub_ids = {r['scene']['id'] for r in recs_by_tag[ref_tag]}
            sub_recs = [dict(r, tag='full_sub150') for r in recs_by_tag['full'] if r['lang'] == 'zh' and r['scene']['id'] in sub_ids]
            if sub_recs:
                sizes = Counter(r['size'] for r in sub_recs)
                tags = tags + ['full_sub150']
                recs_by_tag['full_sub150'] = sub_recs
                info['full_sub150'] = {'kind': 'main_subset', 'size': sizes.most_common(1)[0][0], 'sizes': dict(sizes),
                                       'langs': ['zh'], 'n_images': len(sub_recs), 'n_expected': len(sub_ids),
                                       'n_missing': max(0, len(sub_ids) - len(sub_recs)), 'n_extra': 0, 'missing': [], 'extra': [],
                                       'derived_from': f'full restricted to {ref_tag} scene ids (zh)'}
                print(f'[eval] derived full_sub150 from full + {ref_tag}: n={len(sub_recs)} (ref scenes={len(sub_ids)})', flush=True)
    # ---- incremental mode: reuse heavy per-tag rows for tags already evaluated in reuse_dir ----
    reuse_dir = Path(args.reuse_from) if args.reuse_from else None
    reuse_tags = []
    if reuse_dir and reuse_dir.exists():
        rp = reuse_dir / 'per_variant.csv'
        if rp.exists():
            old_tags = {r['tag'] for r in C.read_csv(rp)}
            reuse_tags = [t for t in tags if t in old_tags and (reuse_dir / 'clip.csv').exists() and (reuse_dir / 'lpips.csv').exists()]
            print(f'[eval] reuse {len(reuse_tags)} tags from {reuse_dir}: {reuse_tags}', flush=True)
    new_tags = [t for t in tags if t not in reuse_tags]
    def _old_rows(fname):
        if not reuse_tags or not (reuse_dir / fname).exists():
            return []
        return [r for r in C.read_csv(reuse_dir / fname) if r.get('tag') in reuse_tags]
    dev = C.setup_torch(threads=args.threads, device=args.device, min_free_mb=900)
    print(f'[eval] torch device={dev} threads={args.threads}; new tags={new_tags}', flush=True)

    # ---- 1) image metrics (MSE/PSNR/SSIM vs paired target) ----
    img_rows = _old_rows('image_metrics.csv')
    for tag in new_tags:
        rs = compute_image_metrics(recs_by_tag[tag])
        img_rows += rs
        print(f'[eval] image metrics {tag}: {len(rs)} images', flush=True)
    C.write_csv(out_dir / 'image_metrics.csv',
                ['tag', 'scene_id', 'lang', 'size', 'metric_size', 'target', 'mse', 'psnr', 'ssim'], img_rows)

    # ---- 2) attribute classifiers ----
    attr_rows, attr_target_rows, attr_meta = [], [], {}
    ats, atl, atr = [], [], []
    if not args.skip_attr:
        try:
            bundle = AM.load_attr_classifiers(device=dev)
            attr_meta = bundle['meta']
            attr_rows = _old_rows('attr.csv')
            for tag in new_tags:
                base = [eval_attr._base_row(tag, r['scene'], r['lang'], r['image'], r['size']) for r in recs_by_tag[tag]]
                preds = AM.classify_items(bundle, [b['image'] for b in base], device=dev, batch=128)
                rs = eval_attr.rows_from_predictions(preds, base)
                attr_rows += rs
                print(f'[eval] attr {tag}: {len(rs)} images', flush=True)
            if reuse_tags and (reuse_dir / 'attr_targets.csv').exists():
                attr_target_rows = C.read_csv(reuse_dir / 'attr_targets.csv')
            else:
                attr_target_rows = eval_attr.eval_targets(bundle, scenes, device=dev)
            C.write_csv(out_dir / 'attr.csv', eval_attr.ATTR_COLS, attr_rows)
            C.write_csv(out_dir / 'attr_targets.csv', eval_attr.ATTR_COLS, attr_target_rows)
            ats = eval_attr.summarize_attr(attr_rows, group_fields=('tag',))
            atl = eval_attr.summarize_attr(attr_rows, group_fields=('tag', 'lang'))
            atr = eval_attr.summarize_attr(attr_target_rows, group_fields=('tag',))
            C.write_csv(out_dir / 'attr_summary.csv', ['tag', 'lang', 'n'] + ATTR_KEYS, ats + atl + atr)
        except Exception as e:  # noqa: BLE001
            print(f'[eval] attr classifiers UNRUN: {type(e).__name__}: {e}', flush=True)
    else:
        C.write_csv(out_dir / 'attr.csv', eval_attr.ATTR_COLS, [])
    attr_by_tag = {r['tag']: r for r in ats}
    attr_by_tag_lang = {(r['tag'], r['lang']): r for r in atl}
    attr_target_by_tag = {r['tag']: r for r in atr}

    # ---- 3) CLIPScore ----
    clip_rows = []
    if not args.skip_clip:
        clip_rows = _old_rows('clip.csv') + (run_clip(new_tags, scenes, info, recs_by_tag, dev, args.threads, out_dir, args.clip_subset_others) if new_tags else [])
        C.write_csv(out_dir / 'clip.csv', ['tag', 'scene_id', 'lang', 'image', 'prompt', 'subset', 'status', 'cosine', 'clipscore', 'encoder', 'error'], clip_rows)
    else:
        C.write_csv(out_dir / 'clip.csv', ['tag', 'scene_id', 'lang', 'image', 'prompt', 'subset', 'status', 'cosine', 'clipscore', 'encoder', 'error'], [])

    # ---- 4) LPIPS ----
    lp_rows = []
    if not args.skip_lpips:
        lp_rows = _old_rows('lpips.csv') + (run_lpips(new_tags, scenes, info, recs_by_tag, args.threads, out_dir, args.lpips_subset_others) if new_tags else [])
        C.write_csv(out_dir / 'lpips.csv', ['tag', 'scene_id', 'lang', 'image', 'target', 'target_size', 'size', 'lpips', 'subset', 'status', 'error', 'resized_gen'], lp_rows)
    else:
        C.write_csv(out_dir / 'lpips.csv', ['tag', 'scene_id', 'lang', 'image', 'target', 'target_size', 'size', 'lpips', 'subset', 'status', 'error', 'resized_gen'], [])

    # ---- 5) FID ----
    old_fid = []
    if reuse_tags and (reuse_dir / 'fid.csv').exists():
        old_fid = [r for r in C.read_csv(reuse_dir / 'fid.csv') if r.get('tag') in (reuse_tags + ['baseline']) or r.get('tag') in ('v4', 'baseline')]
        old_fid = [r for r in old_fid if r.get('tag') != 'v4']
    baseline_rows = [r for r in old_fid if r.get('tag') == 'baseline']
    old_fid_tags = [r for r in old_fid if r.get('tag') != 'baseline']
    fid_run_tags = [t for t in new_tags if t in FID_TAGS]
    new_fid = run_fid(fid_run_tags, scenes, info, recs_by_tag, dev, out_dir, skip=args.skip_fid, baseline_rows=baseline_rows) if (not args.skip_fid and fid_run_tags) else []
    fid_rows = old_fid_tags + new_fid
    if not args.skip_fid:
        for t in tags:
            if t not in FID_TAGS and not any(r.get('tag') == t for r in fid_rows):
                sz = info[t]['size']; lang = ','.join(info[t].get('langs') or ['zh'])
                fid_rows.append({'name': f'{t}_{sz}_fid', 'tag': t, 'size': sz, 'lang': lang, 'status': 'UNRUN', 'fid': None,
                                 'n_gen': info[t]['n_images'], 'n_real': '', 'feat_dim': '', 'resize': 299,
                                 'note': 'FID not run for inference-intervention tags (compute budget); see README. Interventions are compared via CLIPScore/LPIPS/attribute accuracy/PSNR/SSIM.'})
        # keep fid_h1.csv ordered: baselines, then tags in tag order
        order = {t: i for i, t in enumerate(['baseline'] + tags)}
        fid_rows.sort(key=lambda r: order.get(r.get('tag'), 99))
    if not args.skip_fid:
        C.write_csv(out_dir / 'fid_h1.csv', ['name', 'tag', 'size', 'lang', 'status', 'fid', 'n_gen', 'n_real', 'feat_dim', 'resize', 'note'], fid_rows)

    # ---- 6) v4 baseline comparison (separate process, read-only tesseract_img) ----
    v4_rc = None; v4_evidence = {}
    eff_skip_v4 = args.skip_v4 or (reuse_dir is not None and (out_dir / 'v4_evidence.json').exists())
    if eff_skip_v4 and not args.skip_v4:
        print('[eval] reusing existing v4 comparison outputs (v4_evidence.json present)', flush=True)
    if not eff_skip_v4:
        v4_cmd = [sys.executable, str(C.ANALYSIS_DIR / 'eval_v4_compare.py'), '--threads', str(args.threads),
                  '--device', args.device, '--out-dir', str(out_dir)]
        if args.skip_fid:
            v4_cmd.append('--skip-fid')
        if args.h1_cli:
            v4_cmd += ['--h1-cli', str(args.h1_cli)]
        if args.h1_model:
            v4_cmd += ['--h1-model', str(args.h1_model)]
        log_path = out_dir / 'v4_compare.log'
        print(f'[eval] running v4 compare: {" ".join(v4_cmd)}', flush=True)
        with open(log_path, 'w', encoding='utf-8') as lf:
            v4_rc = subprocess.run(v4_cmd, cwd='/tmp', stdout=lf, stderr=subprocess.STDOUT).returncode
        print(f'[eval] v4 compare rc={v4_rc} (log: {log_path})', flush=True)
    if (out_dir / 'v4_evidence.json').exists():
        v4_evidence = json.loads((out_dir / 'v4_evidence.json').read_text(encoding='utf-8'))
    # merge fid.csv (H1 + v4)
    fid_rows = merge_fid(out_dir)

    # ---- 7) summaries ----
    fid_by = {}
    for r in fid_rows:
        if r.get('tag') in ('v4', 'baseline'):
            continue
        if r.get('status') == 'ok' and r.get('fid') not in (None, ''):
            fid_by[(r['tag'], r['lang'])] = float(r['fid'])
    clip_ok = [r for r in clip_rows if r.get('status') == 'ok']
    clip_by_tag = defaultdict(list); clip_by_tag_lang = defaultdict(list)
    for r in clip_ok:
        clip_by_tag[r['tag']].append(r); clip_by_tag_lang[(r['tag'], r['lang'])].append(r)
    lp_ok = [r for r in lp_rows if r.get('status') == 'ok']
    lp_by_tag = defaultdict(list)
    for r in lp_ok:
        lp_by_tag[r['tag']].append(r)
    img_by_tag = defaultdict(list)
    for r in img_rows:
        img_by_tag[r['tag']].append(r)
    attr_by_tag_rows = defaultdict(list)
    for r in attr_rows:
        attr_by_tag_rows[r['tag']].append(r)

    # per_variant.csv
    pv_rows = []
    for tag in tags:
        m = {'tag': tag, 'kind': info[tag]['kind'], 'size': info[tag]['size'], 'n_images': info[tag]['n_images'],
             'n_expected': info[tag]['n_expected'], 'n_missing': info[tag]['n_missing']}
        ims = img_by_tag[tag]
        m['mse'] = mean_of(ims, 'mse'); m['psnr'] = mean_of(ims, 'psnr'); m['ssim'] = mean_of(ims, 'ssim')
        m['lpips_mean'] = C.r4(float(np.mean([float(r['lpips']) for r in lp_by_tag[tag]]))) if lp_by_tag[tag] else None
        m['n_lpips'] = len(lp_by_tag[tag]); m['lpips_subset'] = int(any(int(r.get('subset', 0)) for r in lp_by_tag[tag])) if lp_by_tag[tag] else 0
        for lang in ('zh', 'en'):
            rs = clip_by_tag_lang.get((tag, lang), [])
            m[f'clip_cos_{lang}'] = C.r4(float(np.mean([float(r['cosine']) for r in rs]))) if rs else None
            m[f'clipscore_{lang}'] = C.r4(float(np.mean([float(r['clipscore']) for r in rs]))) if rs else None
            m[f'n_clip_{lang}'] = len(rs)
            m[f'clip_subset_{lang}'] = int(any(int(r.get('subset', 0)) for r in rs)) if rs else 0
        rs_all = clip_by_tag.get(tag, [])
        m['clip_cos_all'] = C.r4(float(np.mean([float(r['cosine']) for r in rs_all]))) if rs_all else None
        m['clipscore_all'] = C.r4(float(np.mean([float(r['clipscore']) for r in rs_all]))) if rs_all else None
        m['n_clip_all'] = len(rs_all)
        m['clip_subset_all'] = int(any(int(r.get('subset', 0)) for r in rs_all)) if rs_all else 0
        m['fid_zh'] = fid_by.get((tag, 'zh')); m['fid_en'] = fid_by.get((tag, 'en')); m['fid_all'] = fid_by.get((tag, 'all'))
        a = attr_by_tag.get(tag, {})
        for k in ATTR_KEYS:
            m[k] = a.get(k)
        pv_rows.append(m)
    pv_cols = ['tag', 'kind', 'size', 'n_images', 'n_expected', 'n_missing', 'mse', 'psnr', 'ssim',
               'lpips_mean', 'n_lpips', 'lpips_subset', 'clip_cos_zh', 'clipscore_zh', 'n_clip_zh', 'clip_subset_zh',
               'clip_cos_en', 'clipscore_en', 'n_clip_en', 'clip_subset_en', 'clip_cos_all', 'clipscore_all', 'n_clip_all', 'clip_subset_all',
               'fid_zh', 'fid_en', 'fid_all'] + ATTR_KEYS
    C.write_csv(out_dir / 'per_variant.csv', pv_cols, pv_rows)

    # per_language.csv
    pl_rows = []
    for tag in tags:
        for lang in (info[tag].get('langs') or ['zh']):
            rs_im = [r for r in img_by_tag[tag] if r['lang'] == lang]
            rs_cl = clip_by_tag_lang.get((tag, lang), [])
            rs_lp = [r for r in lp_by_tag[tag] if r['lang'] == lang]
            a = attr_by_tag_lang.get((tag, lang), {})
            row = {'tag': tag, 'kind': info[tag]['kind'], 'size': info[tag]['size'], 'lang': lang,
                   'n_images': len(rs_im), 'n_clip': len(rs_cl), 'clip_subset': int(any(int(r.get('subset', 0)) for r in rs_cl)) if rs_cl else 0,
                   'clip_cos': C.r4(float(np.mean([float(r['cosine']) for r in rs_cl]))) if rs_cl else None,
                   'clipscore': C.r4(float(np.mean([float(r['clipscore']) for r in rs_cl]))) if rs_cl else None,
                   'mse': mean_of(rs_im, 'mse'), 'psnr': mean_of(rs_im, 'psnr'), 'ssim': mean_of(rs_im, 'ssim'),
                   'lpips_mean': C.r4(float(np.mean([float(r['lpips']) for r in rs_lp]))) if rs_lp else None,
                   'fid': fid_by.get((tag, lang))}
            for k in ATTR_KEYS:
                row[k] = a.get(k)
            pl_rows.append(row)
    pl_cols = ['tag', 'kind', 'size', 'lang', 'n_images', 'n_clip', 'clip_subset', 'clip_cos', 'clipscore',
               'mse', 'psnr', 'ssim', 'lpips_mean', 'fid'] + ATTR_KEYS
    C.write_csv(out_dir / 'per_language.csv', pl_cols, pl_rows)

    # per_concept.csv for main tags
    def row_meta(rec):
        s = rec['scene']; pinfo = None
        for p in s['prompts']:
            if p['lang'] == rec['lang']:
                pinfo = p; break
        pinfo = pinfo or {}
        return {
            'shape': s['objects'][0]['shape'],
            'color': s['objects'][0].get('color') or 'black',
            'bg': s.get('bg') or 'default',
            'count': '2' if (s['mode'] == 'pair' or s.get('count', 1) == 2) else '1',
            'mode': s['mode'],
            'heldout_pair': str(int(bool(s.get('heldout_pair')))),
            'heldout_template': str(int(bool(pinfo.get('heldout_template')))),
            'template': pinfo.get('template', 'unknown'),
            'color_omitted': str(int(bool(s.get('color_omitted')))),
            'size': s.get('size') or 'normal',
            'position': s.get('position') or 'center',
        }
    pc_rows = []
    for tag in [t for t in (MAIN_TAGS + ['full_sub150']) if t in info]:
        # build unified record per (scene, lang)
        recs = []
        rec_index = {(x['scene']['id'], x['lang']): x for x in recs_by_tag[tag]}
        for r in img_by_tag[tag]:
            key = (r['scene_id'], r['lang'])
            rec = rec_index.get(key)
            if rec is None:
                continue
            recs.append({'key': key, 'meta': row_meta(rec), 'img': r,
                         'clip': next((c for c in clip_by_tag_lang.get((tag, r['lang']), []) if c['scene_id'] == r['scene_id']), None),
                         'lp': next((l for l in lp_by_tag[tag] if l['scene_id'] == r['scene_id'] and l['lang'] == r['lang']), None),
                         'attr': next((a for a in attr_by_tag_rows[tag] if a['scene_id'] == r['scene_id'] and a['lang'] == r['lang']), None)})
        dims = ['shape', 'color', 'bg', 'count', 'mode', 'heldout_pair', 'heldout_template', 'template', 'color_omitted', 'size', 'position']
        for dim in dims:
            vals = sorted({x['meta'][dim] for x in recs})
            for val in vals:
                for lang in ('all', 'zh', 'en'):
                    sub = [x for x in recs if x['meta'][dim] == val and (lang == 'all' or x['key'][1] == lang)]
                    if not sub:
                        continue
                    cl = [x['clip'] for x in sub if x['clip'] is not None and x['clip'].get('status') == 'ok']
                    lps = [x['lp'] for x in sub if x['lp'] is not None and x['lp'].get('status') == 'ok']
                    ats_ = [x['attr'] for x in sub if x['attr'] is not None]
                    def acc(field, rows_):
                        v = [int(r[field]) for r in rows_ if r.get(field) not in (None, '')]
                        return round(float(np.mean(v)), 4) if v else None
                    pc_rows.append({
                        'tag': tag, 'category': dim, 'value': val, 'lang': lang, 'n': len(sub), 'n_clip': len(cl),
                        'clip_cos': C.r4(float(np.mean([float(r['cosine']) for r in cl]))) if cl else None,
                        'clipscore': C.r4(float(np.mean([float(r['clipscore']) for r in cl]))) if cl else None,
                        'mse': mean_of([x['img'] for x in sub], 'mse'), 'psnr': mean_of([x['img'] for x in sub], 'psnr'),
                        'ssim': mean_of([x['img'] for x in sub], 'ssim'),
                        'lpips_mean': C.r4(float(np.mean([float(r['lpips']) for r in lps]))) if lps else None,
                        'shape_acc': acc('shape_ok', ats_), 'shape_single_acc': acc('shape_ok', [r for r in ats_ if r['mode'] == 'single']),
                        'shape_pair_any_acc': acc('shape_any_ok', [r for r in ats_ if r['mode'] == 'pair']),
                        'shape_pair_left_acc': acc('shape_left_ok', [r for r in ats_ if r['mode'] == 'pair']),
                        'color_acc': acc('color_ok', ats_), 'color_single_acc': acc('color_ok', [r for r in ats_ if r['mode'] == 'single']),
                        'color_pair_any_acc': acc('color_any_ok', [r for r in ats_ if r['mode'] == 'pair']),
                        'color_pair_left_acc': acc('color_left_ok', [r for r in ats_ if r['mode'] == 'pair']),
                        'bg_acc': acc('bg_ok', ats_), 'count_acc': acc('count_ok', ats_),
                    })
    pc_cols = ['tag', 'category', 'value', 'lang', 'n', 'n_clip', 'clip_cos', 'clipscore', 'mse', 'psnr', 'ssim', 'lpips_mean',
               'shape_acc', 'shape_single_acc', 'shape_pair_any_acc', 'shape_pair_left_acc',
               'color_acc', 'color_single_acc', 'color_pair_any_acc', 'color_pair_left_acc', 'bg_acc', 'count_acc']
    C.write_csv(out_dir / 'per_concept.csv', pc_cols, pc_rows)

    # lpips_summary.csv
    lp_sum = []
    for tag in tags:
        rs = lp_by_tag[tag]
        if not rs:
            continue
        lp_sum.append({'tag': tag, 'n': len(rs), 'lpips_mean': C.r4(float(np.mean([float(r['lpips']) for r in rs]))),
                       'lpips_sd': C.r4(float(np.std([float(r['lpips']) for r in rs], ddof=1))) if len(rs) > 1 else None,
                       'lpips_median': C.r4(float(np.median([float(r['lpips']) for r in rs]))),
                       'subset': int(any(int(r.get('subset', 0)) for r in rs))})
    C.write_csv(out_dir / 'lpips_summary.csv', ['tag', 'n', 'lpips_mean', 'lpips_sd', 'lpips_median', 'subset'], lp_sum)

    # ---- 8) main.csv ----
    main_rows = []
    def add(metric, value, n='', tag='', size='', lang='', status='ok', note=''):
        main_rows.append({'metric': metric, 'value': value, 'n': n, 'tag': tag, 'size': size, 'lang': lang, 'status': status, 'note': note})
    pv_map = {r['tag']: r for r in pv_rows}
    for tag in [t for t in (MAIN_TAGS + ['full_sub150']) if t in pv_map]:
        m = pv_map[tag]; sz = m['size']; kind = m['kind']
        add('n_generated_images', m['n_images'], m['n_images'], tag, sz, 'all', 'ok', f'expected {m["n_expected"]}; missing {m["n_missing"]}')
        for lang in ('zh', 'en', 'all'):
            okst = 'ok' if m[f'clip_cos_{lang}'] is not None else 'UNRUN'
            add(f'clip_cos_{lang}', m[f'clip_cos_{lang}'], m[f'n_clip_{lang}'], tag, sz, lang, okst, f'encoder={eval_clip.ENCODERS.get(lang, "mean of per-lang clipped rows")}; subset={m[f"clip_subset_{lang}"]}')
            add(f'clipscore_{lang}', m[f'clipscore_{lang}'], m[f'n_clip_{lang}'], tag, sz, lang, okst, 'CLIPScore = 2.5*max(cos,0), mean over images')
        for lang in ('zh', 'en', 'all'):
            v = m[f'fid_{lang}']
            if v is not None:
                n_lang = m['n_images'] if (lang == 'all' or info[tag].get('langs') == [lang]) else m['n_images'] // 2
                add(f'fid_{lang}', v, n_lang, tag, sz, lang, 'ok',
                    'main native FID = zh 300 vs 300 real targets; en supplementary; all = zh+en vs targets repeated (equal n)' if lang != 'all' else 'supplementary equal-n (targets repeated twice)')
        add('lpips_mean', m['lpips_mean'], m['n_lpips'], tag, sz, 'all', 'ok' if m['lpips_mean'] is not None else 'UNRUN', f'LPIPS-Alex v0.1 paired vs target; subset={m["lpips_subset"]}')
        add('mse', m['mse'], m['n_images'], tag, sz, 'all', 'ok' if m['mse'] is not None else 'UNRUN', 'RGB MSE vs paired target on PNG/255')
        add('psnr', m['psnr'], m['n_images'], tag, sz, 'all', 'ok' if m['psnr'] is not None else 'UNRUN', '10*log10(1/mse), peak=1')
        add('ssim', m['ssim'], m['n_images'], tag, sz, 'all', 'ok' if m['ssim'] is not None else 'UNRUN', '11x11 Gaussian sigma=1.5 valid-conv, RGB channel mean')
        for k in ATTR_KEYS:
            add('attr_' + k, m[k], m['n_images'], tag, sz, 'all', 'ok' if m[k] is not None else 'UNRUN', 'independent classifier trained only on real train split; pair semantic = either-object; left/any also reported')
    # classifier real-test accuracy (held-out test targets)
    for k in ATTR_KEYS:
        if attr_target_by_tag.get('real_targets', {}).get(k) is not None:
            add('classifier_real_test_' + k, attr_target_by_tag['real_targets'][k], attr_target_by_tag['real_targets'].get('n'), 'real_targets', 128, 'all', 'ok',
                'held-out test accuracy of independent classifiers on real test targets (never used in training/selection)')
    if attr_meta:
        for t in AM.TASKS:
            tm = attr_meta.get('tasks', {}).get(t, {})
            add(f'classifier_{t}_val_acc', tm.get('val_acc'), tm.get('n_val'), 'classifier', 64, 'all', 'ok', 'held-out 10% train scenes; model selection only')
    # v4 comparison rows
    if v4_evidence:
        ss = v4_evidence.get('shared', {})
        cap = ss.get('capability', {})
        add('v4_capability_rejection_rate', cap.get('v4_rejection_rate'), cap.get('n_probes'), 'v4', 64, 'all', 'ok', f'v4 rejected {cap.get("v4_rejected")}/{cap.get("n_probes")} probes; H1 accepted {cap.get("h1_ok")}/{cap.get("h1_tried")}')
        add('h1_capability_accept_rate', cap.get('h1_ok_rate'), cap.get('h1_tried'), 'h1', 128, 'all', 'ok', 'H1 Go CLI direct on the v4 capability probes')
        for name, v in (ss.get('fid') or {}).items():
            add('v4_shared_fid::' + name, v, '', 'v4_compare', '', 'all', 'ok' if v is not None else 'UNRUN', 'see fid.csv / v4_fid.csv for n_gen/n_real; small-n descriptive')
        for meth, d in (ss.get('clip') or {}).items():
            add('v4_shared_clip_' + meth, d.get('cos_mean'), d.get('n'), 'v4_compare', '', 'all', 'ok', f'clipscore_mean={d.get("clipscore_mean")}')
        for meth, d in (ss.get('attr_canonical') or {}).items():
            add('v4_shared_attr_shape_acc_' + meth, d.get('shape_acc'), d.get('n'), 'v4_compare', '', 'all', 'ok', f'color/bg/count where defined: {d.get("color_acc")}/{d.get("bg_acc")}/{d.get("count_acc")}')
        for pt, d in (ss.get('lpips_paired') or {}).items():
            add('v4_shared_lpips::' + pt, d.get('lpips_mean'), d.get('n'), 'v4_compare', '', 'all', 'ok', f'mse={d.get("mse_mean")}, psnr={d.get("psnr_mean")}, ssim={d.get("ssim_mean")}')
        tp = ss.get('colour_omitted_test_prompts', {})
        add('v4_colour_omitted_prompt_resolution_rate', tp.get('v4_resolution_rate'), tp.get('n_prompts'), 'v4', 64, 'all', 'ok', f'v4 resolved {tp.get("v4_resolved")} of {tp.get("n_prompts")} actual colour-omitted H1 test prompts; H1 shape acc={tp.get("h1_shape_acc")}')
    else:
        add('v4_compare', None, '', 'v4', '', '', 'UNRUN', 'v4 comparison skipped or failed; see v4_compare.log')
    add('human_blind_evaluation', None, 0, 'blind_pack', '', '', 'UNRUN', 'no independent human raters available; blind sheets + rating templates prepared under results/blind_pack/; no ratings collected or fabricated')
    add('gpu_npu', None, 0, '', '', '', 'UNRUN', 'eval ran on CPU only: installed torch lacks kernels for this host GPU (MX250 sm_61 vs sm_75+ build); no NPU/GPU eval claimed')
    C.write_csv(out_dir / 'main.csv', ['metric', 'value', 'n', 'tag', 'size', 'lang', 'status', 'note'], main_rows)

    # ---- 9) blind pack + README ----
    if not args.skip_blind:
        bp_cmd = [sys.executable, str(C.ANALYSIS_DIR / 'make_blind_pack.py'), '--preds-dir', str(args.preds_dir), '--out-dir', str(C.BLIND_DIR)]
        print('[eval] building blind pack ...', flush=True)
        r = subprocess.run(bp_cmd, cwd='/tmp', capture_output=True, text=True)
        print((r.stdout or '').strip()[-1500:], flush=True)
        if r.returncode != 0:
            print('[eval] WARNING: blind pack builder failed:', (r.stderr or '')[-800:], flush=True)
    else:
        print('[eval] blind pack skipped', flush=True)
    if not args.skip_readme:
        mr = subprocess.run([sys.executable, str(C.ANALYSIS_DIR / 'make_readme.py'), '--metrics-dir', str(out_dir),
                             '--blind-dir', str(C.BLIND_DIR)], cwd='/tmp', capture_output=True, text=True)
        if mr.returncode != 0:
            print('[eval] WARNING: README builder failed:', (mr.stderr or mr.stdout or '')[-1000:], flush=True)
        else:
            print((mr.stdout or '').strip()[-300:], flush=True)

    manifest = {'schema': 'hydrogen_h1_eval_run_v1', 'created_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                'elapsed_s': round(time.time() - t0, 1), 'preds_dir': str(args.preds_dir), 'scenes': str(args.scenes),
                'tags': {t: info[t] for t in tags}, 'unknown_pred_dirs': unknown,
                'args': {k: (v if not isinstance(v, Path) else str(v)) for k, v in vars(args).items()},
                'device': dev, 'threads': args.threads, 'v4_rc': v4_rc,
                'files': sorted(p.name for p in out_dir.iterdir() if p.is_file())}
    (out_dir / 'run_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f'[eval] done in {time.time()-t0:.1f}s -> {out_dir}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
