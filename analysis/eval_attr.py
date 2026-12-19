#!/usr/bin/env python3
"""Evaluate independent attribute classifiers on generated H1 images (and real targets).

Classifiers: analysis/classifier/*.pt (trained by train_attr_classifiers.py on real train split only).

Per-image correctness semantics:
  * shape_ok / color_ok (semantic): single-object scenes -> prediction equals the object's
    shape/color (default color 'black' when omitted); pair scenes -> prediction matches EITHER
    object (top-1 classifier on the full image cannot say which object; left-object accuracy
    is reported separately as shape_left_ok / color_left_ok).
  * bg_ok: predicted background color (10 colors + 'default') equals scene bg.
  * count_ok: predicted visual object count ('1'/'2') equals 2 for pair scenes and count==2.

Usage:
  python3 eval_attr.py --preds-dir results/preds --tag full --out results/metrics/attr.csv
  python3 eval_attr.py --mode targets --out results/metrics/attr_targets.csv
  python3 eval_attr.py --smoke
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C
import attr_model as AM

ATTR_COLS = ['tag', 'scene_id', 'lang', 'mode', 'image', 'size',
             'shape_pred', 'shape_target', 'shape_left_target', 'shape_ok', 'shape_left_ok', 'shape_any_ok',
             'color_pred', 'color_target', 'color_left_target', 'color_ok', 'color_left_ok', 'color_any_ok',
             'bg_pred', 'bg_target', 'bg_ok', 'count_pred', 'count_target', 'count_ok',
             'color_omitted', 'data_count', 'shape_conf', 'color_conf', 'bg_conf', 'count_conf']


def _base_row(tag, scene, lang, image, size):
    lab = AM.scene_labels(scene)
    return {
        'tag': tag, 'scene_id': scene['id'], 'lang': lang, 'mode': lab['mode'],
        'image': str(image), 'size': size,
        'shape_target': '|'.join(lab['shape_targets']), 'shape_left_target': lab['shape_targets'][0],
        'color_target': '|'.join(lab['color_targets']), 'color_left_target': lab['color_targets'][0],
        'bg_target': lab['bg'], 'count_target': lab['count'],
        'color_omitted': int(lab['color_omitted']), 'data_count': lab['data_count'],
    }


def rows_from_predictions(preds, base_rows):
    """preds: dict task -> {'labels': [...], 'conf': [...]}; base_rows: list of row dicts (same order)."""
    rows = []
    for k, br in enumerate(base_rows):
        r = dict(br)
        pl = {t: preds[t]['labels'][k] for t in AM.TASKS}
        r['shape_pred'] = pl['shape']; r['color_pred'] = pl['objcolor']
        r['bg_pred'] = pl['bgcolor']; r['count_pred'] = pl['count']
        r['shape_conf'] = round(preds['shape']['conf'][k], 4)
        r['color_conf'] = round(preds['objcolor']['conf'][k], 4)
        r['bg_conf'] = round(preds['bgcolor']['conf'][k], 4)
        r['count_conf'] = round(preds['count']['conf'][k], 4)
        st = br['shape_target'].split('|'); ct = br['color_target'].split('|')
        r['shape_left_ok'] = int(pl['shape'] == st[0])
        r['shape_any_ok'] = int(pl['shape'] in st)
        r['shape_ok'] = int(r['shape_left_ok'] if br['mode'] != 'pair' else r['shape_any_ok'])
        r['color_left_ok'] = int(pl['objcolor'] == ct[0])
        r['color_any_ok'] = int(pl['objcolor'] in ct)
        r['color_ok'] = int(r['color_left_ok'] if br['mode'] != 'pair' else r['color_any_ok'])
        r['bg_ok'] = int(pl['bgcolor'] == br['bg_target'])
        r['count_ok'] = int(pl['count'] == br['count_target'])
        rows.append(r)
    return rows


def build_preds_base_rows(preds_dir, tag, scenes, langs=('zh', 'en'), scenes_override=None):
    base = []
    d = Path(preds_dir) / tag
    for s in scenes:
        for lang in langs:
            p = d / f"{s['id']}_{lang}.png"
            if not p.exists():
                continue
            base.append(_base_row(tag, s, lang, p, C.image_size(p)[0]))
    return base


def eval_preds(bundle, preds_dir, tag, scenes, device='cpu', langs=('zh', 'en'), batch=128):
    base = build_preds_base_rows(preds_dir, tag, scenes, langs=langs)
    if not base:
        return []
    preds = AM.classify_items(bundle, [b['image'] for b in base], device=device, batch=batch)
    return rows_from_predictions(preds, base)


def eval_targets(bundle, scenes, device='cpu', batch=128):
    base = []
    for s in scenes:
        p = C.target_path(s, 128)
        if not p.exists():
            p = C.target_path(s, 256)
        base.append(_base_row('real_targets', s, 'target', p, 128))
    preds = AM.classify_items(bundle, [b['image'] for b in base], device=device, batch=batch)
    return rows_from_predictions(preds, base)


def summarize_attr(rows, group_fields=('tag',), extra_fields=()):
    """Accuracy summary grouped by group_fields. Returns list of dicts."""
    out = []
    groups = {}
    for r in rows:
        key = tuple(r.get(f) for f in group_fields)
        groups.setdefault(key, []).append(r)
    for key, rs in groups.items():
        def acc(field):
            vals = [int(r[field]) for r in rs if r.get(field) is not None and r[field] != '']
            return round(float(np.mean(vals)), 4) if vals else None
        single = [r for r in rs if r['mode'] == 'single']
        pair = [r for r in rs if r['mode'] == 'pair']
        def accs(sub, field):
            vals = [int(r[field]) for r in sub if r.get(field) is not None and r[field] != '']
            return round(float(np.mean(vals)), 4) if vals else None
        row = {f: v for f, v in zip(group_fields, key)}
        row.update({
            'n': len(rs),
            'shape_acc': acc('shape_ok'), 'shape_single_acc': accs(single, 'shape_ok'),
            'shape_pair_any_acc': accs(pair, 'shape_any_ok'), 'shape_pair_left_acc': accs(pair, 'shape_left_ok'),
            'color_acc': acc('color_ok'), 'color_single_acc': accs(single, 'color_ok'),
            'color_pair_any_acc': accs(pair, 'color_any_ok'), 'color_pair_left_acc': accs(pair, 'color_left_ok'),
            'bg_acc': acc('bg_ok'), 'bg_single_acc': accs(single, 'bg_ok'), 'bg_pair_acc': accs(pair, 'bg_ok'),
            'count_acc': acc('count_ok'), 'count_single_acc': accs(single, 'count_ok'),
            'count_pair_acc': accs(pair, 'count_ok'),
        })
        for f in extra_fields:
            row[f] = rs[0].get(f)
        out.append(row)
    return out


def smoke_test():
    C.ensure_dirs()
    dev = C.setup_torch(threads=2, device='auto')
    bundle = AM.load_attr_classifiers(device=dev)
    scenes = C.load_scenes('test')
    rows = eval_targets(bundle, scenes, device=dev)
    summ = summarize_attr(rows)
    s = summ[0]
    print('[smoke:attr] real-test target classifier accuracy:', json.dumps(s, ensure_ascii=False))
    # single-object shape/colour accuracy is the meaningful held-out check; pair-scene semantic
    # accuracy is inherently lower because a full-image top-1 must pick one of two objects.
    ok = all((s.get(k) or 0) >= 0.9 for k in ('shape_single_acc', 'color_single_acc', 'bg_acc', 'count_acc'))
    print('[smoke:attr] PASS' if ok else '[smoke:attr] LOW/FAIL')
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['preds', 'targets'], default='preds')
    ap.add_argument('--preds-dir', default=str(C.PREDS_DIR))
    ap.add_argument('--tag', default='full')
    ap.add_argument('--scenes', default=str(C.DATA_DIR / 'scenes_test.jsonl'))
    ap.add_argument('--out', default=str(C.METRICS_DIR / 'attr.csv'))
    ap.add_argument('--langs', default='zh,en')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--classifier-dir', default=None)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    C.ensure_dirs()
    if args.smoke:
        return smoke_test()
    dev = C.setup_torch(threads=args.threads, device=args.device)
    bundle = AM.load_attr_classifiers(args.classifier_dir, device=dev)
    scenes = [json.loads(l) for l in Path(args.scenes).read_text(encoding='utf-8').splitlines() if l.strip()]
    if args.mode == 'targets':
        rows = eval_targets(bundle, scenes, device=dev)
        C.write_csv(args.out, ATTR_COLS, rows)
        for r in summarize_attr(rows):
            print('[attr] real_targets:', json.dumps(r, ensure_ascii=False))
    else:
        rows = eval_preds(bundle, args.preds_dir, args.tag, scenes, device=dev, langs=tuple(args.langs.split(',')))
        if not rows:
            print(f'[attr] no preds found under {args.preds_dir}/{args.tag}; writing empty CSV')
        C.write_csv(args.out, ATTR_COLS, rows)
        for r in summarize_attr(rows):
            print('[attr]', json.dumps(r, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())