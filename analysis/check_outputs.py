#!/usr/bin/env python3
"""Self-check of eval deliverables (no heavy compute): verifies required CSVs/README/blind pack,
no NaN/out-of-range values, v4 read-only integrity, and explicit UNRUN declarations.

Usage: python3 analysis/check_outputs.py [--metrics-dir ...] [--blind-dir ...]
"""
import argparse, json, math, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C

REQUIRED = ['main.csv', 'per_variant.csv', 'per_concept.csv', 'per_language.csv', 'v4_compare.csv',
            'fid.csv', 'clip.csv', 'attr.csv', 'lpips.csv', 'README.md']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--metrics-dir', default=str(C.METRICS_DIR))
    ap.add_argument('--blind-dir', default=str(C.BLIND_DIR))
    args = ap.parse_args()
    md = Path(args.metrics_dir); bd = Path(args.blind_dir)
    checks = []
    def chk(name, ok, detail=''):
        checks.append((name, bool(ok), detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    # 1) required files
    for f in REQUIRED:
        p = md / f
        chk(f'exists:{f}', p.exists() and p.stat().st_size > 0, f'{(p.stat().st_size if p.exists() else 0)} bytes')
    # 2) per_variant tags / n_images
    pv = C.read_csv(md / 'per_variant.csv') if (md / 'per_variant.csv').exists() else []
    pv_map = {r['tag']: r for r in pv}
    chk('main_tags_present', 'full' in pv_map and 'full_256' in pv_map, f"tags={list(pv_map.keys())}")
    for t, r in pv_map.items():
        n = int(float(r['n_images'])); ne = int(float(r['n_expected']))
        if t in ('full', 'full_256'):
            ok_n = (n == ne == 600)
        else:
            ok_n = (150 <= n <= 300)
        chk(f'tag:{t}:n_images', ok_n, f'n={n} planned={ne} (size={r["size"]}, kind={r["kind"]})')
    # 3) value sanity
    bad = []
    for f in ('main.csv', 'per_variant.csv', 'per_language.csv', 'fid.csv', 'clip.csv', 'attr.csv', 'lpips.csv', 'per_concept.csv'):
        p = md / f
        if not p.exists():
            continue
        for i, r in enumerate(C.read_csv(p)):
            for k, v in r.items():
                if isinstance(v, str) and v.strip().lower() in ('nan', 'none'):
                    bad.append(f'{f}:{i}:{k}={v}')
    chk('no_nan_values', not bad, f'{len(bad)} bad cells' + (f' e.g. {bad[:5]}' if bad else ''))
    fid = C.read_csv(md / 'fid.csv') if (md / 'fid.csv').exists() else []
    fid_bad = [r['name'] for r in fid if r.get('status') == 'ok' and (r.get('fid') in (None, '') or float(r['fid']) < 0)]
    chk('fid_nonnegative', not fid_bad, f'{len([r for r in fid if r.get("status")=="ok"])} ok rows; bad={fid_bad}')
    clip = C.read_csv(md / 'clip.csv') if (md / 'clip.csv').exists() else []
    clip_bad = [r for r in clip if r.get('status') == 'ok' and (float(r['cosine']) < -1.0001 or float(r['cosine']) > 1.0001 or float(r['clipscore']) < 0 or float(r['clipscore']) > 2.5001)]
    chk('clip_range', not clip_bad, f'{len([r for r in clip if r.get("status")=="ok"])} ok rows; bad={len(clip_bad)}')
    attr = C.read_csv(md / 'attr.csv') if (md / 'attr.csv').exists() else []
    for f in ('shape_ok', 'color_ok', 'bg_ok', 'count_ok'):
        vals = [int(r[f]) for r in attr if r.get(f) not in (None, '')]
        chk(f'attr_{f}_binary', all(v in (0, 1) for v in vals), f'n={len(vals)} mean={sum(vals)/len(vals):.4f}' if vals else 'n=0')
    lp = C.read_csv(md / 'lpips.csv') if (md / 'lpips.csv').exists() else []
    lp_bad = [r for r in lp if r.get('status') == 'ok' and float(r['lpips']) < -1e-6]
    chk('lpips_nonnegative', not lp_bad, f'{len([r for r in lp if r.get("status")=="ok"])} ok rows; bad={len(lp_bad)}')
    # 4) v4 read-only
    evp = md / 'v4_evidence.json'
    if evp.exists():
        ev = json.loads(evp.read_text(encoding='utf-8'))
        chk('v4:tesseract_img_unchanged', ev.get('tesseract_img_unchanged') is True,
            f"n_files={ev.get('tesseract_img_before', {}).get('n_files')}; digest={str(ev.get('tesseract_img_before', {}).get('digest'))[:16]}")
        cap = ev.get('shared', {}).get('capability', {})
        chk('v4:capability_reject_all', cap.get('v4_rejected') == cap.get('n_probes') and cap.get('n_probes', 0) >= 6,
            f"v4 rejected {cap.get('v4_rejected')}/{cap.get('n_probes')}; H1 ok {cap.get('h1_ok')}/{cap.get('h1_tried')}")
        chk('v4:h1_cli_used', ev.get('h1', {}).get('source') == 'cli', f"h1={ev.get('h1', {})}")
    else:
        chk('v4:evidence', False, 'v4_evidence.json missing')
    # 5) attribute classifiers
    cm = C.ANALYSIS_DIR / 'classifier' / 'meta.json'
    if cm.exists():
        meta = json.loads(cm.read_text(encoding='utf-8'))
        for t in ('shape', 'objcolor', 'bgcolor', 'count'):
            tm = meta.get('tasks', {}).get(t, {})
            rt = tm.get('real_test', {})
            acc = rt.get('single_acc', rt.get('all_acc'))
            chk(f'classifier:{t}', tm.get('val_acc', 0) >= 0.9 and (acc is not None and acc >= 0.85),
                f"val={tm.get('val_acc')} real_test={rt}")
    else:
        chk('classifiers:meta', False, 'missing')
    # 6) blind pack
    hs = bd / 'HUMAN_EVAL_STATUS.json'
    if hs.exists():
        st = json.loads(hs.read_text(encoding='utf-8'))
        hb = st.get('human_blind_evaluation', {})
        chk('blind:human_UNRUN', hb.get('status') == 'UNRUN' and hb.get('ratings_collected') == 0, str(hb))
        for name, s in st.get('sets', {}).items():
            chk(f'blind:set:{name}', s.get('status') == 'sheets_ready_human_rating_UNRUN' and s.get('n_samples', 0) > 0,
                f"n={s.get('n_samples')} sheets={s.get('n_sheets')}")
        rt = bd / 'ratings_template.csv'
        if rt.exists():
            rows = C.read_csv(rt)
            fill_cols = ['prompt_match_1to5', 'target_match_1to5', 'visual_quality_1to5', 'ab_preference_A_B_tie', 'confidence_1to3', 'notes']
            filled = sum(1 for r in rows if any((r.get(c) or '').strip() for c in fill_cols))
            chk('blind:no_ratings_fabricated', filled == 0, f'{filled}/{len(rows)} rows with filled rating columns')
        sheets = list((bd / 'sheets').glob('*.png')) if (bd / 'sheets').exists() else []
        chk('blind:sheets_exist', len(sheets) > 0, f'{len(sheets)} PNG sheets')
        keys = list((bd / 'keys').glob('key_*.csv')) if (bd / 'keys').exists() else []
        chk('blind:keys_exist', len(keys) > 0, f'{[k.name for k in keys]}')
    else:
        chk('blind:status', False, 'HUMAN_EVAL_STATUS.json missing')
    # 7) README UNRUN mention
    rp = md / 'README.md'
    if rp.exists():
        txt = rp.read_text(encoding='utf-8')
        chk('readme:human_UNRUN', 'Human blind evaluation: UNRUN' in txt or 'HUMAN BLIND EVALUATION = UNRUN' in txt, 'contains UNRUN declaration')
        chk('readme:gpu_UNRUN', 'GPU/NPU' in txt and 'UNRUN' in txt, 'contains GPU/NPU UNRUN')
    # 8) eval_env
    ep = C.ANALYSIS_DIR / 'eval_env.json'
    if ep.exists():
        ev = json.loads(ep.read_text(encoding='utf-8'))
        w = ev.get('weights', {})
        allok = all(v.get('status') == 'ok' and v.get('sha256') for v in w.values())
        chk('eval_env:weights_ok', allok and len(w) == 5, f'{sum(1 for v in w.values() if v.get("status")=="ok")}/{len(w)} weights ok')
    else:
        chk('eval_env', False, 'missing')
    fails = [c for c in checks if not c[1]]
    print(f'\n== SUMMARY: {len(checks)-len(fails)} PASS / {len(fails)} FAIL ==')
    for n, _, d in fails:
        print(f'  FAIL {n}: {d}')
    return 0 if not fails else 1


if __name__ == '__main__':
    sys.exit(main())