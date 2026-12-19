#!/usr/bin/env python3
"""Post-run repair: LPIPS for tags affected by a mid-run preds-directory change.

Context: during the 23:21 run, results/preds/no_exec was deleted by a lead cleanup command at
~23:40 and restored byte-identically by lead before the repair (image metrics / attr / CLIP for
no_exec had already been computed from the original files). Also a 16-row LPIPS batch containing
no_exec rows failed, so 10 rows of no_comp_no_memory were collateral UNRUN. This script:
  * uses the restored results/preds/no_exec (verifies presence; if absent, regenerates via Go CLI
    -ablate no_exec into analysis/work/no_exec_restore/) and checks sha256 against the audited
    samples in verify/out/audit_preds_work/no_exec_*_zh.png,
  * recomputes LPIPS for no_exec (150) and no_comp_no_memory (150),
  * patches lpips.csv, lpips_summary.csv, per_variant.csv, per_language.csv,
  * writes analysis/work/no_exec_restore/RESTORE_INFO.json (make_readme adds a note when present).
"""
import argparse, json, shutil, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C
import eval_lpips


def run_h1_noexec(prompt, out_path, cli, model, workdir):
    out_path = Path(out_path).resolve(); out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    cmd = [str(cli), '-model', str(model), '-prompt', prompt, '-ablate', 'no_exec', '-seed', '0',
           '-out', str(out_path), '-json']
    r = subprocess.run(cmd, cwd=str(workdir), capture_output=True, text=True, timeout=120)
    ok = r.returncode == 0 and out_path.exists()
    if not ok:
        print(f'[fix] regenerate failed for {prompt!r}: {r.stderr[:200]}', flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--metrics-dir', default=str(C.METRICS_DIR))
    ap.add_argument('--preds-dir', default=str(C.PREDS_DIR))
    ap.add_argument('--threads', type=int, default=4)
    args = ap.parse_args()
    md = Path(args.metrics_dir); preds = Path(args.preds_dir)
    scenes = C.load_scenes('test'); by_id = {s['id']: s for s in scenes}
    ref_ids = sorted(p.stem.rsplit('_', 1)[0] for p in (preds / 'full_s750').glob('*_zh.png'))
    print(f'[fix] reference ablation scenes: {len(ref_ids)}', flush=True)
    work = C.ANALYSIS_DIR / 'work' / 'no_exec_restore'; work.mkdir(parents=True, exist_ok=True)
    src_dir = preds / 'no_exec'
    regen = False
    if not (src_dir.exists() and len(list(src_dir.glob('*.png'))) >= len(ref_ids)):
        regen = True
        src_dir = work
        cli = C.H1_ROOT / 'infer_go' / 'bin' / 'h1cli-linux-amd64'
        model = C.H1_ROOT / 'infer_go' / 'models' / 'h1_128.h1m'
        todo = [sid for sid in ref_ids if not (work / f'{sid}_zh.png').exists()]
        print(f'[fix] results/preds/no_exec missing -> regenerating {len(todo)} predictions via h1cli -ablate no_exec', flush=True)
        fails = 0
        for k, sid in enumerate(todo):
            if not run_h1_noexec(C.prompt_map(by_id[sid])['zh'], work / f'{sid}_zh.png', cli, model, '/tmp'):
                fails += 1
            if (k + 1) % 30 == 0:
                print(f'[fix] regenerated {k+1}/{len(todo)} (fails={fails})', flush=True)
        print(f'[fix] regeneration done: {len(todo)-fails}/{len(todo)} ok', flush=True)
    # verify regenerated no_exec against audited samples (if available)
    samples = sorted((C.H1_ROOT / 'verify' / 'out' / 'audit_preds_work').glob('no_exec_*_zh.png'))
    ver = []
    for s in samples:
        # audit sample names are no_exec_<scene>_zh.png; preds dir uses <scene>_zh.png
        p = src_dir / s.name.replace('no_exec_', '', 1)
        ver.append({'sample': s.name, 'restored_file': p.name, 'present': p.exists(),
                    'sha_equal': (p.exists() and C.sha256_file(p) == C.sha256_file(s)),
                    'sha256': (C.sha256_file(p) if p.exists() else None)})
    print('[fix] audit sample verification:', json.dumps(ver), flush=True)
    # recompute LPIPS for the two affected tags
    affected = ['no_exec', 'no_comp_no_memory']
    pairs = []
    for tag in affected:
        d = src_dir if tag == 'no_exec' else (preds / tag)
        for sid in ref_ids:
            p = d / f'{sid}_zh.png'
            if not p.exists():
                print(f'[fix] WARNING missing {p}', flush=True); continue
            tgt = C.target_path(by_id[sid], 128)
            pairs.append({'tag': tag, 'scene_id': sid, 'lang': 'zh', 'image': str(p), 'target': str(tgt),
                          'target_size': 128, 'subset': 0})
    print(f'[fix] recomputing LPIPS for {len(pairs)} pairs (threads={args.threads})', flush=True)
    new_rows = eval_lpips.score_pairs(pairs, device='cpu', threads=args.threads, batch=16)
    cols = ['tag', 'scene_id', 'lang', 'image', 'target', 'target_size', 'size', 'lpips', 'subset', 'status', 'error', 'resized_gen']
    old = C.read_csv(md / 'lpips.csv')
    kept = [r for r in old if r['tag'] not in affected]
    all_rows = kept + new_rows
    C.write_csv(md / 'lpips.csv', cols, all_rows)
    # rebuild lpips_summary
    from collections import defaultdict
    lp_ok = [r for r in all_rows if r.get('status') == 'ok']
    by_tag = defaultdict(list)
    for r in lp_ok: by_tag[r['tag']].append(r)
    summ = []
    import numpy as np
    for tag in sorted(by_tag):
        rs = by_tag[tag]
        vals = [float(r['lpips']) for r in rs]
        summ.append({'tag': tag, 'n': len(rs), 'lpips_mean': C.r4(float(np.mean(vals))),
                     'lpips_sd': C.r4(float(np.std(vals, ddof=1))) if len(vals) > 1 else None,
                     'lpips_median': C.r4(float(np.median(vals))),
                     'subset': int(any(int(r.get('subset', 0)) for r in rs))})
    C.write_csv(md / 'lpips_summary.csv', ['tag', 'n', 'lpips_mean', 'lpips_sd', 'lpips_median', 'subset'], summ)
    smap = {r['tag']: r for r in summ}
    # patch per_variant.csv
    pv = C.read_csv(md / 'per_variant.csv')
    for r in pv:
        if r['tag'] in affected and r['tag'] in smap:
            r['lpips_mean'] = smap[r['tag']]['lpips_mean']; r['n_lpips'] = smap[r['tag']]['n']; r['lpips_subset'] = smap[r['tag']]['subset']
            if r['tag'] == 'no_comp_no_memory':
                r['n_images'] = len(list((preds / 'no_comp_no_memory').glob('*.png')))
    C.write_csv(md / 'per_variant.csv', list(pv[0].keys()), pv)
    # patch per_language.csv
    pl = C.read_csv(md / 'per_language.csv')
    for r in pl:
        if r['tag'] in affected:
            rs = [x for x in lp_ok if x['tag'] == r['tag'] and x['lang'] == r['lang']]
            if rs:
                r['lpips_mean'] = C.r4(float(np.mean([float(x['lpips']) for x in rs])))
    C.write_csv(md / 'per_language.csv', list(pl[0].keys()), pl)
    info = {'schema': 'hydrogen_h1_lpips_restore_v1', 'regen': regen, 'source_dir': str(src_dir),
            'n_ref_scenes': len(ref_ids), 'audit_sample_check': ver,
            'affected_tags': affected, 'lpips_rows_recomputed': len(new_rows),
            'lpips_ok': sum(1 for r in new_rows if r.get('status') == 'ok'),
            'note': 'results/preds/no_exec was deleted by lead cleanup at ~23:40 and restored byte-identically before this repair; image metrics/attr/CLIP for no_exec were computed from the original files; LPIPS for no_exec and no_comp_no_memory recomputed from the restored files; no_comp_no_memory LPIPS recomputed in full to clear 16-row batch collateral.'}
    (work / 'RESTORE_INFO.json').write_text(json.dumps(info, ensure_ascii=False, indent=2))
    print('[fix] wrote RESTORE_INFO.json; patched lpips.csv/lpips_summary/per_variant/per_language', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())