#!/usr/bin/env python3
"""Read-only comparison against the old Tesseract-Img v4 (text_cond alias) baseline.

READ-ONLY GUARANTEE:
  * tesseract_img/** is never modified. v4 CLI is invoked with cwd = a temp dir under /tmp,
    explicit absolute -model/-aliases/-out paths, and the tesseract_img tree (paths,size,mtime)
    is snapshotted before and after; any change is reported as an integrity failure.
  * All generated images are written under results/metrics/v4_gen/ (eval-agent write scope).

Protocol (DESIGN_H1.md sec.4.3; confirmed by lead):
  1) Capability probes: colour / background / two-object / star prompts that v4's 38-label
     closed vocabulary rejects. Reports v4 rejection rate and H1 acceptance + generation.
  2) Shared-shape comparison: 12 shapes shared by v4 and H1 (H1 'star' is not in v4).
     Canonical shared prompts: zh '圆/圆环/方块/三角/菱形/爱心/十字/加号/六边形/条纹/网格/圆点',
     en 'circle/ring/square/triangle/diamond/heart/cross/plus/hexagon/stripes/checker/dots'.
     v4: 64x64, steps=8, temperature=1.0, seeds 42..46 per prompt (5 seeds; zh and en prompts
     resolve to the same canonical label so same-seed outputs are byte-identical - verified).
     H1: 128x128 deterministic (Go CLI, default settings) for the same prompts; bilinear down64.
     Real64 reference: color-omitted ('default') test targets 128->64 bilinear:
       - shared39: the 39 colour-omitted test scenes whose shape is v4-shared (primary reference)
       - default40: all 40 colour-omitted test scenes (includes H1-only 'star')
     Also evaluated on the actual colour-omitted test prompts using H1 test predictions
     (results/preds/full/<scene>_<lang>.png; 39 scenes x 2 langs = 78 shared prompts).
     Metrics: FID (v4-64 vs real64; H1-128down64 vs real64; H1-128 vs real128; split-half
     baseline), CLIPScore on the same prompt text, independent attribute classifiers (shape;
     colour/bg/count also reported where H1 semantics are defined = black/default/1),
     LPIPS / MSE / PSNR / SSIM paired by shape. Small-n caveat: real64 n=39/40.

Usage: python3 eval_v4_compare.py [--h1-cli PATH] [--h1-model PATH] [--device auto] [--threads 2]
"""
import argparse, hashlib, json, math, os, shutil, subprocess, sys, tempfile, time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C
import eval_clip
import eval_fid
import eval_lpips
import attr_model as AM

V4_GEN = C.METRICS_DIR / 'v4_gen'
V4_SEEDS = [42, 43, 44, 45, 46]
V4_STEPS = 8
V4_TEMP = 1.0

CAPABILITY_PROBES = [
    # (prompt, lang, note; all are valid H1 prompts, all outside v4's 38-label closed vocab)
    ('红色圆形', 'zh', 'colour + shape'),
    ('红色圆形在蓝色背景上', 'zh', 'colour + shape + background'),
    ('两个蓝色星形', 'zh', 'two objects + colour + shape'),
    ('红色圆形和蓝色三角', 'zh', 'two different objects'),
    ('红色圆环和蓝色三角', 'zh', 'two different objects (lead-listed probe)'),
    ('蓝色背景上的红色圆形', 'zh', 'background-first wording (H1 held-out template)'),
    ('红色圆形在左边', 'zh', 'colour + shape + position'),
    ('两个红色圆形', 'zh', 'two identical objects (count=2)'),
    ('星星', 'zh', 'star: outside v4 38-label vocab'),
    ('red circle', 'en', 'colour + shape'),
    ('red circle on blue background', 'en', 'colour + shape + background'),
    ('two blue stars', 'en', 'two objects + colour + shape'),
    ('red circle and blue triangle', 'en', 'two different objects'),
    ('red ring and blue triangle', 'en', 'two different objects'),
    ('on blue background, a red circle', 'en', 'background-first wording (H1 held-out template)'),
    ('red circle on the left', 'en', 'colour + shape + position'),
    ('two red circles', 'en', 'two identical objects (count=2)'),
    ('star', 'en', 'star: outside v4 38-label vocab'),
]


def snapshot_tree(root):
    root = Path(root)
    items = []
    for p in sorted(root.rglob('*')):
        if p.is_file():
            st = p.stat()
            items.append(f'{p.relative_to(root)}|{st.st_size}|{st.st_mtime_ns}')
    digest = hashlib.sha256('\n'.join(items).encode()).hexdigest()
    return {'root': str(root), 'n_files': len(items), 'digest': digest}


def parse_json_output(stdout, stderr):
    s = (stdout or '').strip()
    try:
        return json.loads(s)
    except Exception:  # noqa: BLE001
        pass
    for line in reversed(s.splitlines()):
        line = line.strip()
        if line.startswith('{') and line.endswith('}'):
            try:
                return json.loads(line)
            except Exception:  # noqa: BLE001
                continue
    return {'_raw_stdout': s[:500], '_raw_stderr': (stderr or '')[:500]}


def run_v4(label, out_path, workdir, size=64, seed=42, steps=V4_STEPS, temperature=V4_TEMP):
    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    cmd = [str(C.V4_BIN), '-model', str(C.V4_MODELS / f'text_params{size}.bin'),
           '-aliases', str(C.V4_ALIASES), '-label', label, '-seed', str(seed),
           '-steps', str(steps), '-temperature', str(temperature), '-out', str(out_path), '-json']
    r = subprocess.run(cmd, cwd=str(workdir), capture_output=True, text=True, timeout=180)
    d = parse_json_output(r.stdout, r.stderr)
    ok = bool(d.get('ok')) and r.returncode == 0 and out_path.exists()
    return {'ok': ok, 'rc': r.returncode, 'json': d, 'out': str(out_path) if out_path.exists() else None,
            'error': (d.get('error') if isinstance(d, dict) else None) or (None if ok else (r.stderr or r.stdout or '')[:300])}


def run_h1(prompt, out_path, h1_cli, h1_model, workdir):
    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    cmd = [str(h1_cli), '-model', str(h1_model), '-prompt', prompt, '-out', str(out_path), '-json']
    r = subprocess.run(cmd, cwd=str(workdir), capture_output=True, text=True, timeout=180)
    d = parse_json_output(r.stdout, r.stderr)
    ok = bool(d.get('ok')) and r.returncode == 0 and out_path.exists()
    return {'ok': ok, 'rc': r.returncode, 'json': d, 'out': str(out_path) if out_path.exists() else None,
            'error': (d.get('error') if isinstance(d, dict) else None) or (None if ok else (r.stderr or r.stdout or '')[:300])}


def find_h1_cli():
    b = C.H1_ROOT / 'infer_go' / 'bin'
    for name in ('h1cli-linux-amd64', 'h1cli', 'h1cli_linux_amd64'):
        p = b / name
        if p.exists() and os.access(p, os.X_OK):
            return p
    if b.exists():
        for p in sorted(b.iterdir()):
            nm = p.name.lower()
            if 'h1cli' in nm and 'linux' in nm and 'android' not in nm and os.access(p, os.X_OK):
                return p
    return None


def find_h1_model(size=128):
    d = C.H1_ROOT / 'infer_go' / 'models'
    if not d.exists():
        return None
    cands = sorted(d.glob('*.h1m'))
    for p in cands:
        if str(size) in p.name:
            return p
    return cands[0] if cands else None


def shared_prompts():
    out = []
    for shape in C.SHAPES:
        if shape not in C.V4_SHARED:
            continue
        out.append({'shape': shape, 'lang': 'zh', 'prompt': C.H1_SHORT_ZH[shape],
                    'v4_label': C.V4_SHARED[shape], 'seeds': V4_SEEDS})
        out.append({'shape': shape, 'lang': 'en', 'prompt': shape,
                    'v4_label': C.V4_SHARED[shape], 'seeds': V4_SEEDS})
    return out


def color_omitted_test_scenes():
    """Colour-omitted (default-colour, shape-only) single-object test scenes.

    Note: datagen leaves position=None for these (renderer treats None as center), so accept
    None or 'center'.
    """
    scenes = C.load_scenes('test')
    return [s for s in scenes if s.get('color_omitted') and s['mode'] == 'single'
            and not s.get('bg') and s.get('count', 1) == 1 and s.get('size', 'normal') in (None, 'normal')
            and s.get('position') in (None, 'center')]


def _gaussian_kernel():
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


_W = _gaussian_kernel()


def ssim_rgb(pred, target):
    """11x11 Gaussian sigma=1.5 valid-conv SSIM, mean over RGB channels (same as old tc_common)."""
    from scipy.ndimage import correlate
    x = np.asarray(pred, dtype=np.float64); y = np.asarray(target, dtype=np.float64)
    vals = []
    for k in range(3):
        xc = x[:, :, k]; yc = y[:, :, k]
        mu_x = correlate(xc, _W, mode='constant', cval=0.0)[5:-5, 5:-5]
        mu_y = correlate(yc, _W, mode='constant', cval=0.0)[5:-5, 5:-5]
        sx2 = correlate(xc * xc, _W, mode='constant', cval=0.0)[5:-5, 5:-5] - mu_x * mu_x
        sy2 = correlate(yc * yc, _W, mode='constant', cval=0.0)[5:-5, 5:-5] - mu_y * mu_y
        sxy = correlate(xc * yc, _W, mode='constant', cval=0.0)[5:-5, 5:-5] - mu_x * mu_y
        c1 = 1e-4; c2 = 9e-4
        smap = ((2.0 * mu_x * mu_y + c1) * (2.0 * sxy + c2)) / ((mu_x * mu_x + mu_y * mu_y + c1) * (sx2 + sy2 + c2))
        vals.append(float(np.mean(smap)))
    return float(sum(vals) / 3.0)


def pair_metrics(img_a, img_b, size):
    a = C.resize_array(C.load_rgb_array(img_a), size).astype(np.float64) / 255.0
    b = C.resize_array(C.load_rgb_array(img_b), size).astype(np.float64) / 255.0
    mse = float(np.mean((a - b) ** 2))
    psnr = float('inf') if mse == 0 else float(10.0 * math.log10(1.0 / mse))
    return mse, psnr, ssim_rgb(a, b)


def mean_metric(rows, field):
    vals = [float(r[field]) for r in rows if r.get(field) not in (None, '')]
    return round(float(np.mean(vals)), 4) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--h1-cli', default=None)
    ap.add_argument('--h1-model', default=None)
    ap.add_argument('--h1-source', choices=['auto', 'cli', 'none'], default='auto')
    ap.add_argument('--h1-preds-tag', default='full')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--out-dir', default=str(C.METRICS_DIR))
    ap.add_argument('--skip-fid', action='store_true')
    args = ap.parse_args()
    C.ensure_dirs()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    V4_GEN.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    work = Path(tempfile.mkdtemp(prefix='h1_v4_compare_', dir='/tmp'))
    snap_before = snapshot_tree(C.V4_ROOT)
    evidence = {'schema': 'hydrogen_h1_v4_compare_v2', 'started_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                'tesseract_img_before': snap_before, 'v4': {
                    'binary': str(C.V4_BIN), 'binary_sha256': C.sha256_file(C.V4_BIN),
                    'aliases': str(C.V4_ALIASES), 'aliases_sha256': C.sha256_file(C.V4_ALIASES),
                    'model64': str(C.V4_MODELS / 'text_params64.bin'),
                    'model64_sha256': C.sha256_file(C.V4_MODELS / 'text_params64.bin'),
                    'size': 64, 'steps': V4_STEPS, 'temperature': V4_TEMP, 'seeds': V4_SEEDS,
                    'cwd': str(work), 'note': 'v4 CLI run exclusively from /tmp with explicit absolute paths'}}
    print(f'[v4] workdir={work}', flush=True)

    # ---------- H1 CLI detection ----------
    h1_cli = Path(args.h1_cli) if args.h1_cli else find_h1_cli()
    h1_model = Path(args.h1_model) if args.h1_model else find_h1_model(128)
    use_h1 = args.h1_source != 'none' and h1_cli is not None and h1_model is not None and h1_cli.exists() and h1_model.exists()
    evidence['h1'] = {'cli': str(h1_cli) if h1_cli else None, 'model': str(h1_model) if h1_model else None,
                      'source': 'cli' if use_h1 else 'UNRUN',
                      'cli_sha256': C.sha256_file(h1_cli) if (h1_cli and h1_cli.exists()) else None,
                      'model_sha256': C.sha256_file(h1_model) if (h1_model and h1_model.exists()) else None}
    if not use_h1:
        print('[v4] WARNING: H1 CLI/model not available; direct H1 generations will be UNRUN', flush=True)

    # ---------- 1) capability probes ----------
    cap_dir = V4_GEN / 'capability'
    cap_dir.mkdir(parents=True, exist_ok=True)
    cap_rows = []
    print(f'[v4] capability probes: {len(CAPABILITY_PROBES)}', flush=True)
    for i, (prompt, lang, note) in enumerate(CAPABILITY_PROBES):
        v4_out = cap_dir / f'v4_{i:02d}_{lang}.png'
        v4r = run_v4(prompt, v4_out, work, size=64, seed=42)
        v4_err = ''
        if not v4r['ok']:
            err = v4r.get('error') or (v4r.get('json') or {}).get('error') or ''
            v4_err = str(err)[:300]
        h1r = None
        if use_h1:
            h1_out = cap_dir / f'h1_{i:02d}_{lang}.png'
            h1r = run_h1(prompt, h1_out, h1_cli, h1_model, work)
        row = {
            'probe': prompt, 'lang': lang, 'note': note,
            'v4_ok': int(v4r['ok']), 'v4_match_source': (v4r.get('json') or {}).get('match_source', ''),
            'v4_canonical': (v4r.get('json') or {}).get('canonical', ''),
            'v4_error': v4_err, 'v4_png': C.rel_to_h1(v4_out) if v4r['ok'] else '',
            'h1_ok': (int(h1r['ok']) if h1r is not None else ''),
            'h1_source': ('cli' if h1r is not None else 'UNRUN'),
            'h1_png': C.rel_to_h1(h1_out) if (h1r is not None and h1r['ok']) else '',
            'h1_error': (str(h1r.get('error') or '')[:200] if (h1r is not None and not h1r['ok']) else ''),
            'h1_ms_generate': ((h1r.get('json') or {}).get('ms_generate') if (h1r is not None and h1r['ok']) else ''),
            'h1_png_bytes': ((h1r.get('json') or {}).get('png_bytes') if (h1r is not None and h1r['ok']) else ''),
        }
        cap_rows.append(row)
        print(f"[v4] cap {i:02d} {prompt!r}: v4_ok={v4r['ok']} h1_ok={row['h1_ok']}", flush=True)
    cap_cols = ['probe', 'lang', 'note', 'v4_ok', 'v4_match_source', 'v4_canonical', 'v4_error', 'v4_png',
                'h1_ok', 'h1_source', 'h1_png', 'h1_error', 'h1_ms_generate', 'h1_png_bytes']
    C.write_csv(out_dir / 'v4_capability.csv', cap_cols, cap_rows)
    n_v4_rej = sum(1 for r in cap_rows if not r['v4_ok'])
    n_h1_ok = sum(1 for r in cap_rows if r['h1_ok'] == 1)
    n_h1_tried = sum(1 for r in cap_rows if r['h1_ok'] != '')

    # ---------- 2) shared-shape canonical prompts: v4 (5 seeds) + H1 direct ----------
    prompts = shared_prompts()
    shared_dir = V4_GEN / 'shared'
    shared_dir.mkdir(parents=True, exist_ok=True)
    h1_dir = V4_GEN / 'h1_shared'
    h1_dir.mkdir(parents=True, exist_ok=True)
    v4_imgs = {}; h1_imgs = {}; v4_first = {}; h1_down = {}
    print(f'[v4] shared prompts: {len(prompts)} x v4 {len(V4_SEEDS)} seeds at 64; H1 at 128', flush=True)
    for pr in prompts:
        shape, lang, prompt = pr['shape'], pr['lang'], pr['prompt']
        key = f'{shape}_{lang}'
        v4_imgs[key] = []
        for seed in pr['seeds']:
            outp = shared_dir / f'{shape}_{lang}_s{seed}.png'
            r = run_v4(prompt, outp, work, size=64, seed=seed)
            if r['ok']:
                v4_imgs[key].append(str(outp))
                evidence.setdefault('v4_shared', {})[f'{key}_s{seed}'] = {'canonical': (r.get('json') or {}).get('canonical'),
                                                                           'match_source': (r.get('json') or {}).get('match_source')}
        # first-seed image for per-prompt tables: seed 42 for both zh and en (same canonical->identical)
        v4_first[key] = str(shared_dir / f'{shape}_{lang}_s42.png') if (shared_dir / f'{shape}_{lang}_s42.png').exists() else (v4_imgs[key][0] if v4_imgs[key] else None)
        if use_h1:
            outp = h1_dir / f'{shape}_{lang}.png'
            r = run_h1(prompt, outp, h1_cli, h1_model, work)
            if r['ok']:
                h1_imgs[key] = str(outp)
                dp = h1_dir / f'{shape}_{lang}_down64.png'
                C.pil_resize(C.load_rgb(outp), 64, Image.BILINEAR).save(dp)
                h1_down[key] = str(dp)
        print(f"[v4] shared {key}: v4_ok={len(v4_imgs[key])}/{len(pr['seeds'])} h1={'ok' if key in h1_imgs else ('UNRUN' if not use_h1 else 'FAIL')}", flush=True)
    # zh/en duplicate check: same shape+seed with zh vs en prompt should be byte-identical
    dupe_ok, dupe_n = 0, 0
    for shape in C.V4_SHARED:
        for seed in V4_SEEDS:
            a = shared_dir / f'{shape}_zh_s{seed}.png'; b = shared_dir / f'{shape}_en_s{seed}.png'
            if a.exists() and b.exists():
                dupe_n += 1
                dupe_ok += int(C.sha256_file(a) == C.sha256_file(b))
    evidence['v4_zh_en_same_canonical_same_seed_identical'] = {'n': dupe_n, 'identical': dupe_ok}
    print(f'[v4] zh/en same-canonical same-seed byte-identical: {dupe_ok}/{dupe_n}', flush=True)

    # ---------- 3) real64 reference sets ----------
    all_co = color_omitted_test_scenes()
    co_shared = [s for s in all_co if s['objects'][0]['shape'] in C.V4_SHARED]
    real64_dir = V4_GEN / 'real64'
    real64_dir.mkdir(parents=True, exist_ok=True)
    def build_real(scenes, suffix):
        paths64, paths128, by_shape = [], [], {}
        for s in scenes:
            t128 = C.target_path(s, 128)
            if not t128.exists():
                t128 = C.target_path(s, 256)
            p64 = real64_dir / f"{s['id']}.png"
            if not p64.exists():
                C.pil_resize(C.load_rgb(t128), 64, Image.BILINEAR).save(p64)
            paths64.append(str(p64)); paths128.append(str(t128))
            sh = s['objects'][0]['shape']
            by_shape.setdefault(sh, []).append({'scene_id': s['id'], 'target64': str(p64), 'target128': str(t128)})
        return paths64, paths128, by_shape
    real64_shared, real128_shared, real_by_shape = build_real(co_shared, 'shared')
    real64_all, real128_all, _ = build_real(all_co, 'all')
    print(f'[v4] real64 shared n={len(real64_shared)}; default(all colour-omitted) n={len(real64_all)}', flush=True)

    # ---------- 3b) H1 test predictions for colour-omitted prompts ----------
    preds_dir = C.PREDS_DIR / args.h1_preds_tag
    pred_scenes = []  # (scene, lang, pred_path, target64, target128)
    pred64_dir = V4_GEN / 'h1_preds_down64'
    pred64_dir.mkdir(parents=True, exist_ok=True)
    for s in all_co:
        for lang in ('zh', 'en'):
            p = preds_dir / f"{s['id']}_{lang}.png"
            if not p.exists():
                continue
            t128 = C.target_path(s, 128)
            t64 = real64_dir / f"{s['id']}.png"
            dp = pred64_dir / f"{s['id']}_{lang}.png"
            if not dp.exists():
                C.pil_resize(C.load_rgb(p), 64, Image.BILINEAR).save(dp)
            pred_scenes.append({'scene': s, 'lang': lang, 'pred': str(p), 'pred64': str(dp), 'target64': str(t64), 'target128': str(t128)})
    pred_shared = [r for r in pred_scenes if r['scene']['objects'][0]['shape'] in C.V4_SHARED]
    evidence['h1_preds'] = {'dir': str(preds_dir), 'n_co_preds': len(pred_scenes), 'n_co_shared_preds': len(pred_shared),
                            'expected': len(all_co) * 2, 'missing': len(all_co) * 2 - len(pred_scenes)}
    print(f'[v4] H1 test preds for colour-omitted prompts: {len(pred_scenes)}/{len(all_co)*2} (shared: {len(pred_shared)})', flush=True)

    # ---------- 4) FID ----------
    fid_rows = []; fid_summary = {}
    fid_cols = ['name', 'status', 'fid', 'n_gen', 'n_real', 'feat_dim', 'resize', 'note']
    if not args.skip_fid and len(real64_shared) >= 2:
        dev = C.setup_torch(threads=args.threads, device=args.device, min_free_mb=900)
        model = eval_fid.load_inception(dev)
        fcache = {}
        def do_fid(name, gen_paths, real_paths, resize, cache_key, note):
            if len(gen_paths) < 2:
                fid_rows.append({'name': name, 'status': 'UNRUN', 'fid': None, 'n_gen': len(gen_paths), 'n_real': len(real_paths),
                                 'feat_dim': '', 'resize': resize, 'note': note + ' (insufficient images)'})
                fid_summary[name] = None
                return
            res = eval_fid.compute_fid(gen_paths, real_paths, device=dev, batch=32, resize=resize,
                                       model=model, feats_cache=fcache, cache_key=cache_key)
            fid_rows.append({'name': name, 'status': 'ok', 'fid': round(res['fid'], 4), 'n_gen': res['n_gen'],
                             'n_real': res['n_real'], 'feat_dim': res['feat_dim'], 'resize': resize, 'note': note})
            fid_summary[name] = round(res['fid'], 4)
            print(f'[v4][fid] {name}: {res["fid"]:.4f} (gen={res["n_gen"]}, real={res["n_real"]})', flush=True)
        # v4 unique images: zh prompts, seeds 42..46 -> 12 shapes x 5 = 60 unique (en duplicates verified)
        v4_unique = []
        for shape in C.V4_SHARED:
            for seed in V4_SEEDS:
                p = shared_dir / f'{shape}_zh_s{seed}.png'
                if p.exists():
                    v4_unique.append(str(p))
        do_fid('v4_64_5seed vs real64_shared39', v4_unique, real64_shared, 299, 'real64_shared39',
               'v4 64x64 outputs: 12 shared shapes x seeds 42-46 (60 unique; zh/en same canonical+seed are byte-identical); real = 39 colour-omitted shared-shape test targets 128->64 bilinear')
        do_fid('v4_64_5seed vs real64_default40', v4_unique, real64_all, 299, 'real64_default40',
               'same v4 60 images vs all 40 colour-omitted (default) test targets 128->64 (includes H1-only star)')
        do_fid('v4_64_seed42 vs real64_shared39', [str(shared_dir / f'{sh}_zh_s42.png') for sh in C.V4_SHARED if (shared_dir / f'{sh}_zh_s42.png').exists()],
               real64_shared, 299, 'real64_shared39', 'v4 64x64 single seed 42 (12 images; very small n, descriptive only)')
        h1_down_canon = [h1_down[k] for k in [f"{pr['shape']}_{pr['lang']}" for pr in prompts] if h1_down.get(k)]
        do_fid('h1_128down64_canonical24 vs real64_shared39', h1_down_canon, real64_shared, 299, 'real64_shared39',
               'H1 direct 128 generations for the 24 canonical shared-shape prompts, bilinear down to 64; same real64 reference')
        h1_native_canon = [h1_imgs[k] for k in [f"{pr['shape']}_{pr['lang']}" for pr in prompts] if h1_imgs.get(k)]
        do_fid('h1_128_canonical24 vs real128_shared39', h1_native_canon, real128_shared, 299, 'real128_shared39',
               'H1 direct 128 generations for 24 canonical shared-shape prompts vs 39 colour-omitted shared-shape real targets at native 128')
        if pred_shared:
            do_fid('h1_128down64_preds78 vs real64_shared39', [r['pred64'] for r in pred_shared], real64_shared, 299, 'real64_shared39',
                   'H1 test preds (full tag) for the 78 colour-omitted shared-shape test prompts (39 scenes x zh/en), bilinear down to 64; same real64 reference')
        if pred_scenes:
            do_fid('h1_128down64_preds80 vs real64_default40', [r['pred64'] for r in pred_scenes], real64_all, 299, 'real64_default40',
                   'H1 test preds for all 80 colour-omitted test prompts (40 scenes x zh/en), down to 64; vs all 40 default-colour targets')
            do_fid('h1_128_preds80 vs real128_default40', [r['pred'] for r in pred_scenes], real128_all, 299, 'real128_default40',
                   'H1 test preds at native 128 vs all 40 default-colour real targets at 128')
        for tag, rp in (('shared39', real64_shared), ('default40', real64_all)):
            even = rp[0::2]; odd = rp[1::2]
            if len(even) >= 2 and len(odd) >= 2:
                res = eval_fid.compute_fid(even, odd, device=dev, batch=32, resize=299, model=model)
                nm = f'split_half_real64_{tag} (baseline)'
                fid_rows.append({'name': nm, 'status': 'ok', 'fid': round(res['fid'], 4), 'n_gen': res['n_gen'],
                                 'n_real': res['n_real'], 'feat_dim': res['feat_dim'], 'resize': 64,
                                 'note': 'finite-sample baseline: real64 targets split even vs odd; expected FID magnitude at n~20 vs 19'})
                fid_summary[nm] = round(res['fid'], 4)
                print(f'[v4][fid] {nm}: {res["fid"]:.4f}', flush=True)
        del model
        C.write_csv(out_dir / 'v4_fid.csv', fid_cols, fid_rows)
    else:
        fid_rows = [{'name': 'v4_compare_fid', 'status': 'UNRUN', 'fid': None, 'n_gen': '', 'n_real': '', 'feat_dim': '', 'resize': '', 'note': 'skipped or insufficient real targets'}]
        C.write_csv(out_dir / 'v4_fid.csv', fid_cols, fid_rows)

    # ---------- 5) CLIPScore ----------
    clip_pairs = []
    for pr in prompts:
        shape, lang, prompt = pr['shape'], pr['lang'], pr['prompt']
        key = f'{shape}_{lang}'
        if v4_first.get(key):
            clip_pairs.append({'method': 'v4_64_canonical', 'shape': shape, 'lang': lang, 'prompt': prompt, 'image': v4_first[key]})
        if h1_imgs.get(key):
            clip_pairs.append({'method': 'h1_128_direct', 'shape': shape, 'lang': lang, 'prompt': prompt, 'image': h1_imgs[key]})
        if h1_down.get(key):
            clip_pairs.append({'method': 'h1_128_down64_direct', 'shape': shape, 'lang': lang, 'prompt': prompt, 'image': h1_down[key]})
    for r in pred_scenes:
        s = r['scene']; lang = r['lang']; shape = s['objects'][0]['shape']
        prompt = C.prompt_map(s)[lang]
        clip_pairs.append({'method': 'h1_128_pred', 'shape': shape, 'lang': lang, 'prompt': prompt, 'image': r['pred'],
                           'scene_id': s['id']})
    # v4 on actual colour-omitted test prompts: run only if prompt resolves (else row will show rejection)
    v4_testprompt_dir = V4_GEN / 'testprompt'
    v4_testprompt_dir.mkdir(parents=True, exist_ok=True)
    v4_testprompt = {}
    for s in all_co:
        shape = s['objects'][0]['shape']
        if shape not in C.V4_SHARED:
            continue
        for lang in ('zh', 'en'):
            prompt = C.prompt_map(s)[lang]
            outp = v4_testprompt_dir / f"{s['id']}_{lang}.png"
            r = run_v4(prompt, outp, work, size=64, seed=42)
            v4_testprompt[(s['id'], lang)] = {'ok': r['ok'], 'image': str(outp) if r['ok'] else None,
                                              'error': (str(r.get('error') or '')[:200] if not r['ok'] else ''),
                                              'canonical': (r.get('json') or {}).get('canonical', '') if r['ok'] else ''}
            if r['ok']:
                clip_pairs.append({'method': 'v4_64_testprompt', 'shape': shape, 'lang': lang, 'prompt': prompt,
                                   'image': str(outp), 'scene_id': s['id']})
    clip_score_pairs = [{'image': p['image'], 'prompt': p['prompt'], 'lang': p['lang'], 'method': p['method'],
                         'shape': p['shape'], 'scene_id': p.get('scene_id', '')} for p in clip_pairs]
    if clip_score_pairs:
        clip_rows = eval_clip.score_pairs(clip_score_pairs, device=args.device, threads=args.threads, batch=16)
    else:
        clip_rows = []
    C.write_csv(out_dir / 'v4_clip.csv', ['method', 'shape', 'scene_id', 'lang', 'prompt', 'image', 'status', 'cosine', 'clipscore', 'encoder', 'error'], clip_rows)
    clip_summary = {}
    for m in sorted({r['method'] for r in clip_rows}):
        rs = [r for r in clip_rows if r['method'] == m and r.get('status') == 'ok']
        if rs:
            clip_summary[m] = {'n': len(rs), 'cos_mean': C.r4(float(np.mean([r['cosine'] for r in rs]))),
                               'clipscore_mean': C.r4(float(np.mean([r['clipscore'] for r in rs])))}
    print('[v4] clip summary:', json.dumps(clip_summary, ensure_ascii=False), flush=True)

    # ---------- 6) attribute classifiers ----------
    dev = C.setup_torch(threads=args.threads, device=args.device)
    bundle = AM.load_attr_classifiers(device=dev)
    attr_cols = ['method', 'shape', 'lang', 'prompt', 'image', 'shape_pred', 'shape_expected', 'shape_ok',
                 'color_pred', 'color_expected', 'color_ok', 'bg_pred', 'bg_expected', 'bg_ok',
                 'count_pred', 'count_expected', 'count_ok']

    def attr_rows_for(items):
        preds = AM.classify_items(bundle, [it['image'] for it in items], device=dev)
        out = []
        for k, it in enumerate(items):
            exp = it['expected']
            sp = preds['shape']['labels'][k]; cp = preds['objcolor']['labels'][k]
            bp = preds['bgcolor']['labels'][k]; np_ = preds['count']['labels'][k]
            out.append({
                'method': it['method'], 'shape': it['shape'], 'lang': it['lang'], 'prompt': it['prompt'], 'image': C.rel_to_h1(it['image']),
                'shape_pred': sp, 'shape_expected': exp['shape'], 'shape_ok': int(sp == exp['shape']) if exp['shape'] else '',
                'color_pred': cp, 'color_expected': exp['color'] or '',
                'color_ok': (int(cp == exp['color']) if exp['color'] else ''),
                'bg_pred': bp, 'bg_expected': exp['bg'] or '',
                'bg_ok': (int(bp == exp['bg']) if exp['bg'] else ''),
                'count_pred': np_, 'count_expected': exp['count'] or '',
                'count_ok': (int(np_ == exp['count']) if exp['count'] else ''),
            })
        return out

    def attr_summary(rows):
        out = {}
        for m in sorted({r['method'] for r in rows}):
            rs = [r for r in rows if r['method'] == m]
            def a(f):
                v = [int(r[f]) for r in rs if r[f] != '']
                return round(float(np.mean(v)), 4) if v else None
            d = {'n': len(rs), 'shape_acc': a('shape_ok'), 'color_acc': a('color_ok'), 'bg_acc': a('bg_ok'), 'count_acc': a('count_ok')}
            if m in ('v4_64_canonical', 'v4_64_testprompt'):
                d['color_pred_dist'] = dict(Counter(r['color_pred'] for r in rs))
                d['bg_pred_dist'] = dict(Counter(r['bg_pred'] for r in rs))
                d['count_pred_dist'] = dict(Counter(r['count_pred'] for r in rs))
            out[m] = d
        return out

    # 6a) canonical shared prompts: v4 seed42, H1 direct, H1 down64, real targets
    items = []
    for pr in prompts:
        shape, lang, prompt = pr['shape'], pr['lang'], pr['prompt']
        key = f'{shape}_{lang}'
        if v4_first.get(key):
            items.append({'method': 'v4_64_canonical', 'shape': shape, 'lang': lang, 'prompt': prompt, 'image': v4_first[key],
                          'expected': {'shape': shape, 'color': None, 'bg': None, 'count': None}})
        if h1_imgs.get(key):
            items.append({'method': 'h1_128_direct', 'shape': shape, 'lang': lang, 'prompt': prompt, 'image': h1_imgs[key],
                          'expected': {'shape': shape, 'color': 'black', 'bg': 'default', 'count': '1'}})
        if h1_down.get(key):
            items.append({'method': 'h1_128_down64_direct', 'shape': shape, 'lang': lang, 'prompt': prompt, 'image': h1_down[key],
                          'expected': {'shape': shape, 'color': 'black', 'bg': 'default', 'count': '1'}})
    for s in co_shared:
        t128 = C.target_path(s, 128)
        if not t128.exists():
            t128 = C.target_path(s, 256)
        items.append({'method': 'real_target_128', 'shape': s['objects'][0]['shape'], 'lang': 'target', 'prompt': '', 'image': str(t128),
                      'expected': {'shape': s['objects'][0]['shape'], 'color': 'black', 'bg': 'default', 'count': '1'}})
    attr_rows = attr_rows_for(items)
    C.write_csv(out_dir / 'v4_attr.csv', attr_cols, attr_rows)
    attr_sum = attr_summary(attr_rows)
    print('[v4] attr (canonical):', json.dumps(attr_sum, ensure_ascii=False), flush=True)

    # 6b) colour-omitted test prompts: H1 test preds, v4 test-prompt outputs, real targets
    items2 = []
    for r in pred_scenes:
        s = r['scene']; lang = r['lang']; shape = s['objects'][0]['shape']; prompt = C.prompt_map(s)[lang]
        items2.append({'method': 'h1_128_pred', 'shape': shape, 'lang': lang, 'prompt': prompt, 'image': r['pred'],
                       'expected': {'shape': shape, 'color': 'black', 'bg': 'default', 'count': '1'}})
        v4t = v4_testprompt.get((s['id'], lang))
        if v4t and v4t['ok']:
            items2.append({'method': 'v4_64_testprompt', 'shape': shape, 'lang': lang, 'prompt': prompt, 'image': v4t['image'],
                           'expected': {'shape': shape, 'color': None, 'bg': None, 'count': None}})
    for s in all_co:
        t128 = C.target_path(s, 128)
        if not t128.exists():
            t128 = C.target_path(s, 256)
        items2.append({'method': 'real_target_128', 'shape': s['objects'][0]['shape'], 'lang': 'target', 'prompt': '', 'image': str(t128),
                       'expected': {'shape': s['objects'][0]['shape'], 'color': 'black', 'bg': 'default', 'count': '1'}})
    attr_rows2 = attr_rows_for(items2)
    C.write_csv(out_dir / 'v4_attr_testprompts.csv', attr_cols, attr_rows2)
    attr_sum2 = attr_summary(attr_rows2)
    print('[v4] attr (colour-omitted test prompts):', json.dumps(attr_sum2, ensure_ascii=False), flush=True)

    # ---------- 7) paired LPIPS / MSE / PSNR / SSIM by shape ----------
    lp_pairs = []
    for s in co_shared:
        shape = s['objects'][0]['shape']; sid = s['id']
        t64 = real64_dir / f'{sid}.png'; t128 = C.target_path(s, 128)
        if not t128.exists():
            t128 = C.target_path(s, 256)
        v4_img = v4_first.get(f'{shape}_zh')
        h1d = h1_down.get(f'{shape}_zh')
        h1img = h1_imgs.get(f'{shape}_zh')
        if v4_img:
            lp_pairs.append({'pair_type': 'v4_64 vs real64', 'shape': shape, 'scene_id': sid, 'image': v4_img, 'target': str(t64)})
        if h1d:
            lp_pairs.append({'pair_type': 'h1_down64_direct vs real64', 'shape': shape, 'scene_id': sid, 'image': h1d, 'target': str(t64)})
        if h1img:
            lp_pairs.append({'pair_type': 'h1_128_direct vs real128', 'shape': shape, 'scene_id': sid, 'image': h1img, 'target': str(t128)})
        for r in pred_shared:
            if r['scene']['id'] == sid:
                lp_pairs.append({'pair_type': 'h1_down64_pred vs real64', 'shape': shape, 'scene_id': sid, 'image': r['pred64'], 'target': r['target64']})
                lp_pairs.append({'pair_type': 'h1_128_pred vs real128', 'shape': shape, 'scene_id': sid, 'image': r['pred'], 'target': str(t128)})
    lp_rows = eval_lpips.score_pairs(lp_pairs, device=args.device, threads=args.threads, batch=16) if lp_pairs else []
    for r in lp_rows:
        size = 128 if r['pair_type'].endswith('real128') else 64
        try:
            mse, psnr, ssim = pair_metrics(r['image'], r['target'], size)
        except Exception:  # noqa: BLE001
            mse = psnr = ssim = None
        r['mse'] = C.r6(mse); r['psnr'] = C.r4(psnr); r['ssim'] = C.r4(ssim)
    C.write_csv(out_dir / 'v4_lpips.csv',
                ['pair_type', 'shape', 'scene_id', 'image', 'target', 'lpips', 'mse', 'psnr', 'ssim', 'status', 'error', 'resized_gen'], lp_rows)
    lp_summary = {}
    for pt in sorted({r['pair_type'] for r in lp_rows}):
        rs = [r for r in lp_rows if r['pair_type'] == pt]
        lp_summary[pt] = {'n': len(rs), 'lpips_mean': mean_metric(rs, 'lpips'), 'mse_mean': mean_metric(rs, 'mse'),
                          'psnr_mean': mean_metric(rs, 'psnr'), 'ssim_mean': mean_metric(rs, 'ssim')}
    print('[v4] paired LPIPS summary:', json.dumps(lp_summary, ensure_ascii=False), flush=True)

    # ---------- 8) per-prompt comparison tables ----------
    clip_map = {(r['method'], r.get('scene_id', ''), r['shape'], r['lang']): r for r in clip_rows}
    attr_map = {(r['method'], r['shape'], r['lang']): r for r in attr_rows}
    cmp_rows = []
    for pr in prompts:
        shape, lang, prompt = pr['shape'], pr['lang'], pr['prompt']
        key = f'{shape}_{lang}'
        ca = clip_map.get(('v4_64_canonical', '', shape, lang), {})
        cb = clip_map.get(('h1_128_direct', '', shape, lang), {})
        cc = clip_map.get(('h1_128_down64_direct', '', shape, lang), {})
        av = attr_map.get(('v4_64_canonical', shape, lang), {})
        ah = attr_map.get(('h1_128_direct', shape, lang), {})
        cmp_rows.append({
            'shape': shape, 'lang': lang, 'prompt': prompt, 'v4_canonical': C.V4_SHARED[shape],
            'v4_ok': int(bool(v4_first.get(key))), 'v4_image': C.rel_to_h1(v4_first[key]) if v4_first.get(key) else '',
            'h1_ok': (int(bool(h1_imgs.get(key))) if use_h1 else ''),
            'h1_image': C.rel_to_h1(h1_imgs[key]) if h1_imgs.get(key) else '',
            'h1_down64_image': C.rel_to_h1(h1_down[key]) if h1_down.get(key) else '',
            'clip_v4_64': C.r4(ca.get('cosine')), 'clip_v4_64_score': C.r4(ca.get('clipscore')),
            'clip_h1_128': C.r4(cb.get('cosine')), 'clip_h1_128_score': C.r4(cb.get('clipscore')),
            'clip_h1_down64': C.r4(cc.get('cosine')), 'clip_h1_down64_score': C.r4(cc.get('clipscore')),
            'v4_shape_pred': av.get('shape_pred', ''), 'v4_shape_ok': av.get('shape_ok', ''),
            'v4_color_pred': av.get('color_pred', ''), 'v4_bg_pred': av.get('bg_pred', ''), 'v4_count_pred': av.get('count_pred', ''),
            'h1_shape_pred': ah.get('shape_pred', ''), 'h1_shape_ok': ah.get('shape_ok', ''),
            'h1_color_pred': ah.get('color_pred', ''), 'h1_color_ok': ah.get('color_ok', ''),
            'h1_bg_pred': ah.get('bg_pred', ''), 'h1_bg_ok': ah.get('bg_ok', ''),
            'h1_count_pred': ah.get('count_pred', ''), 'h1_count_ok': ah.get('count_ok', ''),
        })
    C.write_csv(out_dir / 'v4_compare.csv', list(cmp_rows[0].keys()), cmp_rows)

    # colour-omitted test prompts table (H1 test preds vs v4 canonical/test-prompt outputs)
    attr2_map = {(r['method'], r['shape'], r['lang']): r for r in attr_rows2}
    cmp2_rows = []
    for r in pred_scenes:
        s = r['scene']; lang = r['lang']; shape = s['objects'][0]['shape']; prompt = C.prompt_map(s)[lang]
        cb = clip_map.get(('h1_128_pred', s['id'], shape, lang), {})
        v4t = v4_testprompt.get((s['id'], lang), {})
        ca = clip_map.get(('v4_64_testprompt', s['id'], shape, lang), {})
        ah = attr2_map.get(('h1_128_pred', shape, lang), {})
        av = attr2_map.get(('v4_64_testprompt', shape, lang), {})
        cmp2_rows.append({
            'scene_id': s['id'], 'shape': shape, 'lang': lang, 'prompt': prompt,
            'v4_prompt_ok': int(bool(v4t.get('ok'))), 'v4_canonical': v4t.get('canonical', ''),
            'v4_error': v4t.get('error', ''),
            'v4_prompt_image': C.rel_to_h1(v4t['image']) if v4t.get('ok') else '',
            'v4_canonical_image': C.rel_to_h1(v4_first.get(f'{shape}_{lang}')) if v4_first.get(f'{shape}_{lang}') else '',
            'h1_pred_image': C.rel_to_h1(r['pred']), 'h1_down64_image': C.rel_to_h1(r['pred64']),
            'h1_ok': 1,
            'clip_v4_prompt_64': C.r4(ca.get('cosine')), 'clip_v4_prompt_64_score': C.r4(ca.get('clipscore')),
            'clip_h1_128': C.r4(cb.get('cosine')), 'clip_h1_128_score': C.r4(cb.get('clipscore')),
            'v4_shape_pred': av.get('shape_pred', ''), 'v4_shape_ok': av.get('shape_ok', ''),
            'h1_shape_pred': ah.get('shape_pred', ''), 'h1_shape_ok': ah.get('shape_ok', ''),
            'h1_color_pred': ah.get('color_pred', ''), 'h1_color_ok': ah.get('color_ok', ''),
            'h1_bg_pred': ah.get('bg_pred', ''), 'h1_bg_ok': ah.get('bg_ok', ''),
            'h1_count_pred': ah.get('count_pred', ''), 'h1_count_ok': ah.get('count_ok', ''),
        })
    if cmp2_rows:
        C.write_csv(out_dir / 'v4_compare_testprompts.csv', list(cmp2_rows[0].keys()), cmp2_rows)
    maybe = lambda x: C.r4(x)
    v4_tp_ok = sum(1 for r in cmp2_rows if r['v4_prompt_ok'])
    v4_tp_shape = [int(r['v4_shape_ok']) for r in cmp2_rows if r['v4_shape_ok'] != '']
    h1_tp_shape = [int(r['h1_shape_ok']) for r in cmp2_rows if r['h1_shape_ok'] != '']
    shared_sum = {
        'capability': {'n_probes': len(cap_rows), 'v4_rejected': n_v4_rej, 'v4_rejection_rate': round(n_v4_rej / max(1, len(cap_rows)), 4),
                       'h1_ok': n_h1_ok, 'h1_tried': n_h1_tried, 'h1_ok_rate': round(n_h1_ok / max(1, n_h1_tried), 4) if n_h1_tried else None},
        'shared_canonical': {'n_prompts': len(prompts), 'n_shapes': len(C.V4_SHARED),
                             'v4_images_total': sum(len(v) for v in v4_imgs.values()),
                             'v4_unique_images_for_fid': 60, 'h1_direct_images': len(h1_imgs),
                             'n_real_shared39': len(real64_shared), 'n_real_default40': len(real64_all)},
        'colour_omitted_test_prompts': {'n_scenes': len(all_co), 'n_prompts': len(all_co) * 2,
                                        'h1_preds_present': len(pred_scenes), 'v4_resolved': v4_tp_ok,
                                        'v4_resolution_rate': round(v4_tp_ok / max(1, len(cmp2_rows)), 4),
                                        'v4_shape_acc_on_resolved': round(float(np.mean(v4_tp_shape)), 4) if v4_tp_shape else None,
                                        'h1_shape_acc': round(float(np.mean(h1_tp_shape)), 4) if h1_tp_shape else None},
        'fid': fid_summary, 'clip': clip_summary, 'attr_canonical': attr_sum, 'attr_colour_omitted': attr_sum2,
        'lpips_paired': lp_summary, 'v4_zh_en_same_canonical_same_seed_identical': evidence['v4_zh_en_same_canonical_same_seed_identical'],
    }
    evidence['shared'] = shared_sum

    # ---------- 9) integrity + summary ----------
    snap_after = snapshot_tree(C.V4_ROOT)
    integrity_ok = snap_before['digest'] == snap_after['digest']
    evidence['tesseract_img_after'] = snap_after
    evidence['tesseract_img_unchanged'] = bool(integrity_ok)
    try:
        leftover = [p.name for p in work.iterdir()]
    except Exception:  # noqa: BLE001
        leftover = []
    evidence['v4_workdir_leftover_files'] = leftover
    evidence['elapsed_s'] = round(time.time() - t_start, 1)
    evidence['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    (out_dir / 'v4_evidence.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2))
    shutil.rmtree(work, ignore_errors=True)
    print(f'[v4] tesseract_img unchanged: {integrity_ok}; elapsed={evidence["elapsed_s"]}s', flush=True)
    if not integrity_ok:
        print('[v4] ERROR: tesseract_img tree changed during run!', flush=True)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())