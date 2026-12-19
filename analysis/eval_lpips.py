#!/usr/bin/env python3
"""LPIPS-Alex evaluation for Hydrogen H1 (paired generated vs target).

Protocol (matches the project precedent in tesseract_img/analysis/lpips_eval.py):
  * pip lpips (v0.1.4), LPIPS(net='alex', version='0.1', lpips=True, verbose=False)
  * backbone: torchvision AlexNet IMAGENET weights (alexnet-owt-7be5be79.pth, cached in
    ~/.cache/torch/hub/checkpoints); linear layers: lpips/weights/v0.1/alex.pth
  * PNG RGB 8-bit -> /255 -> float32 -> 2x-1, native resolution, no resize;
    distance(pred, target); LOWER is better; 0 = identical.
  * If generated/target sizes differ, the generated image is bilinearly resized to the
    target size and the row records resized_gen=1 (not expected for paired H1/v4 sets).
  * If the lpips package or weights are unavailable, rows are marked status='UNRUN'
    honestly (and a clearly labelled fallback proxy = MSE is written to proxy_mse).

Usage:
  python3 eval_lpips.py --preds-dir results/preds --tag full --out results/metrics/lpips.csv
  python3 eval_lpips.py --pairs-json pairs.json --out lpips.csv
  python3 eval_lpips.py --smoke
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C


def load_lpips(device='cpu'):
    import lpips
    net = lpips.LPIPS(net='alex', version='0.1', lpips=True, verbose=False)
    net.eval()
    return net.to(device)


def to_tensor(im):
    arr = np.asarray(im.convert('RGB'), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1) * 2.0 - 1.0


def load_pair(gen_item, tgt_item):
    g = gen_item if isinstance(gen_item, Image.Image) else C.load_rgb(gen_item)
    t = tgt_item if isinstance(tgt_item, Image.Image) else C.load_rgb(tgt_item)
    g = g.convert('RGB'); t = t.convert('RGB')
    resized = 0
    if g.size != t.size:
        g = g.resize(t.size, Image.BILINEAR)
        resized = 1
    return to_tensor(g), to_tensor(t), resized, t.size[0]


def score_pairs(pairs, device='auto', threads=2, batch=16, verbose=True):
    """pairs: [{image, target, tag, scene_id, lang, ...}] -> rows with lpips, status, error."""
    dev = C.setup_torch(threads=threads, device=device, min_free_mb=700)
    try:
        net = load_lpips(dev)
    except Exception as e:  # noqa: BLE001
        err = f'{type(e).__name__}: {e}'
        if verbose:
            print(f'[lpips] UNRUN: {err}', flush=True)
        rows = []
        for p in pairs:
            r = dict(p); r.update({'lpips': None, 'status': 'UNRUN', 'error': err, 'resized_gen': 0})
            try:
                a = np.asarray(C.load_rgb(p['image']).resize((64, 64)), dtype=np.float64) / 255.0
                b = np.asarray(C.load_rgb(p['target']).resize((64, 64)), dtype=np.float64) / 255.0
                r['proxy_mse'] = float(np.mean((a - b) ** 2))
            except Exception:  # noqa: BLE001
                r['proxy_mse'] = None
            rows.append(r)
        return rows
    t0 = time.time()
    rows = []
    with torch.no_grad():
        for i in range(0, len(pairs), batch):
            chunk = pairs[i:i + batch]
            try:
                gs, ts, rs = [], [], []
                for p in chunk:
                    g, t, rz, sz = load_pair(p['image'], p['target'])
                    gs.append(g); ts.append(t); rs.append((rz, sz))
                if len({tuple(g.shape) for g in gs}) == 1:
                    d = net(torch.stack(gs).to(dev), torch.stack(ts).to(dev))
                    vals = d.detach().float().cpu().view(-1).numpy()
                else:
                    vals = [float(net(g.unsqueeze(0).to(dev), t.unsqueeze(0).to(dev)).item()) for g, t in zip(gs, ts)]
                for p, v, (rz, sz) in zip(chunk, vals, rs):
                    r = dict(p)
                    r.update({'lpips': float(v), 'status': 'ok', 'error': '', 'resized_gen': rz, 'size': sz})
                    rows.append(r)
            except Exception as e:  # noqa: BLE001
                err = f'{type(e).__name__}: {e}'
                for p in chunk:
                    r = dict(p)
                    r.update({'lpips': None, 'status': 'UNRUN', 'error': err, 'resized_gen': 0})
                    rows.append(r)
    if verbose:
        ok = [r['lpips'] for r in rows if r['status'] == 'ok']
        print(f'[lpips] {len(ok)}/{len(rows)} ok on {dev} in {time.time()-t0:.1f}s' + (f'; mean={np.mean(ok):.4f}' if ok else ''), flush=True)
    del net
    if dev == 'cuda':
        torch.cuda.empty_cache()
    return rows


def build_pairs_from_preds(preds_dir, tag, scenes, langs=('zh', 'en')):
    pairs = []
    d = Path(preds_dir) / tag
    for s in scenes:
        for lang in langs:
            p = d / f"{s['id']}_{lang}.png"
            if not p.exists():
                continue
            sz = C.image_size(p)[0]
            tgt = C.target_path(s, 256 if sz == 256 else 128)
            if not tgt.exists():
                tgt = C.target_path(s, 128)
            pairs.append({'tag': tag, 'scene_id': s['id'], 'lang': lang, 'image': str(p),
                          'target': str(tgt), 'target_size': 256 if sz == 256 else 128})
    return pairs


def summarize(rows, group_key='tag'):
    out = []
    groups = {}
    for r in rows:
        groups.setdefault((r.get(group_key), r.get('lang'), r.get('size')), []).append(r)
    for (tag, lang, size), rs in groups.items():
        ok = [r['lpips'] for r in rs if r.get('status') == 'ok']
        m, sd, n = C.mean_sd(ok)
        out.append({'tag': tag, 'lang': lang, 'size': size, 'n': len(rs), 'n_ok': len(ok),
                    'status': 'ok' if len(ok) == len(rs) and n > 0 else ('UNRUN' if n == 0 else 'PARTIAL'),
                    'lpips_mean': C.r4(m), 'lpips_sd': C.r4(sd), 'lpips_median': C.r4(float(np.median(ok))) if ok else None})
    return out


def smoke_test():
    C.ensure_dirs()
    d = C.WORK_DIR / 'smoke_lpips'
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    a = C.load_rgb_array(C.DATA_DIR / 'images128' / 'train' / 't0000.png') if (C.DATA_DIR / 'images128' / 'train' / 't0000.png').exists() else (rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
    b = np.clip(a.astype(np.int16) + rng.integers(-40, 41, size=a.shape), 0, 255).astype(np.uint8)
    Image.fromarray(a).save(d / 'a.png')
    Image.fromarray(b).save(d / 'b.png')
    pairs = [
        {'image': str(d / 'a.png'), 'target': str(d / 'a.png'), 'tag': 'smoke', 'lang': 'zh', 'scene_id': 'self'},
        {'image': str(d / 'b.png'), 'target': str(d / 'a.png'), 'tag': 'smoke', 'lang': 'zh', 'scene_id': 'diff'},
        {'image': str(d / 'a.png'), 'target': str(d / 'b.png'), 'tag': 'smoke', 'lang': 'zh', 'scene_id': 'rev'},
    ]
    rows = score_pairs(pairs, device='auto', threads=2)
    for r in rows:
        print(f"{r['scene_id']}: status={r['status']} lpips={r['lpips']} err={r['error'][:100]}")
    if any(r['status'] != 'ok' for r in rows):
        print('[smoke:lpips] UNRUN/FAIL (missing package or weights?)')
        return 1
    self_d, diff_d, rev_d = rows[0]['lpips'], rows[1]['lpips'], rows[2]['lpips']
    ok = abs(self_d) < 1e-6 and diff_d > 0.01 and abs(diff_d - rev_d) < 1e-3
    print(json.dumps({'self': self_d, 'diff': diff_d, 'rev': rev_d, 'sym_abs_diff': abs(diff_d - rev_d)}, indent=2))
    print('[smoke:lpips] PASS' if ok else '[smoke:lpips] FAIL')
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preds-dir', default=str(C.PREDS_DIR))
    ap.add_argument('--tag', default='full')
    ap.add_argument('--scenes', default=str(C.DATA_DIR / 'scenes_test.jsonl'))
    ap.add_argument('--pairs-json', default=None)
    ap.add_argument('--out', default=str(C.METRICS_DIR / 'lpips.csv'))
    ap.add_argument('--langs', default='zh,en')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    C.ensure_dirs()
    if args.smoke:
        return smoke_test()
    if args.pairs_json:
        pairs = json.loads(Path(args.pairs_json).read_text(encoding='utf-8'))
    else:
        scenes = [json.loads(l) for l in Path(args.scenes).read_text(encoding='utf-8').splitlines() if l.strip()]
        pairs = build_pairs_from_preds(args.preds_dir, args.tag, scenes, langs=tuple(args.langs.split(',')))
    print(f'[lpips] {len(pairs)} pairs', flush=True)
    rows = score_pairs(pairs, device=args.device, threads=args.threads, batch=args.batch)
    cols = ['tag', 'scene_id', 'lang', 'image', 'target', 'target_size', 'size', 'lpips', 'status', 'error', 'resized_gen', 'proxy_mse']
    C.write_csv(args.out, cols, rows)
    for r in summarize(rows):
        print(f"[lpips] {r['tag']} lang={r['lang']} size={r['size']} n={r['n_ok']}/{r['n']} status={r['status']} mean={r['lpips_mean']} median={r['lpips_median']}")
    return 0


if __name__ == '__main__':
    sys.exit(main())