#!/usr/bin/env python3
"""Standard FID evaluation for Hydrogen H1 using torchvision InceptionV3.

Implementation notes (documented in results/metrics/README.md):
  * Backbone: torchvision.models.inception_v3, weights IMAGENET1K_V1 =
    inception_v3_google-0cc3c7bd.pth (downloaded to ~/.cache/hydrogen_eval/torch).
  * torchvision's pretrained loader sets aux_logits=True and transform_input=True:
      - AuxLogits head is present in the checkpoint and must be loaded, but in eval()
        mode forward returns only the main branch; we set fc=Identity so the output is
        the 2048-d pool3 feature vector (Mixed_7c -> avgpool).
      - transform_input=True: the model itself expects ImageNet mean/std-normalized
        input and internally maps it to [-1,1] (the original TF-Inception convention).
  * Preprocess (standard pytorch-fid style): PNG -> RGB -> PIL bicubic resize 299x299
    (no crop) -> /255 -> normalize mean=(0.485,0.456,0.406) std=(0.229,0.224,0.225);
    NCHW float32.
  * FID = ||mu1-mu2||^2 + Tr(C1 + C2 - 2*sqrt(C1*C2)) with unbiased sample covariance
    (ddof=1) and scipy.linalg.sqrtm; eps=1e-6 diagonal fallback if sqrtm is non-finite.
  * Images may be paths or uint8 HWC RGB arrays (for in-memory downsampled sets).

Usage:
  python3 eval_fid.py --gen-dir A --real-dir B --out fid.csv --name my_fid
  python3 eval_fid.py --gen-list g.txt --real-list r.txt [--resize 64] --out fid.csv
  python3 eval_fid.py --smoke
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_inception(device='cpu'):
    from torchvision.models import inception_v3
    if not C.INCEPTION_FILE.exists():
        raise FileNotFoundError(f'missing {C.INCEPTION_FILE}')
    model = inception_v3(weights=None, aux_logits=True, init_weights=False, transform_input=True)
    sd = torch.load(str(C.INCEPTION_FILE), map_location='cpu', weights_only=True)
    model.load_state_dict(sd)
    model.fc = nn.Identity()
    model.eval()
    return model.to(device)


def _to_pil(item):
    if isinstance(item, Image.Image):
        return item.convert('RGB')
    if isinstance(item, np.ndarray):
        return Image.fromarray(item.astype(np.uint8), 'RGB')
    return C.load_rgb(item)


def preprocess(item, resize=299):
    # InceptionV3 requires 299x299. The `resize` argument is kept for API compatibility but
    # FID always resizes to 299 (standard pytorch-fid preprocessing); images of any native
    # size (64/128/256) are resized here.
    im = _to_pil(item)
    if im.size != (299, 299):
        im = im.resize((299, 299), Image.BICUBIC)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return torch.from_numpy(arr).permute(2, 0, 1)


def extract_features(items, model, device='cpu', batch=32, resize=299):
    feats = []
    with torch.no_grad():
        for i in range(0, len(items), batch):
            xb = torch.stack([preprocess(it, resize=resize) for it in items[i:i + batch]])
            xb = xb.to(device)
            f = model(xb)
            if isinstance(f, (tuple, list)):
                f = f[0]
            feats.append(f.float().cpu().numpy())
    if not feats:
        return np.zeros((0, 2048), dtype=np.float32)
    return np.concatenate(feats, 0)


def fid_stats(feats):
    feats = np.asarray(feats, dtype=np.float64)
    mu = feats.mean(axis=0)
    sigma = np.cov(feats, rowvar=False, ddof=1)
    return mu, sigma


def frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    from scipy.linalg import sqrtm
    mu1 = np.atleast_1d(np.asarray(mu1, dtype=np.float64))
    mu2 = np.atleast_1d(np.asarray(mu2, dtype=np.float64))
    sigma1 = np.atleast_2d(np.asarray(sigma1, dtype=np.float64))
    sigma2 = np.atleast_2d(np.asarray(sigma2, dtype=np.float64))
    diff = mu1 - mu2
    # scipy>=1.18: sqrtm(A) returns an ndarray and no longer accepts disp=; older versions
    # returned (result, error_estimate). Handle both.
    try:
        covmean = sqrtm(sigma1.dot(sigma2))
    except Exception:  # noqa: BLE001
        covmean = sqrtm((sigma1 + np.eye(sigma1.shape[0]) * eps).dot(sigma2 + np.eye(sigma2.shape[0]) * eps))
    if isinstance(covmean, tuple):
        covmean = covmean[0]
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = sqrtm((sigma1 + offset).dot(sigma2 + offset))
        if isinstance(covmean, tuple):
            covmean = covmean[0]
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2.0 * np.trace(covmean))


def compute_fid_from_features(f_gen, f_real):
    if len(f_gen) < 2 or len(f_real) < 2:
        raise ValueError(f'need >=2 samples per set, got gen={len(f_gen)} real={len(f_real)}')
    mu1, s1 = fid_stats(f_gen)
    mu2, s2 = fid_stats(f_real)
    # FID is a squared Wasserstein distance (>= 0); sqrtm rounding can give ~-1e-5 for
    # identical sets, so clamp tiny negatives to 0.
    return max(0.0, frechet_distance(mu1, s1, mu2, s2))


def compute_fid(gen_items, real_items, device='auto', threads=2, batch=32, resize=299,
                model=None, feats_cache=None, cache_key=None):
    """Compute FID between two sets (paths or uint8 arrays). Returns dict."""
    dev = C.setup_torch(threads=threads, device=device, min_free_mb=900) if model is None else device
    t0 = time.time()
    if model is None:
        model = load_inception(dev)
    if feats_cache is not None and cache_key is not None and cache_key in feats_cache:
        f_real = feats_cache[cache_key]
    else:
        f_real = extract_features(real_items, model, device=dev, batch=batch, resize=resize)
        if feats_cache is not None and cache_key is not None:
            feats_cache[cache_key] = f_real
    f_gen = extract_features(gen_items, model, device=dev, batch=batch, resize=resize)
    fid = compute_fid_from_features(f_gen, f_real)
    out = {'fid': fid, 'n_gen': len(gen_items), 'n_real': len(real_items), 'feat_dim': int(f_gen.shape[1]),
           'resize': resize, 'elapsed_s': round(time.time() - t0, 2)}
    return out


def smoke_test():
    C.ensure_dirs()
    d = C.WORK_DIR / 'smoke_fid'
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    # synthetic: two textured distributions; disjoint sets should give FID > 0, self FID = 0
    def make(n, base, seed):
        out = []
        r = np.random.default_rng(seed)
        for i in range(n):
            arr = np.full((64, 64, 3), base, dtype=np.float32)
            arr += r.normal(0, 12, size=(64, 64, 3))
            if base[0] > 128:
                arr[16:48, 16:48] = np.array([40, 96, 208]) + r.normal(0, 8, size=(32, 32, 3))
            else:
                arr[20:44, 20:44] = np.array([216, 52, 48]) + r.normal(0, 8, size=(24, 24, 3))
            out.append(np.clip(arr, 0, 255).astype(np.uint8))
        return out
    import torch as _t
    dev = C.setup_torch(threads=2, device='auto')
    model = load_inception(dev)
    A = make(12, np.array([232, 232, 232], dtype=np.float32), 1)
    B = make(12, np.array([60, 70, 90], dtype=np.float32), 2)
    fA = extract_features(A, model, device=dev, batch=8)
    fB = extract_features(B, model, device=dev, batch=8)
    fid_self = compute_fid_from_features(fA, fA)
    fid_cross = compute_fid_from_features(fA, fB)
    print(json.dumps({'feat_dim': int(fA.shape[1]), 'fid_self': round(fid_self, 6), 'fid_cross': round(fid_cross, 4), 'device': dev, 'finite': bool(np.isfinite(fA).all() and np.isfinite(fB).all())}, indent=2))
    ok = fA.shape[1] == 2048 and abs(fid_self) < 1e-3 and fid_cross > 0 and np.isfinite(fid_cross)
    print('[smoke:fid] PASS' if ok else '[smoke:fid] FAIL')
    return 0 if ok else 1


def _collect(dir_path=None, list_path=None):
    if list_path:
        return [l.strip() for l in Path(list_path).read_text(encoding='utf-8').splitlines() if l.strip()]
    exts = {'.png', '.jpg', '.jpeg', '.webp'}
    return sorted(str(p) for p in Path(dir_path).iterdir() if p.suffix.lower() in exts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gen-dir'); ap.add_argument('--gen-list')
    ap.add_argument('--real-dir'); ap.add_argument('--real-list')
    ap.add_argument('--name', default='fid')
    ap.add_argument('--resize', type=int, default=299, help='pre-resize before Inception (e.g. 64); default standard 299')
    ap.add_argument('--out', default=str(C.METRICS_DIR / 'fid.csv'))
    ap.add_argument('--append', action='store_true')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    C.ensure_dirs()
    if args.smoke:
        return smoke_test()
    gen = _collect(args.gen_dir, args.gen_list)
    real = _collect(args.real_dir, args.real_list)
    res = compute_fid(gen, real, device=args.device, threads=args.threads, batch=args.batch, resize=args.resize)
    row = {'name': args.name, 'status': 'ok', **res}
    print(json.dumps(row, indent=2))
    cols = ['name', 'status', 'fid', 'n_gen', 'n_real', 'feat_dim', 'resize', 'elapsed_s']
    old = C.read_csv(args.out) if (args.append and Path(args.out).exists()) else []
    old = [r for r in old if r.get('name') != args.name]
    C.write_csv(args.out, cols, old + [row])
    return 0


if __name__ == '__main__':
    sys.exit(main())