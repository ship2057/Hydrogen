#!/usr/bin/env python3
"""Shared paths, constants and utilities for the Hydrogen H1 evaluation harness.

Write scope: hydrogen_h1/analysis/**, hydrogen_h1/results/metrics/**, hydrogen_h1/results/blind_pack/**.
Read-only: data/**, results/preds/**, tesseract_img/** (never modify tesseract_img).
Eval-only pretrained weights live outside the repo in ~/.cache/hydrogen_eval.
"""
import csv, hashlib, json, math, os, random, subprocess, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]          # /home/ship-2057/dsh-space/tai
H1_ROOT = REPO_ROOT / 'hydrogen_h1'
ANALYSIS_DIR = H1_ROOT / 'analysis'
DATA_DIR = H1_ROOT / 'data'
RESULTS_DIR = H1_ROOT / 'results'
METRICS_DIR = RESULTS_DIR / 'metrics'
PREDS_DIR = RESULTS_DIR / 'preds'
BLIND_DIR = RESULTS_DIR / 'blind_pack'
WORK_DIR = ANALYSIS_DIR / 'work'
V4_ROOT = REPO_ROOT / 'tesseract_img'
V4_BIN = V4_ROOT / 'deploy' / 'bin' / 'imgclitext-alias-linux-amd64'
V4_MODELS = V4_ROOT / 'text_cond' / 'models'
V4_ALIASES = V4_ROOT / 'text_cond' / 'aliases.csv'
V4_LABELS = V4_ROOT / 'text_cond' / 'models' / 'labels.json'

CACHE_DIR = Path(os.environ.get('HYDROGEN_EVAL_CACHE', '/home/ship-2057/.cache/hydrogen_eval'))
HF_CLIP_EN = CACHE_DIR / 'hf' / 'openai__clip-vit-base-patch32'
HF_CLIP_ZH = CACHE_DIR / 'hf' / 'OFA-Sys__chinese-clip-vit-base-patch16'
INCEPTION_FILE = CACHE_DIR / 'torch' / 'inception_v3_google-0cc3c7bd.pth'
ALEXNET_FILE = Path.home() / '.cache' / 'torch' / 'hub' / 'checkpoints' / 'alexnet-owt-7be5be79.pth'
LPIPS_LIN = CACHE_DIR / 'lpips' / 'lpips_lin_v0.1_alex.pth'

# H1 concept vocab (mirrors data/vocab.json order; see DESIGN_H1.md sec.2).
SHAPES = ['circle', 'ring', 'square', 'triangle', 'diamond', 'star', 'heart', 'cross', 'plus', 'hexagon', 'stripes', 'checker', 'dots']
COLORS = ['red', 'blue', 'green', 'yellow', 'purple', 'orange', 'cyan', 'pink', 'white', 'black']
# v4 shared shape vocabulary: H1 shape -> v4 canonical label (38-label closed vocab; no 'star').
V4_SHARED = {
    'circle': '圆', 'ring': '圆环', 'square': '圆角方块', 'triangle': '三角', 'diamond': '菱形',
    'heart': '爱心', 'cross': '十字', 'plus': '加号', 'hexagon': '六边形',
    'stripes': '条纹', 'checker': '网格', 'dots': '圆点',
}
# H1 canonical short alias per shared shape (first zh alias / base en name in vocab).
H1_SHORT_ZH = {'circle': '圆', 'ring': '圆环', 'square': '方块', 'triangle': '三角', 'diamond': '菱形',
               'heart': '爱心', 'cross': '十字', 'plus': '加号', 'hexagon': '六边形',
               'stripes': '条纹', 'checker': '网格', 'dots': '圆点'}


def sha256_file(path, chunk=8 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_vocab():
    p = DATA_DIR / 'vocab.json'
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def load_scenes(split='test'):
    p = DATA_DIR / f'scenes_{split}.jsonl'
    if not p.exists():
        raise FileNotFoundError(f'missing {p}')
    scenes = [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines() if line.strip()]
    return scenes


def scenes_by_id(split='test'):
    return {s['id']: s for s in load_scenes(split)}


def target_path(scene, size):
    rel = scene['targets'][str(size)]
    p = H1_ROOT / rel
    return p


def prompt_map(scene):
    return {p['lang']: p['text'] for p in scene['prompts']}


def load_rgb(path):
    return Image.open(path).convert('RGB')


def load_rgb_array(path):
    return np.asarray(Image.open(path).convert('RGB'), dtype=np.uint8)


def pil_resize(img, size, resample=Image.BILINEAR):
    if img.size == (size, size):
        return img
    return img.resize((size, size), resample)


def resize_array(arr, size, resample=Image.BILINEAR):
    return np.asarray(pil_resize(Image.fromarray(arr, 'RGB'), size, resample))


def image_size(path):
    with Image.open(path) as im:
        return im.size


def write_csv(path, fieldnames, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def mean_sd(xs):
    xs = [float(x) for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    n = len(xs)
    if n == 0:
        return None, None, 0
    m = sum(xs) / n
    if n > 1:
        sd = (sum((x - m) ** 2 for x in xs) / (n - 1)) ** 0.5
    else:
        sd = 0.0
    return m, sd, n


def r4(x):
    return None if x is None else round(float(x), 4)


def r6(x):
    return None if x is None else round(float(x), 6)


def get_device(prefer='auto', min_free_mb=900):
    """Pick CUDA only when a GPU is present and has enough free memory (lead may be training)."""
    import torch
    if prefer == 'cpu':
        return 'cpu'
    if not torch.cuda.is_available():
        return 'cpu'
    try:
        free, total = torch.cuda.mem_get_info()
        free_mb = free / (1024 * 1024)
    except Exception:  # noqa: BLE001
        return 'cpu'
    if prefer != 'cuda' and free_mb < min_free_mb:
        return 'cpu'
    try:
        # Probe an actual CUDA op: this host's MX250 is sm_61 while the installed
        # torch build only ships sm_75+ kernels, so torch.cuda.is_available() is True
        # but kernels fail. Fall back to CPU on any failure.
        x = (torch.zeros(1, device='cuda') + 1.0).item()
    except Exception:  # noqa: BLE001
        return 'cpu'
    return 'cuda'


def setup_torch(threads=2, device='auto', min_free_mb=900):
    import torch
    torch.set_num_threads(int(threads))
    try:
        torch.set_num_interop_threads(1)
    except Exception:  # noqa: BLE001
        pass
    dev = get_device(device, min_free_mb=min_free_mb)
    return dev


def env_info(extra=None):
    import platform
    import torch, torchvision, transformers, scipy, PIL
    info = {
        'generated_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'python': sys.version.split()[0],
        'platform': platform.platform(),
        'torch': torch.__version__,
        'torchvision': torchvision.__version__,
        'transformers': transformers.__version__,
        'numpy': np.__version__,
        'scipy': scipy.__version__,
        'pillow': PIL.__version__,
        'cuda_available': torch.cuda.is_available(),
        'torch_num_threads': torch.get_num_threads(),
    }
    if extra:
        info.update(extra)
    return info


def rel_to_h1(path):
    try:
        return str(Path(path).resolve().relative_to(H1_ROOT))
    except Exception:  # noqa: BLE001
        return str(path)


def ensure_dirs():
    for d in (ANALYSIS_DIR, METRICS_DIR, BLIND_DIR, WORK_DIR):
        d.mkdir(parents=True, exist_ok=True)




# ---------------------------------------------------------------- image metrics
# RGB MSE = mean over H*W*3 of (pred-target)^2 on PNG/255 floats in [0,1]
# PSNR    = 10*log10(1/mse) (peak=1.0); mse==0 -> inf
# SSIM    = 11x11 Gaussian sigma=1.5 valid-conv per RGB channel, mean over channels,
#           C1=1e-4, C2=9e-4, (n-10)^2 windows (same definition as old tesseract tc_common.py).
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


def mse_rgb(a, b):
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return float(np.mean(d * d))


def psnr_from_mse(mse):
    if mse == 0.0:
        return float('inf')
    return float(10.0 * math.log10(1.0 / mse))


def ssim_rgb(pred, target):
    """11x11 Gaussian sigma=1.5 valid-conv SSIM on RGB float arrays in [0,1].

    Fast vectorised implementation with torch conv2d (groups=3, float32); cross-checked
    against the old tesseract tc_common.py float64 reference: |diff| < 2e-5.
    """
    import torch
    import torch.nn.functional as F
    global _SSIM_W_T
    if _SSIM_W_T is None:
        _SSIM_W_T = torch.tensor(_SSIM_W, dtype=torch.float32).view(1, 1, 11, 11).repeat(3, 1, 1, 1)
    W = _SSIM_W_T
    x = torch.from_numpy(np.ascontiguousarray(np.asarray(pred, dtype=np.float32))).permute(2, 0, 1).unsqueeze(0)
    y = torch.from_numpy(np.ascontiguousarray(np.asarray(target, dtype=np.float32))).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        mu_x = F.conv2d(x, W, groups=3); mu_y = F.conv2d(y, W, groups=3)
        sx2 = F.conv2d(x * x, W, groups=3) - mu_x * mu_x
        sy2 = F.conv2d(y * y, W, groups=3) - mu_y * mu_y
        sxy = F.conv2d(x * y, W, groups=3) - mu_x * mu_y
        c1 = 1e-4; c2 = 9e-4
        smap = ((2.0 * mu_x * mu_y + c1) * (2.0 * sxy + c2)) / ((mu_x * mu_x + mu_y * mu_y + c1) * (sx2 + sy2 + c2))
    return float(smap.mean().item())


def ssim_rgb_reference(pred, target):
    """Reference numpy/scipy implementation (slow; kept for cross-checks)."""
    from scipy.ndimage import correlate
    x = np.asarray(pred, dtype=np.float64); y = np.asarray(target, dtype=np.float64)
    vals = []
    for k in range(3):
        xc = x[:, :, k]; yc = y[:, :, k]
        mu_x = correlate(xc, _SSIM_W, mode='constant', cval=0.0)[5:-5, 5:-5]
        mu_y = correlate(yc, _SSIM_W, mode='constant', cval=0.0)[5:-5, 5:-5]
        sx2 = correlate(xc * xc, _SSIM_W, mode='constant', cval=0.0)[5:-5, 5:-5] - mu_x * mu_x
        sy2 = correlate(yc * yc, _SSIM_W, mode='constant', cval=0.0)[5:-5, 5:-5] - mu_y * mu_y
        sxy = correlate(xc * yc, _SSIM_W, mode='constant', cval=0.0)[5:-5, 5:-5] - mu_x * mu_y
        c1 = 1e-4; c2 = 9e-4
        smap = ((2.0 * mu_x * mu_y + c1) * (2.0 * sxy + c2)) / ((mu_x * mu_x + mu_y * mu_y + c1) * (sx2 + sy2 + c2))
        vals.append(float(np.mean(smap)))
    return float(sum(vals) / 3.0)


def pair_metrics_arrays(a_u8, b_u8):
    """MSE / PSNR / SSIM for two same-size uint8 RGB arrays."""
    a = np.asarray(a_u8, dtype=np.float64) / 255.0
    b = np.asarray(b_u8, dtype=np.float64) / 255.0
    mse = mse_rgb(a, b)
    return mse, psnr_from_mse(mse), ssim_rgb(a, b)


def pair_metrics_paths(img_a, img_b, size=None):
    """MSE / PSNR / SSIM; if size given, both images are bilinearly resized to (size,size)."""
    a = load_rgb_array(img_a); b = load_rgb_array(img_b)
    if size is not None:
        a = resize_array(a, size); b = resize_array(b, size)
    elif a.shape != b.shape:
        b = resize_array(b, a.shape[0])
    return pair_metrics_arrays(a, b)


if __name__ == '__main__':
    ensure_dirs()
    print(json.dumps({'paths': {'h1': str(H1_ROOT), 'cache': str(CACHE_DIR), 'data': str(DATA_DIR)},
                      'scenes_test': len(load_scenes('test')) if (DATA_DIR / 'scenes_test.jsonl').exists() else None,
                      'env': env_info()}, ensure_ascii=False, indent=2))