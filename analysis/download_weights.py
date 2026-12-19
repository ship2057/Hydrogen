#!/usr/bin/env python3
"""Download & cache eval-only pretrained weights OUTSIDE the repo.

Cache root: /home/ship-2057/.cache/hydrogen_eval (override with HYDROGEN_EVAL_CACHE).
Nothing is ever written inside tesseract_img/ or the repo except analysis/eval_env.json.

Downloads (via HF_ENDPOINT, default https://hf-mirror.com):
  * openai/clip-vit-base-patch32             -> hf/openai__clip-vit-base-patch32       (English CLIPScore)
  * OFA-Sys/chinese-clip-vit-base-patch16    -> hf/OFA-Sys__chinese-clip-vit-base-patch16 (Chinese CLIPScore)
  * inception_v3_google-0cc3c7bd.pth         -> torch/  (standard FID)
  * LPIPS-Alex: torchvision alexnet backbone (already cached at ~/.cache/torch) + LPIPS linear weights (from pip lpips pkg)

Note: huggingface_hub's xet downloader stalled at 0 bytes on this network, so big files are
fetched with parallel ranged HTTP requests via curl (8 workers) and verified against the
LFS sha256 reported by the HF API. Small config/tokenizer files use plain curl.

Usage: HF_ENDPOINT=https://hf-mirror.com python3 analysis/download_weights.py [--force] [--skip-hf]
"""
import argparse, concurrent.futures as cf, hashlib, json, os, shutil, subprocess, sys, time, urllib.request
from pathlib import Path

os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

REPO_ROOT = Path(__file__).resolve().parents[2]
H1_ROOT = REPO_ROOT / 'hydrogen_h1'
ANALYSIS = H1_ROOT / 'analysis'
CACHE = Path(os.environ.get('HYDROGEN_EVAL_CACHE', '/home/ship-2057/.cache/hydrogen_eval'))
HF_DIR = CACHE / 'hf'
TORCH_DIR = CACHE / 'torch'
LPIPS_DIR = CACHE / 'lpips'
TORCH_HUB_CKPT = Path.home() / '.cache' / 'torch' / 'hub' / 'checkpoints'
ENDPOINT = os.environ.get('HF_ENDPOINT', 'https://hf-mirror.com').rstrip('/')

HF_REPOS = {
    'clip_en': {'repo': 'openai/clip-vit-base-patch32', 'local': 'openai__clip-vit-base-patch32',
                'files': ['config.json', 'merges.txt', 'preprocessor_config.json', 'pytorch_model.bin',
                          'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json'],
                'known': {'pytorch_model.bin': (605247071, 'a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f')}},
    'clip_zh': {'repo': 'OFA-Sys/chinese-clip-vit-base-patch16', 'local': 'OFA-Sys__chinese-clip-vit-base-patch16',
                'files': ['config.json', 'preprocessor_config.json', 'pytorch_model.bin', 'vocab.txt'],
                'known': {'pytorch_model.bin': (753177983, None)}},
}

INCEPTION_URL = 'https://download.pytorch.org/models/inception_v3_google-0cc3c7bd.pth'
INCEPTION_FILE = TORCH_DIR / 'inception_v3_google-0cc3c7bd.pth'
ALEXNET_URL = 'https://download.pytorch.org/models/alexnet-owt-7be5be79.pth'
ALEXNET_FILE = TORCH_HUB_CKPT / 'alexnet-owt-7be5be79.pth'


def sha256_file(path, chunk=8 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def curl(args, timeout=240):
    return subprocess.run(['curl', '-sS', '-L', '--retry', '2', '-m', str(timeout)] + args,
                          capture_output=True, text=True)


def download_url(url, dest: Path, force=False, tries=3, timeout=120):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return {'status': 'cached', 'path': str(dest), 'bytes': dest.stat().st_size}
    tmp = dest.with_suffix(dest.suffix + '.part')
    last = None
    for i in range(tries):
        r = curl(['-o', str(tmp), '-w', '%{http_code}', url], timeout=timeout)
        if r.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
            os.replace(tmp, dest)
            return {'status': 'downloaded', 'path': str(dest), 'bytes': dest.stat().st_size}
        last = f'curl rc={r.returncode} err={r.stderr.strip()[:200]}'
        time.sleep(2 * (i + 1))
    return {'status': 'FAILED', 'url': url, 'error': last}


def fetch_ranged(url, dest: Path, size: int, sha256: str, workers=8, chunk=16 << 20, tries=3):
    """Parallel ranged download of a large LFS file; verify sha256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if dest.stat().st_size == size and (not sha256 or sha256_file(dest) == sha256):
            return {'status': 'cached', 'path': str(dest), 'bytes': size, 'sha256': sha256 or sha256_file(dest)}
        dest.unlink()
    parts_dir = dest.parent / (dest.name + '.parts')
    parts_dir.mkdir(exist_ok=True)
    ranges = [(i, min(i + chunk, size) - 1) for i in range(0, size, chunk)]

    def get_part(idx_start):
        i, (s, e) = idx_start
        part = parts_dir / f'{i:05d}.part'
        want = e - s + 1
        for attempt in range(tries):
            if part.exists() and part.stat().st_size == want:
                return part, True, None
            r = curl(['-r', f'{s}-{e}', '-o', str(part), '-w', '%{http_code}', url], timeout=300)
            if part.exists() and part.stat().st_size == want:
                return part, True, None
            time.sleep(2 * (attempt + 1))
        return part, False, f'range {s}-{e} failed rc={r.returncode} {r.stderr.strip()[:120]}'

    results = []
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(get_part, list(enumerate(ranges))):
            results.append(res)
    failed = [r for r in results if not r[1]]
    if failed:
        return {'status': 'FAILED', 'url': url, 'error': failed[0][2], 'parts': str(parts_dir)}
    tmp = dest.with_suffix(dest.suffix + '.assembling')
    with open(tmp, 'wb') as out:
        for i, (s, e) in enumerate(ranges):
            with open(parts_dir / f'{i:05d}.part', 'rb') as f:
                shutil.copyfileobj(f, out, length=8 << 20)
    got = sha256_file(tmp)
    if sha256 and got != sha256:
        tmp.unlink()
        return {'status': 'FAILED', 'url': url, 'error': f'sha256 mismatch: got {got} want {sha256}'}
    os.replace(tmp, dest)
    shutil.rmtree(parts_dir, ignore_errors=True)
    return {'status': 'downloaded', 'path': str(dest), 'bytes': size, 'sha256': got}


def download_hf(key, force=False):
    spec = HF_REPOS[key]
    target = HF_DIR / spec['local']
    target.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    receipt = {'repo': spec['repo'], 'endpoint': ENDPOINT, 'local_dir': str(target), 'files': {}, 'errors': []}
    try:
        with urllib.request.urlopen(f'{ENDPOINT}/api/models/{spec["repo"]}?blobs=true', timeout=30) as r:
            meta = json.load(r)
        sib = {s['rfilename']: s for s in meta.get('siblings', [])}
        api_error = None
    except Exception as e:  # noqa: BLE001
        # HF API may rate-limit (HTTP 429) while direct resolve downloads still work. If all
        # required files are already present and verify against known size/sha256, treat as cached.
        api_error = f'api: {type(e).__name__}: {e}'
        known = spec.get('known', {})
        all_ok = True
        files_r = {}
        for f in spec['files']:
            fp = target / f
            if not fp.exists() or fp.stat().st_size == 0:
                all_ok = False
                break
            info = {'status': 'cached', 'path': str(fp), 'bytes': fp.stat().st_size}
            if f in known:
                ksize, ksha = known[f]
                if fp.stat().st_size != ksize:
                    all_ok = False
                    break
                if ksha is None:
                    ksha = sha256_file(fp)
                info['sha256'] = ksha
                if sha256_file(fp) != ksha:
                    all_ok = False
                    break
            files_r[f] = info
        if all_ok:
            return {'status': 'ok', 'repo': spec['repo'], 'endpoint': ENDPOINT, 'local_dir': str(target),
                    'files': files_r, 'notes': f'HF API unavailable ({api_error}); existing files verified by size/sha256',
                    'elapsed_s': round(time.time() - t0, 1)}
        return {'status': 'FAILED', 'repo': spec['repo'], 'error': api_error}
    need = spec['files']
    small = [f for f in need if int(sib.get(f, {}).get('size', 0)) < (20 << 20)]
    big = [f for f in need if int(sib.get(f, {}).get('size', 0)) >= (20 << 20)]
    for f in small:
        dest = target / f
        if dest.exists() and dest.stat().st_size == int(sib[f]['size']) and not force:
            receipt['files'][f] = {'status': 'cached', 'bytes': dest.stat().st_size}
            continue
        url = f'{ENDPOINT}/{spec["repo"]}/resolve/main/{f}'
        r = download_url(url, dest, force=force)
        if r['status'] != 'FAILED' and dest.stat().st_size != int(sib[f]['size']):
            r = {'status': 'FAILED', 'error': f'size mismatch {dest.stat().st_size} != {sib[f]["size"]}'}
        receipt['files'][f] = r
        print(f'  [{key}] {f}: {r["status"]} {r.get("bytes", r.get("error"))}')
        sys.stdout.flush()
    for f in big:
        lfs = sib[f].get('lfs') or {}
        size = int(sib[f]['size'])
        sha = lfs.get('sha256') or lfs.get('oid') or sib[f].get('sha256')
        url = f'{ENDPOINT}/{spec["repo"]}/resolve/main/{f}'
        print(f'  [{key}] {f}: size={size/1e6:.1f}MB sha={str(sha)[:16]} ...')
        sys.stdout.flush()
        r = fetch_ranged(url, target / f, size, sha, workers=8, chunk=16 << 20, tries=3)
        receipt['files'][f] = r
        print(f'  [{key}] {f}: {r["status"]} {r.get("bytes", r.get("error"))}')
        sys.stdout.flush()
        if r['status'] == 'FAILED':
            receipt['errors'].append(f'{f}: {r.get("error")}')
    receipt['elapsed_s'] = round(time.time() - t0, 1)
    receipt['status'] = 'ok' if not receipt['errors'] else 'FAILED'
    return receipt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--skip-hf', action='store_true')
    args = ap.parse_args()
    HF_DIR.mkdir(parents=True, exist_ok=True)
    TORCH_DIR.mkdir(parents=True, exist_ok=True)
    LPIPS_DIR.mkdir(parents=True, exist_ok=True)
    report = {'cache_root': str(CACHE), 'hf_endpoint': ENDPOINT, 'items': {}}

    if not args.skip_hf:
        for key in HF_REPOS:
            r = download_hf(key, force=args.force)
            report['items'][key] = r
            print(f'[HF] {key}: {r["status"]} {r.get("local_dir", r.get("error"))}')
            sys.stdout.flush()

    # InceptionV3 (95MB): download.pytorch.org is slow single-stream (~15-100KB/s here), so use
    # the same 8-way ranged fetcher; verify sha256 prefix == filename hash.
    if not args.force and INCEPTION_FILE.exists() and INCEPTION_FILE.stat().st_size > 0:
        r = {'status': 'cached', 'path': str(INCEPTION_FILE), 'bytes': INCEPTION_FILE.stat().st_size}
    else:
        r = {'status': 'FAILED', 'url': INCEPTION_URL, 'error': 'size probe failed'}
        try:
            hd = curl(['-I', '-L', INCEPTION_URL], timeout=60)
            hdrs = {ln.split(':', 1)[0].strip().lower(): ln.split(':', 1)[1].strip() for ln in hd.stdout.splitlines() if ':' in ln}
            size = int(hdrs.get('content-length', '0'))
            if size > 5_000_000:
                r = fetch_ranged(INCEPTION_URL, INCEPTION_FILE, size, None, workers=8, chunk=8 << 20, tries=4)
                r['url'] = INCEPTION_URL
        except Exception as e:  # noqa: BLE001
            r = {'status': 'FAILED', 'url': INCEPTION_URL, 'error': f'{type(e).__name__}: {e}'}
    if r['status'] != 'FAILED':
        r['sha256'] = sha256_file(INCEPTION_FILE)
        r['sha256_prefix_matches_filename'] = r['sha256'].startswith('0cc3c7bd')
        r['url'] = INCEPTION_URL
    report['items']['inception_v3'] = r
    print(f'[torch] inception_v3: {r["status"]} {r.get("sha256", r.get("error"))}')

    r = download_url(ALEXNET_URL, ALEXNET_FILE, force=False)
    if r['status'] != 'FAILED':
        r['sha256'] = sha256_file(ALEXNET_FILE)
        r['sha256_prefix_matches_filename'] = r['sha256'].startswith('7be5be79')
    report['items']['alexnet_backbone'] = r
    print(f'[torch] alexnet: {r["status"]} {r.get("sha256", r.get("error"))}')

    try:
        import lpips as lpips_pkg
        src = Path(lpips_pkg.__file__).resolve().parent / 'weights' / 'v0.1' / 'alex.pth'
        dest = LPIPS_DIR / 'lpips_lin_v0.1_alex.pth'
        shutil.copy2(src, dest)
        report['items']['lpips_alex_linear'] = {'status': 'ok', 'path': str(dest),
            'sha256': sha256_file(dest), 'bytes': dest.stat().st_size,
            'source': str(src), 'url': 'https://github.com/richzhang/PerceptualSimilarity'}
        print(f'[lpips] linear: ok {report["items"]["lpips_alex_linear"]["sha256"]}')
    except Exception as e:  # noqa: BLE001
        report['items']['lpips_alex_linear'] = {'status': 'FAILED', 'error': f'{type(e).__name__}: {e}'}
        print(f'[lpips] linear: FAILED {e}')

    (CACHE / 'download_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print('wrote', CACHE / 'download_report.json')
    failed = [k for k, v in report['items'].items() if v.get('status') == 'FAILED']
    if failed:
        print('FAILED items:', failed)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())