#!/usr/bin/env python3
"""Record evaluation environment, versions and weight/data hashes -> analysis/eval_env.json."""
import argparse, json, os, platform, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C


def file_info(path, hash_file=True):
    p = Path(path)
    if not p.exists():
        return {'status': 'MISSING', 'path': str(p)}
    d = {'status': 'ok', 'path': str(p), 'bytes': p.stat().st_size}
    if hash_file:
        d['sha256'] = C.sha256_file(p)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', help='reuse sha256 from download_report when file size matches')
    args = ap.parse_args()
    C.ensure_dirs()
    ev = C.env_info()
    ev['cache_root'] = str(C.CACHE_DIR)
    ev['hf_endpoint'] = os.environ.get('HF_ENDPOINT', 'https://hf-mirror.com')
    ev['gpu_note'] = 'torch.cuda.is_available()=True on this host but the installed torch build (sm_75+) has no kernels for the MX250 (sm_61); harness probes a CUDA op and falls back to CPU. All reported eval numbers were computed on CPU.'
    report_path = C.CACHE_DIR / 'download_report.json'
    report = json.loads(report_path.read_text(encoding='utf-8')) if report_path.exists() else {}
    cached_sha = {}
    for k, v in (report.get('items') or {}).items():
        if isinstance(v, dict):
            for f in ([v] + list((v.get('files') or {}).values())):
                if isinstance(f, dict) and f.get('sha256'):
                    cached_sha[str(f.get('path', ''))] = f['sha256']
    def wi(path, **extra):
        p = Path(path)
        d = {'status': 'ok' if p.exists() else 'MISSING', 'path': str(p)}
        if p.exists():
            d['bytes'] = p.stat().st_size
            if args.quick and str(p) in cached_sha:
                d['sha256'] = cached_sha[str(p)]
            else:
                d['sha256'] = C.sha256_file(p)
        d.update(extra)
        return d
    weights = {
        'openai_clip_vit_base_patch32': wi(C.HF_CLIP_EN / 'pytorch_model.bin', purpose='English CLIPScore', source='https://hf-mirror.com/openai/clip-vit-base-patch32'),
        'chinese_clip_vit_base_patch16': wi(C.HF_CLIP_ZH / 'pytorch_model.bin', purpose='Chinese CLIPScore', source='https://hf-mirror.com/OFA-Sys/chinese-clip-vit-base-patch16'),
        'inception_v3_google_0cc3c7bd': wi(C.INCEPTION_FILE, purpose='standard FID (torchvision InceptionV3 IMAGENET1K_V1)', source='https://download.pytorch.org/models/inception_v3_google-0cc3c7bd.pth'),
        'alexnet_owt_7be5be79': wi(C.ALEXNET_FILE, purpose='LPIPS-Alex trunk (torchvision AlexNet IMAGENET1K_V1)', source='https://download.pytorch.org/models/alexnet-owt-7be5be79.pth'),
        'lpips_lin_v0.1_alex': wi(C.LPIPS_LIN, purpose='LPIPS-Alex linear layers', source='lpips pip package weights/v0.1/alex.pth'),
    }
    for k in ('openai_clip_vit_base_patch32', 'chinese_clip_vit_base_patch16'):
        d = Path(weights[k]['path']).parent if weights[k]['status'] == 'ok' else None
        if d and d.exists():
            weights[k]['config_sha256'] = C.sha256_file(d / 'config.json') if (d / 'config.json').exists() else None
            weights[k]['files'] = sorted(p.name for p in d.iterdir() if p.is_file())
    ev['weights'] = weights
    ev['download_report'] = str(report_path) if report_path.exists() else None
    ev['v4_reference'] = {
        'root': str(C.V4_ROOT),
        'binary': wi(C.V4_BIN, purpose='v4 alias CLI'),
        'aliases': wi(C.V4_ALIASES, purpose='v4 alias table'),
        'model64': wi(C.V4_MODELS / 'text_params64.bin', purpose='v4 64 model'),
        'labels': wi(C.V4_LABELS, purpose='v4 labels'),
    }
    ev['data'] = {}
    for name in ('vocab.json', 'scenes_train.jsonl', 'scenes_val.jsonl', 'scenes_test.jsonl'):
        ev['data'][name] = wi(C.DATA_DIR / name)
    for n in (128, 256):
        for split in ('train', 'val', 'test'):
            d = C.DATA_DIR / f'images{n}' / split
            ev['data'][f'images{n}/{split}'] = {'status': 'ok' if d.exists() else 'MISSING', 'n_png': len(list(d.glob('*.png'))) if d.exists() else 0}
    ev['classifiers'] = {}
    cm = C.ANALYSIS_DIR / 'classifier' / 'meta.json'
    if cm.exists():
        meta = json.loads(cm.read_text(encoding='utf-8'))
        ev['classifiers']['meta'] = str(cm)
        ev['classifiers']['meta_sha256'] = C.sha256_file(cm)
        ev['classifiers']['tasks'] = {t: {'val_acc': v.get('val_acc'), 'real_test': v.get('real_test'), 'sha256': v.get('sha256'), 'labels': v.get('labels')} for t, v in meta.get('tasks', {}).items()}
    ev['h1_artifacts'] = {}
    for p in sorted((C.H1_ROOT / 'infer_go' / 'models').glob('*.h1m')) if (C.H1_ROOT / 'infer_go' / 'models').exists() else []:
        ev['h1_artifacts'][p.name] = wi(p)
    for p in sorted((C.H1_ROOT / 'infer_go' / 'bin').glob('h1cli*')) if (C.H1_ROOT / 'infer_go' / 'bin').exists() else []:
        ev['h1_artifacts'][p.name] = wi(p)
    preds_dir = C.PREDS_DIR
    if preds_dir.exists():
        ev['preds'] = {p.name: {'n_png': len(list(p.glob('*.png')))} for p in sorted(preds_dir.iterdir()) if p.is_dir()}
    ev['analysis_scripts'] = {p.name: C.sha256_file(p) for p in sorted(C.ANALYSIS_DIR.glob('*.py'))}
    ev['generated_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    out = C.ANALYSIS_DIR / 'eval_env.json'
    out.write_text(json.dumps(ev, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[env] wrote {out}')
    for k, v in weights.items():
        print(f'  {k}: {v["status"]} {v.get("bytes", "")} {str(v.get("sha256", ""))[:16]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())