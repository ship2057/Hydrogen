#!/usr/bin/env python3
"""CLIPScore evaluation for Hydrogen H1 (and v4 images).

Protocol:
  * zh prompts  -> Chinese-CLIP (OFA-Sys/chinese-clip-vit-base-patch16)
  * en prompts  -> OpenAI CLIP (openai/clip-vit-base-patch32)
  * cosine similarity between L2-normalized image & text embeddings
  * CLIPScore = 2.5 * max(cos, 0)  (Hessel et al., 2021; CLIPScore: A Reference-free
    Evaluation Metric for Image Captioning); raw cosine is also reported.
  * The prompt text is used verbatim (no canonicalisation).

Usage (standalone on preds):
  python3 eval_clip.py --preds-dir results/preds --tag full --out results/metrics/clip.csv
  python3 eval_clip.py --pairs-json pairs.json --out out.csv   # [{image,prompt,lang,tag,scene_id}]
  python3 eval_clip.py --smoke                                  # synthetic smoke test
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C

CLIPSCORE_W = 2.5
ENCODERS = {'zh': 'Chinese-CLIP OFA-Sys/chinese-clip-vit-base-patch16',
            'en': 'OpenAI CLIP openai/clip-vit-base-patch32'}


def _as_tensor(x):
    if isinstance(x, torch.Tensor):
        return x
    for k in ('image_embeds', 'text_embeds', 'pooler_output', 'last_hidden_state', 'embeds'):
        v = x.get(k) if isinstance(x, dict) else getattr(x, k, None)
        if v is not None:
            if k == 'last_hidden_state':
                return v[:, 0]
            return v
    if isinstance(x, (tuple, list)) and len(x) > 0:
        return _as_tensor(x[0])
    raise TypeError(f'cannot extract embedding from {type(x)}')


def load_clip(kind):
    """Load Chinese-CLIP (zh) or OpenAI CLIP (en) from the offline cache only."""
    if kind == 'zh':
        from transformers import ChineseCLIPModel, ChineseCLIPProcessor
        d = C.HF_CLIP_ZH
        if not d.exists():
            raise FileNotFoundError(f'missing Chinese-CLIP cache {d}')
        model = ChineseCLIPModel.from_pretrained(str(d), local_files_only=True)
        proc = ChineseCLIPProcessor.from_pretrained(str(d), local_files_only=True)
    elif kind == 'en':
        from transformers import CLIPModel, CLIPProcessor
        d = C.HF_CLIP_EN
        if not d.exists():
            raise FileNotFoundError(f'missing OpenAI CLIP cache {d}')
        model = CLIPModel.from_pretrained(str(d), local_files_only=True)
        proc = CLIPProcessor.from_pretrained(str(d), local_files_only=True)
    else:
        raise ValueError(kind)
    model.eval()
    return model, proc


def encode_images(model, proc, paths, device='cpu', batch=16):
    feats = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            imgs = [C.load_rgb(p) for p in paths[i:i + batch]]
            inp = proc(images=imgs, return_tensors='pt')
            inp = {k: v.to(device) for k, v in inp.items()}
            f = _as_tensor(model.get_image_features(**inp)).float()
            feats.append(f.cpu())
    if not feats:
        return torch.zeros((0, 1))
    f = torch.cat(feats, 0)
    return torch.nn.functional.normalize(f, dim=-1)


def encode_texts(model, proc, texts, device='cpu', batch=16):
    feats = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            inp = proc(text=texts[i:i + batch], return_tensors='pt', padding=True, truncation=True)
            inp = {k: v.to(device) for k, v in inp.items() if isinstance(v, torch.Tensor)}
            f = _as_tensor(model.get_text_features(**inp)).float()
            feats.append(f.cpu())
    if not feats:
        return torch.zeros((0, 1))
    f = torch.cat(feats, 0)
    return torch.nn.functional.normalize(f, dim=-1)


def score_pairs(pairs, device='auto', threads=2, batch=16, verbose=True):
    """pairs: list of dicts with keys image, prompt, lang (+ optional tag,scene_id,...).

    Returns new list of dicts with cosine, clipscore, status, encoder, error.
    If weights/encoders are unavailable the rows are marked status='UNRUN'.
    """
    dev = C.setup_torch(threads=threads, device=device, min_free_mb=900)
    rows = []
    for lang in ('zh', 'en'):
        idx = [i for i, p in enumerate(pairs) if p.get('lang') == lang]
        if not idx:
            continue
        try:
            t0 = time.time()
            model, proc = load_clip(lang)
            model = model.to(dev)
            images = [str(pairs[i]['image']) for i in idx]
            texts = [pairs[i]['prompt'] for i in idx]
            ie = encode_images(model, proc, images, device=dev, batch=batch)
            te = encode_texts(model, proc, texts, device=dev, batch=batch)
            cos = (ie * te).sum(dim=-1).numpy()
            if verbose:
                print(f'[clip:{lang}] {len(idx)} pairs on {dev} in {time.time()-t0:.1f}s; mean cos={cos.mean():.4f}', flush=True)
            del model
            if dev == 'cuda':
                torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            err = f'{type(e).__name__}: {e}'
            if verbose:
                print(f'[clip:{lang}] UNRUN: {err}', flush=True)
            for i in idx:
                r = dict(pairs[i])
                r.update({'cosine': None, 'clipscore': None, 'status': 'UNRUN',
                          'encoder': ENCODERS[lang], 'error': err})
                rows.append(r)
            continue
        for k, i in enumerate(idx):
            r = dict(pairs[i])
            c = float(cos[k])
            r.update({'cosine': c, 'clipscore': CLIPSCORE_W * max(c, 0.0), 'status': 'ok',
                      'encoder': ENCODERS[lang], 'error': ''})
            rows.append(r)
    return rows


def build_pairs_from_preds(preds_dir, tag, scenes, langs=('zh', 'en')):
    pairs = []
    d = Path(preds_dir) / tag
    for s in scenes:
        pm = C.prompt_map(s)
        for lang in langs:
            p = d / f"{s['id']}_{lang}.png"
            if not p.exists():
                continue
            pairs.append({'tag': tag, 'scene_id': s['id'], 'lang': lang, 'image': str(p),
                          'prompt': pm[lang]})
    return pairs


def summarize(rows, group_key='tag'):
    out = []
    groups = {}
    for r in rows:
        groups.setdefault((r.get(group_key), r.get('lang')), []).append(r)
    for (tag, lang), rs in groups.items():
        ok = [r for r in rs if r.get('status') == 'ok']
        cos = [r['cosine'] for r in ok]
        cs = [r['clipscore'] for r in ok]
        out.append({'tag': tag, 'lang': lang, 'n': len(rs), 'n_ok': len(ok),
                    'status': 'ok' if len(ok) == len(rs) and len(ok) > 0 else ('UNRUN' if len(ok) == 0 else 'PARTIAL'),
                    'cos_mean': C.r4(np.mean(cos)) if cos else None,
                    'cos_sd': C.r4(np.std(cos, ddof=1)) if len(cos) > 1 else None,
                    'clipscore_mean': C.r4(np.mean(cs)) if cs else None,
                    'clipscore_sd': C.r4(np.std(cs, ddof=1)) if len(cs) > 1 else None})
    return out


def smoke_test():
    """Synthetic smoke test: build a 2-color 64x64 image, check load + scoring; also check
    that a matching prompt scores higher than a mismatched one (sanity, not a benchmark)."""
    C.ensure_dirs()
    d = C.WORK_DIR / 'smoke_clip'
    d.mkdir(parents=True, exist_ok=True)
    # two simple synthetic images: red disc and blue disc
    import PIL.ImageDraw as ImageDraw
    for name, col in (('red', (216, 52, 48)), ('blue', (40, 96, 208))):
        im = Image.new('RGB', (64, 64), (232, 232, 232))
        dr = ImageDraw.Draw(im)
        dr.ellipse([10, 10, 54, 54], fill=col)
        im.save(d / f'{name}.png')
    pairs = [
        {'image': str(d / 'red.png'), 'prompt': '红色圆形', 'lang': 'zh', 'tag': 'smoke'}, 
        {'image': str(d / 'blue.png'), 'prompt': '红色圆形', 'lang': 'zh', 'tag': 'smoke'}, 
        {'image': str(d / 'red.png'), 'prompt': 'red circle', 'lang': 'en', 'tag': 'smoke'}, 
        {'image': str(d / 'blue.png'), 'prompt': 'red circle', 'lang': 'en', 'tag': 'smoke'}, 
    ]
    rows = score_pairs(pairs)
    for r in rows:
        print(f"{r['lang']} prompt={r['prompt']!r} img={Path(r['image']).name} status={r['status']} cos={r['cosine']} clipscore={r['clipscore']}")
    for lang in ('zh', 'en'):
        lr = [r for r in rows if r['lang'] == lang]
        if all(r['status'] == 'ok' for r in lr):
            match = next(r for r in lr if Path(r['image']).name == 'red.png')
            mism = next(r for r in lr if Path(r['image']).name == 'blue.png')
            ok = match['cosine'] > mism['cosine']
            print(f'[smoke:{lang}] matching prompt cos > mismatched: {ok} ({match["cosine"]:.4f} vs {mism["cosine"]:.4f})')
            if not ok:
                return 2
    C.write_csv(d / 'smoke_clip.csv', ['tag', 'lang', 'image', 'prompt', 'status', 'cosine', 'clipscore', 'encoder', 'error'], rows)
    return 0 if all(r['status'] == 'ok' for r in rows) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preds-dir', default=str(C.PREDS_DIR))
    ap.add_argument('--tag', default='full')
    ap.add_argument('--scenes', default=str(C.DATA_DIR / 'scenes_test.jsonl'))
    ap.add_argument('--pairs-json', default=None)
    ap.add_argument('--out', default=str(C.METRICS_DIR / 'clip.csv'))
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
    print(f'[clip] {len(pairs)} pairs; out={args.out}', flush=True)
    rows = score_pairs(pairs, device=args.device, threads=args.threads, batch=args.batch)
    cols = ['tag', 'scene_id', 'lang', 'image', 'prompt', 'status', 'cosine', 'clipscore', 'encoder', 'error']
    C.write_csv(args.out, cols, rows)
    for r in summarize(rows):
        print(f"[clip] {r['tag']} lang={r['lang']} n={r['n_ok']}/{r['n']} status={r['status']} cos={r['cos_mean']} clipscore={r['clipscore_mean']}")
    return 0 if any(r.get('status') == 'ok' for r in rows) or not rows else 0


if __name__ == '__main__':
    sys.exit(main())