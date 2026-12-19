#!/usr/bin/env python3
"""Train independent attribute classifiers (shape / object color / background color / count).

Protocol:
  * Training data: ONLY real training-split renders data/images128/train/<id>.png with labels
    parsed from data/scenes_train.jsonl. No generated images and no val/test images are used.
  * Input: 64x64 RGB [-1,1] (real 128 train targets bilinearly downscaled to 64). At evaluation
    every image (H1 128/256, v4 64, real targets) is likewise bilinearly resized to 64, so the
    independent classifiers are applied identically to all systems and v4's native 64 is not
    upsampled.
  * Model: small CNN from scratch (attr_model.AttrCNN, width=32, ~0.4M params).
  * Augmentation (train only): random shift +-4px, horizontal flip, random 48->64 downscale/upscale
    roundtrip, mild Gaussian blur, brightness/contrast/gain jitter (milder for colour tasks), noise.
  * Model selection: held-out 10% of train scenes (numeric id % 10 == 0); no test data used.
  * Final accuracy: evaluated on the REAL test targets data/images128/test (held-out (shape,color)
    pairs), never used for training or model selection.
  * Writes analysis/classifier/{task}.pt, meta.json, train_log_{task}.csv, confusion_{task}*.csv.

Usage: python3 train_attr_classifiers.py [--epochs 10] [--device auto] [--threads 2]
"""
import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C
import attr_model as AM

CLS_SIZE = 64


def load_images_resized(paths, size=CLS_SIZE, workers=6):
    def _ld(p):
        im = Image.open(p).convert('RGB')
        if im.size != (size, size):
            im = im.resize((size, size), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_ld, paths))


def gaussian_kernel(sigma=1.1, k=5):
    ax = np.arange(k, dtype=np.float32) - k // 2
    g = np.exp(-(ax ** 2) / (2 * sigma * sigma))
    g = g / g.sum()
    w = np.outer(g, g)
    w = torch.from_numpy(w).view(1, 1, k, k)
    return w.repeat(3, 1, 1, 1)  # depthwise: groups=3 at call site


def augment_batch(x_u8, task, gen, blur_k, device):
    """x_u8: (B,3,64,64) uint8 tensor on CPU -> augmented float (B,3,64,64) in [0,1] on device."""
    x = x_u8.to(device=device, dtype=torch.float32) / 255.0
    B, _, H, W = x.shape
    color_task = task in ('objcolor', 'bgcolor')
    pad = 4
    xp = F.pad(x, (pad, pad, pad, pad), mode='replicate')
    dy = torch.randint(-pad, pad + 1, (B,), generator=gen).to(device)
    dx = torch.randint(-pad, pad + 1, (B,), generator=gen).to(device)
    out = torch.empty_like(x)
    for b in range(B):
        iy = int(dy[b].item()) + pad; ix = int(dx[b].item()) + pad
        out[b] = xp[b, :, iy:iy + H, ix:ix + W]
    x = out
    fl = torch.rand(B, generator=gen).to(device) < 0.5
    if fl.any():
        x[fl] = torch.flip(x[fl], dims=[3])
    # background colour task: 'default' light grey (ring mean ~0.828) vs 'white' (ring mean
    # ~0.867) differ by only ~10/255, so jitter must be kept tight; the other tasks tolerate
    # stronger jitter.
    is_bg = task == 'bgcolor'
    ds_p = 0.10 if is_bg else 0.30
    bl_p = 0.10 if is_bg else 0.30
    # random 48->64 roundtrip (simulate mild resolution loss / generation blur)
    ds = torch.rand(B, generator=gen).to(device) < ds_p
    if ds.any():
        sub = F.interpolate(x[ds], size=(48, 48), mode='bilinear', align_corners=False)
        x[ds] = F.interpolate(sub, size=(H, W), mode='bilinear', align_corners=False)
    bl = torch.rand(B, generator=gen).to(device) < bl_p
    if bl.any():
        x[bl] = F.conv2d(x[bl], blur_k, padding=2, groups=3)
    if is_bg:
        gain = 0.97 + 0.06 * torch.rand(B, 1, 1, 1, generator=gen).to(device)
        bias = -0.008 + 0.016 * torch.rand(B, 1, 1, 1, generator=gen).to(device)
    elif color_task:
        gain = 0.93 + 0.14 * torch.rand(B, 1, 1, 1, generator=gen).to(device)
        bias = -0.025 + 0.05 * torch.rand(B, 1, 1, 1, generator=gen).to(device)
    else:
        gain = 0.88 + 0.24 * torch.rand(B, 1, 1, 1, generator=gen).to(device)
        bias = -0.05 + 0.10 * torch.rand(B, 1, 1, 1, generator=gen).to(device)
    x = x * gain + bias
    if not is_bg:
        cg = 0.98 + 0.04 * torch.rand(B, 3, 1, 1, generator=gen).to(device)
        m = (torch.rand(B, 1, 1, 1, generator=gen).to(device) < 0.5).float()
        x = x * (1 + m * (cg - 1))
    sig = (0.012 if is_bg else 0.035) * torch.rand(B, 1, 1, 1, generator=gen).to(device)
    x = x + torch.randn(x.shape, generator=gen, device=device) * sig
    return x.clamp(0.0, 1.0)


def eval_tensor(model, X_u8, device, batch=256):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_u8), batch):
            xb = X_u8[i:i + batch].to(device=device, dtype=torch.float32) / 255.0
            xb = xb * 2.0 - 1.0
            logits = model(xb)
            preds.extend(logits.argmax(dim=1).cpu().tolist())
    return np.asarray(preds, dtype=np.int64)


def confusion(y, preds, n_cls):
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for t, p in zip(y, preds):
        cm[int(t), int(p)] += 1
    return cm


def per_class_acc(cm):
    out = []
    for i in range(cm.shape[0]):
        tot = int(cm[i].sum())
        out.append({'n': tot, 'acc': round(float(cm[i, i]) / tot, 4) if tot else None})
    return out


def write_confusion(path, labels, cm):
    header = ['true\\pred'] + labels
    rows = []
    for i, lab in enumerate(labels):
        rows.append(dict(zip(header, [lab] + [int(v) for v in cm[i]])))
    C.write_csv(path, header, rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--out-dir', default=str(AM.CLASSIFIER_DIR))
    ap.add_argument('--tasks', default=','.join(AM.TASKS))
    ap.add_argument('--default-cap', type=int, default=0, help="bgcolor only: cap number of 'default' (bg=null) train scenes to this many (keeps all colour-bg scenes)")
    ap.add_argument('--meta-suffix', default='', help='suffix for meta file (parallel per-task runs)')
    ap.add_argument('--merge-meta', action='store_true', help='merge meta_*.json files in out-dir into meta.json')
    args = ap.parse_args()
    C.ensure_dirs()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    if args.merge_meta:
        metas = []
        for mf in sorted(out_dir.glob('meta_*.json')):
            metas.append(json.loads(mf.read_text(encoding='utf-8')))
        if not metas:
            print('[attr-train] no meta_*.json to merge', flush=True)
            return 1
        base = dict(metas[0])
        base['tasks'] = {}
        for m in metas:
            base['tasks'].update(m.get('tasks', {}))
        base['model'] = dict(base.get('model', {}))
        base['model']['params'] = {t: base['tasks'][t]['params'] for t in base['tasks']}
        base['tasks'] = {t: base['tasks'][t] for t in AM.TASKS if t in base['tasks']}
        base['created_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
        (out_dir / 'meta.json').write_text(json.dumps(base, ensure_ascii=False, indent=2))
        print(f'[attr-train] merged {len(metas)} meta files -> {out_dir}/meta.json; tasks={list(base["tasks"].keys())}', flush=True)
        return 0
    dev = C.setup_torch(threads=args.threads, device=args.device, min_free_mb=700)
    print(f'[attr-train] device={dev} threads={args.threads} epochs={args.epochs} input={CLS_SIZE}x{CLS_SIZE}', flush=True)

    train_scenes = C.load_scenes('train')
    test_scenes = C.load_scenes('test')
    train_png = [C.DATA_DIR / 'images128' / 'train' / f"{s['id']}.png" for s in train_scenes]
    test_png = [C.DATA_DIR / 'images128' / 'test' / f"{s['id']}.png" for s in test_scenes]
    missing_tr = [str(p) for p in train_png if not p.exists()]
    missing_te = [str(p) for p in test_png if not p.exists()]
    if missing_tr:
        print(f'[attr-train] ERROR: {len(missing_tr)} train images missing (first {missing_tr[:3]}); aborting', flush=True)
        return 1
    print(f'[attr-train] loading {len(train_png)} train images -> {CLS_SIZE}x{CLS_SIZE} ...', flush=True)
    t0 = time.time()
    tr_imgs = load_images_resized([str(p) for p in train_png])
    Xtr_all = torch.from_numpy(np.stack(tr_imgs, 0)).permute(0, 3, 1, 2).contiguous()
    del tr_imgs
    id_num = np.array([int(s['id'][1:]) for s in train_scenes])
    val_mask_all = (id_num % 10 == 0)
    have_test = len(missing_te) == 0
    if have_test:
        te_imgs = load_images_resized([str(p) for p in test_png])
        Xte = torch.from_numpy(np.stack(te_imgs, 0)).permute(0, 3, 1, 2).contiguous()
        del te_imgs
    else:
        print(f'[attr-train] WARNING: {len(missing_te)} test target images missing; real-test accuracy will be UNRUN', flush=True)
        Xte = None
    print(f'[attr-train] loaded in {time.time()-t0:.1f}s', flush=True)

    blur_k = gaussian_kernel().to(dev)
    meta = {
        'schema': 'hydrogen_h1_attr_classifiers_v2',
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'training_data': {'split': 'train', 'images': 'data/images128/train (bilinear to 64x64)', 'labels': 'data/scenes_train.jsonl',
                          'n_scenes': len(train_scenes), 'n_png': len(train_png),
                          'never_uses': ['generated images', 'val split', 'test split']},
        'input': f'{CLS_SIZE}x{CLS_SIZE} RGB [-1,1]; every evaluation image (H1 128/256, v4 64, real targets) is bilinearly resized to 64',
        'val_split': 'train scenes with numeric id % 10 == 0 (held out from training)',
        'test_split': 'real test targets data/images128/test (held-out (shape,color) pairs); never used for training/model selection',
        'model': {'arch': 'AttrCNN(width=32, AdaptiveAvgPool 2x2, fc128)', 'input': f'{CLS_SIZE}x{CLS_SIZE} RGB [-1,1]', 'params': None},
        'augmentation': 'shift +-4px (replicate pad), hflip p=0.5, 48<->64 bilinear roundtrip, gaussian blur sigma=1.1 5x5, gain/bias jitter, optional per-channel gain 0.98-1.02, gaussian noise; strengths: bgcolor mild (downscale/blur p=0.1, gain 0.97-1.03, bias +-0.008, noise<=0.012, no per-channel gain - needed to separate default grey from white), objcolor moderate (p=0.3, gain 0.93-1.07, bias +-0.025, noise<=0.035, per-channel 0.98-1.02), shape/count strong (p=0.3, gain 0.88-1.12, bias +-0.05, noise<=0.035)',
        'seed': args.seed, 'epochs': args.epochs, 'batch': args.batch, 'lr': args.lr, 'device': dev,
        'label_definitions': {
            'shape': '13 H1 shapes; single-object scenes; label=objects[0].shape',
            'objcolor': "10 H1 colors; single-object scenes; label=objects[0].color or 'black' if omitted (default black)",
            'bgcolor': "10 H1 colors + 'default' (bg null -> light-gray default)",
            'count': "visual object count '1'/'2': 2 if mode=='pair' or count==2 else 1 (pair scenes have data count=1 but 2 objects)",
        },
        'tasks': {},
    }

    for task in args.tasks.split(','):
        t_task = time.time()
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        gen = torch.Generator(device='cpu'); gen.manual_seed(args.seed + 17)
        labels = AM.label_space(task)
        lab2idx = {l: i for i, l in enumerate(labels)}
        idxs, ys = [], []
        for i, s in enumerate(train_scenes):
            lab = AM.label_for_task(s, task)
            if lab is None:
                continue
            idxs.append(i); ys.append(lab2idx[lab])
        idxs = np.asarray(idxs); ys = np.asarray(ys, dtype=np.int64)
        if task == 'bgcolor' and args.default_cap > 0:
            # keep all colour-background scenes; subsample 'default' (bg=null) scenes to reduce
            # training time while retaining every colour and a balanced default sample.
            def_idx = np.where(ys == lab2idx['default'])[0]
            keep_def, n_train_def = [], 0
            for k in def_idx:
                if val_mask_all[idxs[k]]:
                    keep_def.append(k)
                elif n_train_def < args.default_cap:
                    keep_def.append(k); n_train_def += 1
            keep = np.concatenate([np.where(ys != lab2idx['default'])[0], np.asarray(keep_def, dtype=np.int64)])
            keep = np.sort(keep)
            idxs = idxs[keep]; ys = ys[keep]
            print(f'[attr-train] bgcolor subsample: default train capped at {args.default_cap}; total={len(idxs)}', flush=True)
        is_val = val_mask_all[idxs]
        tr_sel = idxs[~is_val]; tr_y = ys[~is_val]
        va_sel = idxs[is_val]; va_y = ys[is_val]
        Xtr = Xtr_all[torch.from_numpy(tr_sel)]; Xva = Xtr_all[torch.from_numpy(va_sel)]
        cnt = np.bincount(tr_y, minlength=len(labels)).astype(np.float64)
        if task == 'bgcolor':
            # sqrt-balanced weights: default (78%) vs each colour (~2%); full balancing was
            # unstable for the subtle default-vs-white boundary, sqrt balancing works well.
            w = np.sqrt(cnt.sum() / (len(labels) * np.maximum(cnt, 1)))
            w = w / w.mean()
        else:
            w = np.where(cnt > 0, cnt.sum() / (len(labels) * np.maximum(cnt, 1)), 0.0)
        class_w = torch.tensor(w, dtype=torch.float32, device=dev) if task in ('bgcolor', 'count') else None
        print(f'[attr-train] task={task}: labels={len(labels)} train={len(tr_y)} val={len(va_y)} counts={cnt.astype(int).tolist()} class_w={None if class_w is None else np.round(w,2).tolist()}', flush=True)
        model = AM.AttrCNN(len(labels)).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)
        lossf = nn.CrossEntropyLoss(weight=class_w, label_smoothing=0.05)
        best_acc = -1.0; best_state = None; best_epoch = -1
        log_rows = []
        for ep in range(1, args.epochs + 1):
            model.train()
            perm = torch.randperm(len(tr_y), generator=gen).numpy()
            tot_loss = 0.0; tot_ok = 0; tot_n = 0
            for i in range(0, len(perm), args.batch):
                bi = perm[i:i + args.batch]
                xb = augment_batch(Xtr[torch.from_numpy(bi)], task, gen, blur_k, dev)
                yb = torch.from_numpy(tr_y[bi]).to(dev)
                xb = xb * 2.0 - 1.0
                opt.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = lossf(logits, yb)
                loss.backward()
                opt.step()
                tot_loss += float(loss.item()) * len(bi)
                tot_ok += int((logits.argmax(1) == yb).sum().item()); tot_n += len(bi)
            sched.step()
            va_pred = eval_tensor(model, Xva, dev)
            va_acc = float((va_pred == va_y).mean())
            log_rows.append({'epoch': ep, 'lr': round(float(opt.param_groups[0]['lr']), 6),
                             'train_loss': round(tot_loss / max(1, tot_n), 4), 'train_acc': round(tot_ok / max(1, tot_n), 4),
                             'val_acc': round(va_acc, 4)})
            print(f'[attr-train]   {task} ep{ep:02d} loss={tot_loss/max(1,tot_n):.4f} train_acc={tot_ok/max(1,tot_n):.4f} val_acc={va_acc:.4f}', flush=True)
            if va_acc > best_acc:
                best_acc = va_acc; best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        model.eval()
        C.write_csv(out_dir / f'train_log_{task}.csv', ['epoch', 'lr', 'train_loss', 'train_acc', 'val_acc'], log_rows)
        torch.save(best_state, str(out_dir / f'{task}.pt'))

        task_meta = {'labels': labels, 'n_train': int(len(tr_y)), 'n_val': int(len(va_y)),
                     'best_epoch': best_epoch, 'val_acc': round(float(best_acc), 4),
                     'params': AM.count_params(model), 'class_counts_train': cnt.astype(int).tolist(),
                     'confusion': {}, 'real_test': {}}
        if have_test:
            te_pred = eval_tensor(model, Xte, dev)
            if task in ('shape', 'objcolor'):
                sel_single = [i for i, s in enumerate(test_scenes) if s['mode'] == 'single']
                sel_pair = [i for i, s in enumerate(test_scenes) if s['mode'] == 'pair']
                y_single = np.array([lab2idx[AM.label_for_task(test_scenes[i], task)] for i in sel_single])
                p_single = te_pred[sel_single]
                acc_single = float((p_single == y_single).mean())
                cm = confusion(y_single, p_single, len(labels))
                any_ok, left_ok = [], []
                for i in sel_pair:
                    s = test_scenes[i]
                    if task == 'shape':
                        targs = [o['shape'] for o in s['objects']]
                    else:
                        targs = [o['color'] or 'black' for o in s['objects']]
                    tids = [lab2idx[t] for t in targs]
                    any_ok.append(int(te_pred[i]) in tids); left_ok.append(int(te_pred[i]) == tids[0])
                task_meta['real_test'] = {
                    'n_single': len(sel_single), 'single_acc': round(acc_single, 4),
                    'n_pair': len(sel_pair), 'pair_any_acc': round(float(np.mean(any_ok)), 4) if any_ok else None,
                    'pair_left_acc': round(float(np.mean(left_ok)), 4) if left_ok else None,
                    'per_class': per_class_acc(cm),
                }
                task_meta['confusion']['single'] = {labels[i]: {labels[j]: int(cm[i, j]) for j in range(len(labels))} for i in range(len(labels))}
                write_confusion(out_dir / f'confusion_{task}_single.csv', labels, cm)
                print(f'[attr-train] {task} real test: single_acc={acc_single:.4f} (n={len(sel_single)}) pair_any={task_meta["real_test"]["pair_any_acc"]} pair_left={task_meta["real_test"]["pair_left_acc"]}', flush=True)
            else:
                y_all = np.array([lab2idx[AM.label_for_task(s, task)] for s in test_scenes])
                acc = float((te_pred == y_all).mean())
                cm = confusion(y_all, te_pred, len(labels))
                task_meta['real_test'] = {'n_all': len(test_scenes), 'all_acc': round(acc, 4), 'per_class': per_class_acc(cm)}
                task_meta['confusion']['all'] = {labels[i]: {labels[j]: int(cm[i, j]) for j in range(len(labels))} for i in range(len(labels))}
                write_confusion(out_dir / f'confusion_{task}.csv', labels, cm)
                print(f'[attr-train] {task} real test: acc={acc:.4f} (n={len(test_scenes)})', flush=True)
        else:
            task_meta['real_test'] = {'status': 'UNRUN', 'error': 'test target images missing at train time'}
        task_meta['elapsed_s'] = round(time.time() - t_task, 1)
        task_meta['sha256'] = C.sha256_file(out_dir / f'{task}.pt')
        meta['tasks'][task] = task_meta
        del model

    meta['model']['params'] = {t: meta['tasks'][t]['params'] for t in meta['tasks']}
    meta_name = f'meta{args.meta_suffix}.json' if args.meta_suffix else 'meta.json'
    (out_dir / meta_name).write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f'[attr-train] wrote {out_dir}/{meta_name}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())