#!/usr/bin/env python3
"""Independent attribute classifiers (shape / object color / background color / count) for H1 evaluation.

Trained from scratch ONLY on real H1 training-split renders (data/images128/train + labels from
data/scenes_train.jsonl). Never sees generated images or test data during training.

Label definitions (see results/metrics/README.md):
  * shape     : 13 H1 shapes; scenes with mode=='single' (objects[0].shape).
  * objcolor  : 10 H1 colors; single scenes, objects[0].color or 'black' when color omitted (default black).
  * bgcolor   : 10 H1 colors + 'default' (bg is null -> light-gray default).
  * count     : visual object count {'1','2'} = 2 if mode=='pair' or count==2 else 1.
                (the data field count=1 for pair scenes; we use the visual/semantic count.)
"""
import json, sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C

CLASSIFIER_DIR = C.ANALYSIS_DIR / 'classifier'
TASKS = ['shape', 'objcolor', 'bgcolor', 'count']


class AttrCNN(nn.Module):
    def __init__(self, n_classes, width=32, dropout=0.15):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            nn.Conv2d(3, w, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),      # 64
            nn.Conv2d(w, 2 * w, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(2 * w), nn.ReLU(inplace=True),  # 32
            nn.Conv2d(2 * w, 3 * w, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(3 * w), nn.ReLU(inplace=True),  # 16
            nn.Conv2d(3 * w, 4 * w, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(4 * w), nn.ReLU(inplace=True),  # 8
            nn.Conv2d(4 * w, 5 * w, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(5 * w), nn.ReLU(inplace=True),  # 4
            nn.AdaptiveAvgPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(5 * w * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def count_params(model):
    return int(sum(p.numel() for p in model.parameters()))


def label_space(task, scenes=None):
    """Return the ordered label list for a task."""
    if task == 'shape':
        return list(C.SHAPES)
    if task == 'objcolor':
        return list(C.COLORS)
    if task == 'bgcolor':
        return list(C.COLORS) + ['default']
    if task == 'count':
        return ['1', '2']
    raise ValueError(task)


def scene_labels(scene):
    """Return dict of semantic attribute labels for a scene (target side)."""
    mode = scene['mode']
    objs = scene['objects']
    shapes = [o['shape'] for o in objs]
    colors = [o['color'] if o.get('color') else 'black' for o in objs]
    vis_count = '2' if (mode == 'pair' or scene.get('count', 1) == 2) else '1'
    return {
        'shape': shapes[0] if mode != 'pair' else None,
        'shape_targets': shapes if mode == 'pair' else [shapes[0]],
        'color': colors[0] if mode != 'pair' else None,
        'color_targets': colors if mode == 'pair' else [colors[0]],
        'bg': scene.get('bg') or 'default',
        'count': vis_count,
        'mode': mode,
        'data_count': scene.get('count', 1),
        'color_omitted': bool(scene.get('color_omitted', False)),
    }


def label_for_task(scene, task):
    """Training label for a scene/task (single scenes only for shape/objcolor)."""
    if task == 'shape':
        if scene['mode'] != 'single':
            return None
        return scene['objects'][0]['shape']
    if task == 'objcolor':
        if scene['mode'] != 'single':
            return None
        return scene['objects'][0]['color'] or 'black'
    if task == 'bgcolor':
        return scene.get('bg') or 'default'
    if task == 'count':
        return '2' if (scene['mode'] == 'pair' or scene.get('count', 1) == 2) else '1'
    raise ValueError(task)


def item_to_tensor(item, size=64):
    """Path / PIL / uint8 HWC -> float tensor (3,size,size) in [-1,1] (bilinear resize if needed)."""
    if isinstance(item, Image.Image):
        im = item.convert('RGB')
    elif isinstance(item, np.ndarray):
        im = Image.fromarray(item.astype(np.uint8), 'RGB')
    else:
        im = Image.open(item).convert('RGB')
    if im.size != (size, size):
        im = im.resize((size, size), Image.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1) * 2.0 - 1.0


def load_attr_classifiers(classifier_dir=None, device='cpu'):
    d = Path(classifier_dir) if classifier_dir else CLASSIFIER_DIR
    meta_path = d / 'meta.json'
    if not meta_path.exists():
        raise FileNotFoundError(f'missing {meta_path}; run train_attr_classifiers.py first')
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    out = {'meta': meta, 'models': {}}
    for task in TASKS:
        labels = meta['tasks'][task]['labels']
        m = AttrCNN(len(labels))
        sd = torch.load(str(d / f'{task}.pt'), map_location='cpu', weights_only=True)
        m.load_state_dict(sd)
        m.eval()
        out['models'][task] = (m.to(device), labels)
    return out


def classify_items(bundle, items, device='cpu', batch=128, size=64):
    """Classify paths/arrays/PIL images with all four classifiers.

    Returns dict task -> {'labels': [...], 'conf': [...], 'probs': optional}.
    """
    res = {t: {'labels': [], 'conf': []} for t in TASKS}
    if not items:
        return res
    with torch.no_grad():
        for i in range(0, len(items), batch):
            chunk = items[i:i + batch]
            xb = torch.stack([item_to_tensor(it, size=size) for it in chunk]).to(device)
            for task in TASKS:
                m, labels = bundle['models'][task]
                logits = m(xb)
                probs = torch.softmax(logits, dim=-1)
                conf, idx = probs.max(dim=-1)
                res[task]['labels'].extend([labels[int(j)] for j in idx.cpu().tolist()])
                res[task]['conf'].extend([float(c) for c in conf.cpu().tolist()])
    return res


def scene_attr_eval(preds, scene):
    """Compare classifier predictions (dict task->label) to scene semantics.

    Returns dict with correctness flags:
      shape_ok       semantic: single -> pred == shape0; pair -> pred in {shape0, shape1}
      shape_left_ok  pred == objects[0].shape (left object)
      shape_any_ok   pred in set(target shapes)
      color_ok / color_left_ok / color_any_ok analogous
      bg_ok          pred == bg or 'default'
      count_ok       pred == visual count ('1'/'2')
    """
    lab = scene_labels(scene)
    sp = preds['shape']; cp = preds['objcolor']; bp = preds['bgcolor']; np_ = preds['count']
    shape_any = sp in lab['shape_targets']
    shape_left = sp == lab['shape_targets'][0]
    color_any = cp in lab['color_targets']
    color_left = cp == lab['color_targets'][0]
    return {
        'shape_ok': bool(shape_left if lab['mode'] != 'pair' else shape_any),
        'shape_left_ok': bool(shape_left),
        'shape_any_ok': bool(shape_any),
        'color_ok': bool(color_left if lab['mode'] != 'pair' else color_any),
        'color_left_ok': bool(color_left),
        'color_any_ok': bool(color_any),
        'bg_ok': bool(bp == lab['bg']),
        'count_ok': bool(np_ == lab['count']),
    }