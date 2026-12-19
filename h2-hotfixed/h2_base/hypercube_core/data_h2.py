#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""H2 dataset helpers: reuse H1 reference data under h1_ref/data (read-only)."""
from __future__ import annotations
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

HERE = Path(__file__).resolve().parent
H2_ROOT = HERE.parent
REF_DATA = H2_ROOT / 'h1_ref' / 'data'


def scene_layout(sc):
    if sc['mode'] == 'pair':
        return 3
    if sc.get('count', 1) == 2:
        return 4
    if sc.get('position') == 'left':
        return 1
    if sc.get('position') == 'right':
        return 2
    return 0


def load_scenes(split):
    return [json.loads(l) for l in open(REF_DATA / f'scenes_{split}.jsonl', encoding='utf-8')]


class H2Dataset(Dataset):
    def __init__(self, split, size=128, preload=True, max_items=None, lang=None, scene_ids=None):
        self.scenes = load_scenes(split)
        self.size = size
        self.items = []
        for sc in self.scenes:
            if scene_ids is not None and sc['id'] not in scene_ids:
                continue
            lay = scene_layout(sc)
            for p in sc['prompts']:
                if lang and p['lang'] != lang:
                    continue
                self.items.append({
                    'scene_id': sc['id'], 'lang': p['lang'], 'text': p['text'], 'template': p['template'],
                    'heldout_template': p['heldout_template'],
                    'token_ids': p['token_ids'], 'token_targets': p['token_targets'],
                    'layout': lay,
                    'image_path': sc.get('targets', {}).get(str(size), f'data/images{size}/{split}/{sc["id"]}.png'),
                    'scene': sc,
                })
        if max_items is not None and len(self.items) > max_items:
            rng = random.Random(1234)
            idx = sorted(rng.sample(range(len(self.items)), max_items))
            self.items = [self.items[i] for i in idx]
        self.preload = preload
        self.images = None
        if preload:
            arr = np.zeros((len(self.items), 3, size, size), dtype=np.uint8)
            for i, it in enumerate(self.items):
                im = Image.open(H2_ROOT / 'h1_ref' / it['image_path']).convert('RGB')
                arr[i] = np.asarray(im, dtype=np.uint8).transpose(2, 0, 1)
            self.images = torch.from_numpy(arr)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        if self.images is not None:
            img = self.images[i].float() / 255.0
        else:
            im = Image.open(H2_ROOT / 'h1_ref' / it['image_path']).convert('RGB')
            img = torch.from_numpy(np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0)
        out = dict(it); out['image'] = img
        return out


def collate(samples):
    return samples


def even_zh_scene_ids(split='test', n=150):
    """Same 150 zh scenes as H1 baseline: t0000, t0002, ..., t0298 (even ids)."""
    sc = load_scenes(split)
    ids = [s['id'] for s in sc]
    # test ids are t0000..t0299 in order; even index == even numeric suffix
    even = [s['id'] for i, s in enumerate(sc) if i % 2 == 0]
    return even[:n]
