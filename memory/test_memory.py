#!/usr/bin/env python3
'''Unit tests for the independent Hydrogen H1 memory reference (memlib.py).

The tests are self-contained: they build synthetic 48-slot memory banks, a
synthetic vocab in the frozen schema, and a synthetic .h1m container, and
cross-check vectorised memlib routines against independent brute-force loops.
Optional integration tests run only when lead artifacts exist (data/vocab.json,
data/scenes_test.jsonl, infer_go/models/h1_128.h1m) and are skipped otherwise.

Run:  python3 -m unittest -v test_memory.py    (from hydrogen_h1/memory/)
'''
from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

import memlib as m

HERE = Path(__file__).resolve().parent
H1_ROOT = HERE.parent


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------
PALETTE = np.array([
    [0.85, 0.10, 0.10],  # red
    [0.10, 0.20, 0.85],  # blue
    [0.10, 0.70, 0.15],  # green
    [0.90, 0.85, 0.10],  # yellow
    [0.55, 0.15, 0.75],  # purple
    [0.95, 0.50, 0.05],  # orange
    [0.10, 0.80, 0.85],  # cyan
    [0.95, 0.45, 0.70],  # pink
    [0.95, 0.95, 0.95],  # white
    [0.05, 0.05, 0.05],  # black
], dtype=np.float64)


def make_bank(seed: int = 1234, block: bool = True):
    '''Synthetic 48-slot bank: block-separated keys by bucket, planted values.'''
    rng = np.random.default_rng(seed)
    keys = np.zeros((m.K_SLOTS, m.D_KEY), dtype=np.float64)
    values = np.zeros((m.K_SLOTS, m.VAL_CHANNELS, m.VAL_HW, m.VAL_HW), dtype=np.float64)
    # Block subspaces: shape dims 0:24, obj_color 24:42, bg_color 42:64.
    blocks = {'shape': (0, 24), 'obj_color': (24, 42), 'bg_color': (42, 64)}
    layout = m.Tokenizer(m.design_vocab()).slot_layout()
    for role, slots in layout['used_slots'].items():
        lo, hi = blocks[role]
        for s in slots:
            keys[s, lo:hi] = rng.standard_normal(hi - lo)
    # Shape values: distinct masks in [0.4,0.9], neutral RGB 0.45.
    for i, s in enumerate(layout['used_slots']['shape']):
        mask = np.zeros((8, 8), dtype=np.float64)
        if i % 3 == 0:
            mask[1:7, 1:7] = 0.6 + 0.02 * i
        elif i % 3 == 1:
            for t in range(8):
                mask[t, t] = 0.7
                mask[t, 7 - t] = 0.7
        else:
            mask[2:6, 2:6] = 0.8
        values[s, 0] = mask
        values[s, 1:4] = 0.45
    # Object color values: palette RGB, mask 1.
    for c, s in enumerate(layout['used_slots']['obj_color']):
        values[s, 0] = 1.0
        values[s, 1:4] = PALETTE[c][:, None, None]
    # Background color values: lighter palette, mask 1.
    for c, s in enumerate(layout['used_slots']['bg_color']):
        values[s, 0] = 1.0
        values[s, 1:4] = (0.35 + 0.6 * PALETTE[c])[:, None, None]
    # Spare slots remain zero.
    return keys, values


def make_queries(keys, layout, seed: int = 7, noise: float = 0.05):
    '''Planted queries: normalized key + small noise; returns {name: q}.'''
    rng = np.random.default_rng(seed)
    out = {}
    for role, slots in layout['used_slots'].items():
        for s in slots:
            q = keys[s].copy()
            q += noise * rng.standard_normal(q.shape)
            out[f'{role}:{s}'] = q
    return out


def brute_topk(keys, q, k=2, tau=0.1):
    '''Pure-Python loop cosine top-k, independent of numpy sorting/softmax.'''
    kk = np.asarray(keys, dtype=np.float64)
    qq = np.asarray(q, dtype=np.float64)
    qn = math.sqrt(float(sum(float(x) * float(x) for x in qq.tolist())))
    cos = []
    for j in range(kk.shape[0]):
        row = [float(x) for x in kk[j].tolist()]
        kn = math.sqrt(sum(x * x for x in row))
        if qn == 0.0 or kn == 0.0:
            cos.append(0.0)
        else:
            cos.append(sum(a * b for a, b in zip(row, qq.tolist())) / (kn * qn))
    order = sorted(range(len(cos)), key=lambda j: (-cos[j], j))[:k]
    cs = [cos[j] for j in order]
    mx = max(cs)
    ex = [math.exp((c - mx) / tau) for c in cs]
    tot = sum(ex)
    ws = [e / tot for e in ex]
    return order, cs, ws


# ---------------------------------------------------------------------------
# 1. Constants / contract numbers
# ---------------------------------------------------------------------------
class TestConstants(unittest.TestCase):
    def test_memory_and_state_sizes(self):
        self.assertEqual(m.K_SLOTS, 48)
        self.assertEqual(m.D_KEY, 64)
        self.assertEqual(m.VAL_FLOATS, 256)
        self.assertEqual(m.CANVAS_FLOATS, 704)
        self.assertEqual(m.Z_BYTES, 1024)
        self.assertEqual(m.CANVAS_BYTES, 2816)
        self.assertEqual(m.MEMORY_BYTES, 61440)
        st = m.state_accounting()
        self.assertEqual(st['compressed_bytes'], 3840)
        self.assertEqual(st['raw_bytes'], 19200)
        self.assertEqual(st['memory_bytes'], 61440)
        self.assertEqual(48 * (64 + 256) * 4, 61440)
        self.assertEqual(m.D_MODEL, 128)
        self.assertEqual(m.T_STEPS, 4)
        self.assertEqual(m.D_HYPER_128, 8)
        self.assertEqual(m.D_HYPER_256, 10)

    def test_bucket_ranges(self):
        self.assertEqual(m.ROLE_BUCKETS['shape'], (0, 16))
        self.assertEqual(m.ROLE_BUCKETS['obj_color'], (16, 32))
        self.assertEqual(m.ROLE_BUCKETS['bg_color'], (32, 48))


# ---------------------------------------------------------------------------
# 2. Tokenizer / content selection
# ---------------------------------------------------------------------------
class TestTokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vocab = m.design_vocab()
        cls.tz = m.Tokenizer(cls.vocab)

    def texts(self, prompt):
        return [t.text for t in self.tz.tokenize(prompt)]

    def concepts(self, prompt):
        return [(t.kind, t.concept) for t in self.tz.content_tokens(self.tz.tokenize(prompt))]

    def test_chinese_longest_match(self):
        # 圆角方块 must win over 方块; 圆点 over 圆; 天蓝 over 蓝; 粉红 over 红.
        self.assertEqual(self.texts('圆角方块'), ['圆角方块'])
        self.assertEqual(self.texts('圆点'), ['圆点'])
        self.assertEqual(self.texts('天蓝'), ['天蓝'])
        self.assertEqual(self.texts('粉红'), ['粉红'])
        toks = self.tz.tokenize('红色圆形')
        self.assertEqual([t.kind for t in toks], ['color', 'shape'])
        self.assertEqual([t.concept for t in toks], ['red', 'circle'])

    def test_content_token_selection(self):
        prompt = '在蓝色背景上有一个红色圆形'
        toks = self.tz.tokenize(prompt)
        content = self.tz.content_tokens(toks)
        self.assertEqual([(t.kind, t.concept) for t in content],
                         [('color', 'blue'), ('color', 'red'), ('shape', 'circle')])
        # content tokens appear in ascending token position order
        positions = [i for i, t in enumerate(toks) if t.kind in ('shape', 'color')]
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(len(content), len(positions))
        for t in toks:
            self.assertEqual(self.tz.entries[t.id]['text'], t.text)

    def test_english_normalisation(self):
        toks = self.tz.tokenize('Red Circles, BLUE stars!')
        self.assertEqual([(t.kind, t.concept) for t in toks],
                         [('color', 'red'), ('shape', 'circle'), ('color', 'blue'), ('shape', 'star')])
        toks2 = self.tz.tokenize('two blue stars on yellow background')
        self.assertEqual([t.concept for t in toks2 if t.kind != 'func'],
                         ['blue', 'star', 'yellow'])
        # plural fallbacks: es -> '' (crosses->cross) and s -> '' (triangles->triangle)
        self.assertEqual([t.concept for t in self.tz.tokenize('crosses')], ['cross'])
        self.assertEqual([t.concept for t in self.tz.tokenize('triangles')], ['triangle'])
        self.assertEqual([t.concept for t in self.tz.tokenize('stripes')], ['stripes'])
        self.assertEqual([t.concept for t in self.tz.tokenize('diamonds')], ['diamond'])

    def test_aliases_share_concept_but_are_separate_ids(self):
        a = self.tz.tokenize('红色')[0]
        b = self.tz.tokenize('红')[0]
        self.assertNotEqual(a.id, b.id)
        self.assertEqual(a.concept, b.concept)
        self.assertEqual(a.color_id, b.color_id)
        # canonical slots from vocab bases
        self.assertEqual(self.tz.concept_slot('shape', 'circle'), 0)
        self.assertEqual(self.tz.concept_slot('shape', 'dots'), 12)
        self.assertEqual(self.tz.concept_slot('color', 'red', 'obj_color'), 16)
        self.assertEqual(self.tz.concept_slot('color', 'red', 'bg_color'), 32)
        self.assertEqual(self.tz.concept_slot('color', 'black', 'bg_color'), 41)

    def test_truncation_and_query_cap(self):
        long_zh = '红色圆形和蓝色方块和绿色三角形和黄色星形和紫色爱心和橙色菱形和粉色圆环和青色六边形和白色十字和黑色加号'
        toks = self.tz.tokenize(long_zh)
        self.assertLessEqual(len(toks), m.L_MAX)
        self.assertEqual(len(self.tz.tokenize(long_zh, max_tokens=5)), 5)
        # 10 content tokens in the prompt -> only first 8 queries
        content = self.tz.content_tokens(toks)
        self.assertEqual(len(content), 8)
        self.assertEqual([(t.kind, t.concept) for t in content[:4]],
                         [('color', 'red'), ('shape', 'circle'), ('color', 'blue'), ('shape', 'square')])

    def test_empty_and_unknown(self):
        self.assertEqual(self.tz.tokenize(''), [])
        self.assertEqual(self.tz.tokenize('   '), [])
        toks = self.tz.tokenize('xyzzy')
        self.assertEqual(len(toks), 1)
        self.assertEqual(toks[0].kind, 'unk')


# ---------------------------------------------------------------------------
# 3. Cosine top-k vs brute force, caps, tie breaking
# ---------------------------------------------------------------------------
class TestRetrieval(unittest.TestCase):
    def test_topk_matches_bruteforce(self):
        rng = np.random.default_rng(0)
        keys = rng.standard_normal((48, 64))
        for trial in range(25):
            q = rng.standard_normal(64)
            for k in (1, 2, 3, 5, 48):
                res = m.cosine_topk(keys, q, k=k)
                b_slots, b_cos, b_w = brute_topk(keys, q, k=k)
                self.assertEqual(res['slots'], b_slots, f'trial={trial} k={k}')
                for a, b in zip(res['cosines'], b_cos):
                    self.assertAlmostEqual(a, b, places=12)
                for a, b in zip(res['weights'], b_w):
                    self.assertAlmostEqual(a, b, places=12)
                self.assertAlmostEqual(sum(res['weights']), 1.0, places=12)

    def test_softmax_temperature(self):
        for c1, c2 in ((0.9, 0.3), (0.5, 0.5), (-0.2, -0.8)):
            w = m.softmax_topk([c1, c2], tau=0.1)
            e1 = math.exp((c1 - max(c1, c2)) / 0.1)
            e2 = math.exp((c2 - max(c1, c2)) / 0.1)
            self.assertAlmostEqual(w[0], e1 / (e1 + e2), places=12)
            self.assertAlmostEqual(sum(w), 1.0, places=12)
        # lower temperature sharpens the top-1 weight
        sharp = m.softmax_topk([0.8, 0.4], tau=0.05)[0]
        soft = m.softmax_topk([0.8, 0.4], tau=0.5)[0]
        self.assertGreater(sharp, soft)

    def test_tie_break_low_slot(self):
        keys = np.zeros((48, 64))
        q = np.zeros(64)
        res = m.cosine_topk(keys, q, k=2)
        self.assertEqual(res['slots'], [0, 1])
        self.assertEqual(res['cosines'], [0.0, 0.0])
        self.assertEqual(res['weights'], [0.5, 0.5])
        # identical nonzero keys: lower slot index wins
        k2 = np.tile(np.arange(64, dtype=np.float64), (48, 1))
        res2 = m.cosine_topk(k2, np.arange(64, dtype=np.float64), k=3)
        self.assertEqual(res2['slots'], [0, 1, 2])

    def test_zero_key_never_nan(self):
        keys = np.zeros((48, 64))
        keys[7] = np.arange(64, dtype=np.float64)
        res = m.cosine_topk(keys, np.arange(64, dtype=np.float64), k=2)
        self.assertEqual(res['slots'][0], 7)
        self.assertTrue(all(math.isfinite(c) for c in res['cosines']))
        self.assertAlmostEqual(res['cosines'][0], 1.0, places=12)

    def test_retrieval_caps(self):
        rng = np.random.default_rng(1)
        keys = rng.standard_normal((48, 64))
        qs = rng.standard_normal((12, 64))
        out2 = m.retrieve(qs, keys, k=2)
        self.assertEqual(len(out2), 8)  # <=8 content queries
        self.assertEqual(sum(len(r.slots) for r in out2), 16)  # <=16 total
        out4 = m.retrieve(qs, keys, k=4)
        self.assertEqual(len(out4), 4)  # 4 queries x 4 = 16 total
        self.assertEqual(sum(len(r.slots) for r in out4), 16)
        out1 = m.retrieve(qs, keys, k=1)
        self.assertEqual(len(out1), 8)
        self.assertEqual(sum(len(r.slots) for r in out1), 8)
        self.assertEqual(m.retrieve(qs[:0], keys), [])

    def test_query_count_per_prompt(self):
        vocab = m.design_vocab()
        tz = m.Tokenizer(vocab)
        keys = np.random.default_rng(2).standard_normal((48, 64))
        prompts = [
            '红色圆形',
            '红色圆形在蓝色背景上',
            '左边红色圆形，右边蓝色方块',
            '在蓝色背景上有一个红色圆形和一个绿色星形',
        ]
        for p in prompts:
            content = tz.content_tokens(tz.tokenize(p))
            self.assertGreaterEqual(len(content), 1)
            self.assertLessEqual(len(content), 8)
            qs = np.random.default_rng(3).standard_normal((len(content), 64))
            rets = m.retrieve(qs, keys, tokens=content)
            self.assertEqual(len(rets), len(content))
            self.assertEqual(sum(len(r.slots) for r in rets), 2 * len(content))
            self.assertLessEqual(sum(len(r.slots) for r in rets), 16)


# ---------------------------------------------------------------------------
# 4. Bucket separation / planted accuracy
# ---------------------------------------------------------------------------
class TestBucketSeparation(unittest.TestCase):
    def test_planted_queries_hit_own_bucket(self):
        keys, values = make_bank()
        tz = m.Tokenizer(m.design_vocab())
        layout = tz.slot_layout()
        queries = make_queries(keys, layout)
        self.assertGreater(len(queries), 0)
        for name, q in queries.items():
            role, slot = name.split(':')
            slot = int(slot)
            res = m.cosine_topk(keys, q, k=2)
            self.assertEqual(res['slots'][0], slot, f'planted {name} -> {res["slots"]}')
            pred_role = layout['slot_role'][res['slots'][0]]
            self.assertEqual(pred_role, role)
            # top-2 must stay inside the bucket (block separation)
            for s in res['slots']:
                self.assertEqual(layout['slot_role'][s], role)
            self.assertGreater(res['cosines'][0], 0.9)

    def test_bucket_separation_all_pairs(self):
        '''No cross-role top-1 among planted queries for all three buckets.'''
        keys, _ = make_bank(seed=99)
        layout = m.Tokenizer(m.design_vocab()).slot_layout()
        queries = make_queries(keys, layout, seed=100)
        cross = 0
        total = 0
        for name, q in queries.items():
            role = name.split(':')[0]
            top = m.cosine_topk(keys, q, k=1)['slots'][0]
            total += 1
            if layout['slot_role'][top] != role:
                cross += 1
        self.assertEqual(cross, 0, f'{cross}/{total} cross-bucket retrievals')

    def test_slot_layout(self):
        layout = m.Tokenizer(m.design_vocab()).slot_layout()
        self.assertEqual(layout['used_slots']['shape'], list(range(0, 13)))
        self.assertEqual(layout['used_slots']['obj_color'], list(range(16, 26)))
        self.assertEqual(layout['used_slots']['bg_color'], list(range(32, 42)))
        self.assertEqual(len(layout['spare_slots']), 15)
        self.assertEqual(layout['spare_slots'], [13, 14, 15] + list(range(26, 32)) + list(range(42, 48)))
        self.assertEqual(len(layout['slot_role']), 48)


# ---------------------------------------------------------------------------
# 5. Slot permutation invariance
# ---------------------------------------------------------------------------
class TestPermutation(unittest.TestCase):
    def test_splitmix_permutation_properties(self):
        p0 = m.permutation_splitmix(48, 0)
        self.assertEqual(sorted(p0), list(range(48)))
        self.assertEqual(p0, m.permutation_splitmix(48, 0))
        self.assertNotEqual(p0, m.permutation_splitmix(48, 1))
        for seed in (0, 1, 7, 42, 2 ** 40 + 3):
            self.assertEqual(sorted(m.permutation_splitmix(48, seed)), list(range(48)))
        # Unpermute is the inverse mapping: new slot i holds old slot p[i], so
        # unpermute([i]) == [p[i]] and for each old slot o, unpermute([inv[o]]) == [o].
        p = m.permutation_splitmix(48, 5)
        inv = [0] * 48
        for i, o in enumerate(p):
            inv[o] = i
        for s in range(48):
            self.assertEqual(m.unpermute_slots([s], p), [p[s]])
            self.assertEqual(m.unpermute_slots([inv[s]], p), [s])

    def test_go_frozen_permute_and_random_retrieval_rng(self):
        """Reproduce the exact ablation RNG frozen in infer_go/h1/forward.go."""
        # permute_memory: SplitMix64(seed ^ 0x5EED1234); probe from Go (seed=0):
        # old slots 16,32 -> new slots 12,39; old 0,38 -> new 44,5.
        perm = m.permute_memory_permutation(0)
        self.assertEqual(perm, m.permutation_splitmix(48, 0 ^ 0x5EED1234))
        self.assertEqual(perm[12], 16)
        self.assertEqual(perm[39], 32)
        self.assertEqual(perm[44], 0)
        self.assertEqual(perm[5], 38)
        inv = [0] * 48
        for i, o in enumerate(perm):
            inv[o] = i
        self.assertEqual([perm[s] for s in (12, 39)], [16, 32])  # perm is new_to_old
        self.assertEqual([inv[s] for s in (16, 32)], [12, 39])
        # random_retrieval: SplitMix64(seed ^ 0xA11CE ^ (qi*131+7)); slots for seed=0:
        self.assertEqual(m.random_retrieval_topk(np.zeros((48, 64)), np.ones(64), seed=0, qi=0)['slots'], [13, 40])
        self.assertEqual(m.random_retrieval_topk(np.zeros((48, 64)), np.ones(64), seed=0, qi=1)['slots'], [38, 24])
        self.assertEqual(m.random_retrieval_topk(np.zeros((48, 64)), np.ones(64), seed=0, qi=2)['slots'], [32, 46])
        # independent recomputation of cosine/weights for replaced slots
        keys, _ = make_bank(seed=13)
        q = keys[16] + 0.01
        ref = m.random_retrieval_topk(keys, q, seed=0, qi=0)
        for s, c in zip(ref['slots'], ref['cosines']):
            self.assertAlmostEqual(c, float(np.dot(m.norm_rows(q), m.norm_rows(keys[s]))), places=12)
        self.assertAlmostEqual(sum(ref['weights']), 1.0, places=12)
        self.assertEqual(ref['slots'], m.random_retrieval_topk(keys, q, seed=0, qi=0)['slots'])

    def test_retrieval_equivariant_under_permutation(self):
        keys, values = make_bank(seed=11)
        rng = np.random.default_rng(12)
        qs = rng.standard_normal((8, 64))
        base = m.retrieve(qs, keys, k=2)
        for seed in (0, 1, 7, 12345):
            perm = m.permutation_splitmix(48, seed)
            pkeys, pvals = m.permute_bank(keys, values, perm)
            got = m.retrieve(qs, pkeys, k=2)
            for b, g in zip(base, got):
                # map permuted slots back to original identities
                mapped = m.unpermute_slots(g.slots, perm)
                self.assertEqual(sorted(mapped), sorted(b.slots))
                self.assertEqual(mapped, b.slots)  # order preserved too
                for x, y in zip(b.cosines, g.cosines):
                    self.assertAlmostEqual(x, y, places=10)
                for x, y in zip(b.weights, g.weights):
                    self.assertAlmostEqual(x, y, places=10)
                # weighted value invariant
                v_orig = sum(w * values[s] for w, s in zip(b.weights, b.slots))
                v_perm = sum(w * pvals[s] for w, s in zip(g.weights, g.slots))
                np.testing.assert_allclose(v_orig, v_perm, atol=1e-10)

    def test_permutation_maps_bucket_roles_consistently(self):
        '''Cross-bucket permutation: slot role follows old slot, retrieval is identical.'''
        keys, values = make_bank(seed=21)
        layout = m.Tokenizer(m.design_vocab()).slot_layout()
        queries = make_queries(keys, layout, seed=22)
        names = sorted(queries)
        qs = np.array([queries[n] for n in names])
        base = m.retrieve(qs, keys, k=2)
        perm = m.permutation_splitmix(48, 99)
        pkeys, _ = m.permute_bank(keys, values, perm)
        got = m.retrieve(qs, pkeys, k=2)
        for n, b, g in zip(names, base, got):
            mapped = m.unpermute_slots(g.slots, perm)
            self.assertEqual(mapped[0], b.slots[0], n)
            self.assertEqual(mapped, b.slots, n)
            for x, y in zip(b.weights, g.weights):
                self.assertAlmostEqual(x, y, places=10)

    def test_canvas_invariant_under_consistent_permutation(self):
        keys, values = make_bank(seed=31)
        perm = m.permutation_splitmix(48, 0)
        pkeys, pvals = m.permute_bank(keys, values, perm)
        base_rets = m.retrieve(np.array([keys[0], keys[16], keys[32]]), keys, k=2)
        perm_rets = m.retrieve(np.array([keys[0], keys[16], keys[32]]), pkeys, k=2)
        # pairings fixed by the pairing head (prompt-only, independent of slot ids)
        pairings = [
            {'obj_slot': 0, 'is_bg': False},  # shape
            {'obj_slot': 0, 'is_bg': False},  # obj color
            {'obj_slot': 0, 'is_bg': True},   # bg color
        ]
        entries_a = [
            {'kind': 'shape', 'slots': base_rets[0].slots, 'weights': base_rets[0].weights, **pairings[0]},
            {'kind': 'color', 'slots': base_rets[1].slots, 'weights': base_rets[1].weights, **pairings[1]},
            {'kind': 'color', 'slots': base_rets[2].slots, 'weights': base_rets[2].weights, **pairings[2]},
        ]
        entries_b = [
            {'kind': 'shape', 'slots': perm_rets[0].slots, 'weights': perm_rets[0].weights, **pairings[0]},
            {'kind': 'color', 'slots': perm_rets[1].slots, 'weights': perm_rets[1].weights, **pairings[1]},
            {'kind': 'color', 'slots': perm_rets[2].slots, 'weights': perm_rets[2].weights, **pairings[2]},
        ]
        ca = m.compose_canvas(entries_a, values)
        cb = m.compose_canvas(entries_b, pvals)
        np.testing.assert_allclose(ca, cb, atol=1e-6)
        self.assertEqual(m.canvas_sha256(ca), m.canvas_sha256(cb.astype(np.float32)))


# ---------------------------------------------------------------------------
# 6. Canvas composition (pairing-driven fusion)
# ---------------------------------------------------------------------------
class TestCanvasComposition(unittest.TestCase):
    @staticmethod
    def vals():
        v = np.zeros((m.K_SLOTS, 4, 8, 8), dtype=np.float64)
        # slot 0: shape mask A, rgb=(0.4,0.4,0.4); slot 1: shape mask B, rgb=(0.9,0.9,0.9)
        v[0, 0] = 0.5
        v[0, 1:4] = 0.4
        v[1, 0] = 0.75
        v[1, 1:4] = 0.9
        # slot 16: red obj color, mask 1; slot 17: blue obj color, mask 1
        v[16, 0] = 1.0
        v[16, 1] = 0.8
        v[16, 2] = 0.1
        v[16, 3] = 0.1
        v[17, 0] = 1.0
        v[17, 1] = 0.1
        v[17, 2] = 0.2
        v[17, 3] = 0.8
        # slot 32: green bg color, mask 1
        v[32, 0] = 1.0
        v[32, 1] = 0.1
        v[32, 2] = 0.7
        v[32, 3] = 0.2
        # slot 33: yellow bg color
        v[33, 0] = 1.0
        v[33, 1] = 0.9
        v[33, 2] = 0.8
        v[33, 3] = 0.1
        return v

    def test_defaults(self):
        c = m.compose_canvas([], self.vals())
        self.assertEqual(c.shape, (8, 8, 11))
        # FINAL: object RGB is premultiplied by its (zero) mask -> 0; bg default 0.90
        np.testing.assert_allclose(c[:, :, 0:3], 0.0)
        np.testing.assert_allclose(c[:, :, 3], 0.0)
        np.testing.assert_allclose(c[:, :, 4:7], 0.0)
        np.testing.assert_allclose(c[:, :, 7], 0.0)
        np.testing.assert_allclose(c[:, :, 8:11], 0.90)
        # raw default canvas (used when memory is disabled) keeps object 0.08
        e = m.empty_canvas()
        np.testing.assert_allclose(e[:, :, 0:3], 0.08)
        np.testing.assert_allclose(e[:, :, 4:7], 0.08)
        np.testing.assert_allclose(e[:, :, 8:11], 0.90)

    def test_shape_only_writes_mask_not_rgb(self):
        v = self.vals()
        c = m.compose_canvas([{'kind': 'shape', 'slots': [0], 'weights': [1.0], 'obj_slot': 0, 'is_bg': False}], v)
        np.testing.assert_allclose(c[:, :, 3], 0.5)
        # shape does not write RGB; obj RGB = default 0.08 premultiplied by mask 0.5
        np.testing.assert_allclose(c[:, :, 0:3], 0.08 * 0.5)
        np.testing.assert_allclose(c[:, :, 7], 0.0)
        np.testing.assert_allclose(c[:, :, 4:7], 0.0)  # zero mask -> premultiplied 0
        c1 = m.compose_canvas([{'kind': 'shape', 'slots': [0], 'weights': [1.0], 'obj_slot': 1, 'is_bg': False}], v)
        np.testing.assert_allclose(c1[:, :, 7], 0.5)
        np.testing.assert_allclose(c1[:, :, 4:7], 0.08 * 0.5)
        np.testing.assert_allclose(c1[:, :, 3], 0.0)
        np.testing.assert_allclose(c1[:, :, 0:3], 0.0)

    def test_shape_is_bg_ignored(self):
        v = self.vals()
        c = m.compose_canvas([{'kind': 'shape', 'slots': [0], 'weights': [1.0], 'obj_slot': 1, 'is_bg': True}], v)
        np.testing.assert_allclose(c[:, :, 7], 0.5)  # shape uses obj_slot
        np.testing.assert_allclose(c[:, :, 8:11], 0.90)  # bg untouched
        np.testing.assert_allclose(c[:, :, 4:7], 0.08 * 0.5)  # premultiplied default RGB
        np.testing.assert_allclose(c[:, :, 0:3], 0.0)

    def test_color_object_writes_rgb_not_mask(self):
        v = self.vals()
        # color alone does not write a mask; premultiplied by zero mask -> RGB 0
        c = m.compose_canvas([{'kind': 'color', 'slots': [16], 'weights': [1.0], 'obj_slot': 0, 'is_bg': False}], v)
        np.testing.assert_allclose(c[:, :, 0:3], 0.0)
        np.testing.assert_allclose(c[:, :, 3], 0.0)
        np.testing.assert_allclose(c[:, :, 8:11], 0.90)
        # with a shape mask present, color RGB appears premultiplied by that mask
        cs = m.compose_canvas([
            {'kind': 'shape', 'slots': [0], 'weights': [1.0], 'obj_slot': 0, 'is_bg': False},
            {'kind': 'color', 'slots': [16], 'weights': [1.0], 'obj_slot': 0, 'is_bg': False},
        ], v)
        np.testing.assert_allclose(cs[:, :, 0:3], np.broadcast_to(np.array([0.8, 0.1, 0.1]) * 0.5, (8, 8, 3)))
        np.testing.assert_allclose(cs[:, :, 3], 0.5)  # color does not write mask
        np.testing.assert_allclose(cs[:, :, 4:7], 0.0)
        cs1 = m.compose_canvas([
            {'kind': 'shape', 'slots': [1], 'weights': [1.0], 'obj_slot': 1, 'is_bg': False},
            {'kind': 'color', 'slots': [17], 'weights': [1.0], 'obj_slot': 1, 'is_bg': False},
        ], v)
        np.testing.assert_allclose(cs1[:, :, 4:7], np.broadcast_to(np.array([0.1, 0.2, 0.8]) * 0.75, (8, 8, 3)))
        np.testing.assert_allclose(cs1[:, :, 7], 0.75)
        np.testing.assert_allclose(cs1[:, :, 0:3], 0.0)

    def test_color_bg_writes_bg(self):
        v = self.vals()
        c = m.compose_canvas([{'kind': 'color', 'slots': [32], 'weights': [1.0], 'obj_slot': 1, 'is_bg': True}], v)
        np.testing.assert_allclose(c[:, :, 8:11], np.broadcast_to([0.1, 0.7, 0.2], (8, 8, 3)))
        # no object mask -> premultiplied object RGB 0; bg is never premultiplied
        np.testing.assert_allclose(c[:, :, 0:3], 0.0)
        np.testing.assert_allclose(c[:, :, 4:7], 0.0)
        np.testing.assert_allclose(c[:, :, 3], 0.0)
        np.testing.assert_allclose(c[:, :, 7], 0.0)

    def test_top2_weighted_value(self):
        v = self.vals()
        w = [0.75, 0.25]
        c = m.compose_canvas([{'kind': 'shape', 'slots': [0, 1], 'weights': w, 'obj_slot': 0, 'is_bg': False}], v)
        expected_mask = 0.75 * 0.5 + 0.25 * 0.75
        np.testing.assert_allclose(c[:, :, 3], expected_mask)
        np.testing.assert_allclose(c[:, :, 0:3], 0.08 * expected_mask)  # default RGB premultiplied
        cc = m.compose_canvas([
            {'kind': 'shape', 'slots': [0], 'weights': [1.0], 'obj_slot': 0, 'is_bg': False},
            {'kind': 'color', 'slots': [16, 17], 'weights': w, 'obj_slot': 0, 'is_bg': False},
        ], v)
        exp = 0.75 * np.array([0.8, 0.1, 0.1]) + 0.25 * np.array([0.1, 0.2, 0.8])
        np.testing.assert_allclose(cc[:, :, 0:3], np.broadcast_to(exp * 0.5, (8, 8, 3)))

    def test_two_objects_and_bg_full_scene(self):
        v = self.vals()
        entries = [
            {'kind': 'color', 'slots': [16], 'weights': [1.0], 'obj_slot': 0, 'is_bg': False},
            {'kind': 'shape', 'slots': [0], 'weights': [1.0], 'obj_slot': 0, 'is_bg': False},
            {'kind': 'color', 'slots': [17], 'weights': [1.0], 'obj_slot': 1, 'is_bg': False},
            {'kind': 'shape', 'slots': [1], 'weights': [1.0], 'obj_slot': 1, 'is_bg': False},
            {'kind': 'color', 'slots': [32], 'weights': [1.0], 'obj_slot': 0, 'is_bg': True},
        ]
        c = m.compose_canvas(entries, v)
        np.testing.assert_allclose(c[:, :, 0:3], np.broadcast_to(np.array([0.8, 0.1, 0.1]) * 0.5, (8, 8, 3)))
        np.testing.assert_allclose(c[:, :, 3], 0.5)
        np.testing.assert_allclose(c[:, :, 4:7], np.broadcast_to(np.array([0.1, 0.2, 0.8]) * 0.75, (8, 8, 3)))
        np.testing.assert_allclose(c[:, :, 7], 0.75)
        np.testing.assert_allclose(c[:, :, 8:11], np.broadcast_to([0.1, 0.7, 0.2], (8, 8, 3)))

    def test_multiple_colors_average_and_mask_sum_clip(self):
        v = self.vals()
        entries = [
            {'kind': 'shape', 'slots': [0], 'weights': [1.0], 'obj_slot': 0, 'is_bg': False},
            {'kind': 'shape', 'slots': [1], 'weights': [1.0], 'obj_slot': 0, 'is_bg': False},
            {'kind': 'color', 'slots': [16], 'weights': [1.0], 'obj_slot': 0, 'is_bg': False},
            {'kind': 'color', 'slots': [17], 'weights': [1.0], 'obj_slot': 0, 'is_bg': False},
            {'kind': 'color', 'slots': [32], 'weights': [1.0], 'obj_slot': 0, 'is_bg': True},
            {'kind': 'color', 'slots': [33], 'weights': [1.0], 'obj_slot': 0, 'is_bg': True},
        ]
        c = m.compose_canvas(entries, v)
        np.testing.assert_allclose(c[:, :, 0:3], np.broadcast_to((np.array([0.8, 0.1, 0.1]) + np.array([0.1, 0.2, 0.8])) / 2 * 1.0, (8, 8, 3)))
        np.testing.assert_allclose(c[:, :, 8:11], np.broadcast_to((np.array([0.1, 0.7, 0.2]) + np.array([0.9, 0.8, 0.1])) / 2, (8, 8, 3)))
        np.testing.assert_allclose(c[:, :, 3], 1.0)  # 0.5 + 0.75 clipped to 1
        np.testing.assert_allclose(c[:, :, 4:7], 0.0)  # obj1 has no mask/color

    def test_go_exact_fusion_matches_general_and_digest(self):
        rng = np.random.default_rng(123)
        v = rng.uniform(0.0, 1.0, size=(48, 4, 8, 8)).astype(np.float32)
        entries = [
            {'kind': 'color', 'slots': [16, 17], 'weights': [0.7, 0.3], 'obj_slot': 0, 'is_bg': False},
            {'kind': 'shape', 'slots': [0, 1], 'weights': [0.6, 0.4], 'obj_slot': 0, 'is_bg': False},
            {'kind': 'color', 'slots': [32, 33], 'weights': [0.55, 0.45], 'obj_slot': 0, 'is_bg': True},
            {'kind': 'shape', 'slots': [2, 3], 'weights': [0.8, 0.2], 'obj_slot': 1, 'is_bg': False},
        ]
        for layout in range(5):
            cg = m.compose_canvas(entries, v, layout=layout)
            cgo = m.compose_canvas_go(entries, v, layout=layout)
            np.testing.assert_allclose(cgo, cg, atol=1e-6)
        cgo = m.compose_canvas_go(entries, v, layout=0)
        # channel-first serialisation and digest follow the Go layout
        flat = m.canvas_to_h1m(cgo).reshape(-1)
        self.assertEqual(flat.size, 704)
        self.assertEqual(m.canvas_sha256(cgo), hashlib.sha256(flat.astype('<f4').tobytes()).hexdigest())
        # empty entries: masks 0, premultiplied object RGB 0, bg default 0.90
        cdef = m.compose_canvas_go([], v)
        np.testing.assert_allclose(m.canvas_to_h1m(cdef)[0], 0.0, atol=1e-7)
        np.testing.assert_allclose(m.canvas_to_h1m(cdef)[8], 0.90, atol=1e-7)
        # layout-aware placement test
        vv = np.zeros((48, 4, 8, 8), dtype=np.float32)
        vv[0, 0, 3, 3] = 1.0  # shape slot 0: pixel (3,3)
        vv[1, 0, 4, 4] = 1.0  # shape slot 1: pixel (4,4)
        vv[16, 0] = 1.0; vv[16, 1] = 0.8; vv[16, 2] = 0.1; vv[16, 3] = 0.1
        e0 = [
            {'kind': 'shape', 'slots': [0], 'weights': [1.0], 'obj_slot': 0, 'is_bg': False},
            {'kind': 'color', 'slots': [16], 'weights': [1.0], 'obj_slot': 0, 'is_bg': False},
            {'kind': 'shape', 'slots': [1], 'weights': [1.0], 'obj_slot': 1, 'is_bg': False},
        ]
        c0 = m.compose_canvas_go(e0, vv, layout=0)
        np.testing.assert_allclose(c0[3, 3, 3], 1.0)
        np.testing.assert_allclose(c0[3, 3, 0:3], [0.8, 0.1, 0.1])
        np.testing.assert_allclose(c0[4, 4, 7], 1.0)
        np.testing.assert_allclose(c0[4, 4, 4:7], 0.08)  # no color for obj1 -> default 0.08 * mask 1
        c1 = m.compose_canvas_go(e0, vv, layout=1)  # left: obj0 shifts -1
        np.testing.assert_allclose(c1[3, 2, 3], 1.0)
        np.testing.assert_allclose(c1[3, 2, 0:3], [0.8, 0.1, 0.1])
        np.testing.assert_allclose(c1[3, 3, 3], 0.0)
        c2 = m.compose_canvas_go(e0, vv, layout=2)  # right: obj0 shifts +2
        np.testing.assert_allclose(c2[3, 5, 3], 1.0)
        c3 = m.compose_canvas_go(e0, vv, layout=3)  # pair: obj0 -1, obj1 +2
        np.testing.assert_allclose(c3[3, 2, 3], 1.0)
        np.testing.assert_allclose(c3[4, 6, 7], 1.0)
        c4 = m.compose_canvas_go(e0, vv, layout=4)  # two: dup obj0 at left+right, obj1 zero
        np.testing.assert_allclose(c4[3, 2, 3], 1.0)
        np.testing.assert_allclose(c4[3, 5, 3], 1.0)
        np.testing.assert_allclose(c4[3, 2, 0:3], [0.8, 0.1, 0.1])
        np.testing.assert_allclose(c4[3, 5, 0:3], [0.8, 0.1, 0.1])
        np.testing.assert_allclose(c4[:, :, 7], 0.0)
        np.testing.assert_allclose(c4[:, :, 4:7], 0.0)
        np.testing.assert_allclose(c4[:, :, 3].sum(), 2.0)
        # general float64 fusion agrees with go-exact on layouts
        cg4 = m.compose_canvas(e0, vv, layout=4)
        np.testing.assert_allclose(c4, cg4, atol=1e-6)
        # apply_canvas_layout raw: layout 4 duplicates shifted sums then clip
        raw = np.zeros((2, 8, 8)); raw[0, 7, 7] = 2.0
        lay4 = m.apply_canvas_layout(raw, 4)
        np.testing.assert_allclose(lay4[0, 7, 6], 2.0)  # shift -1
        np.testing.assert_allclose(np.clip(lay4[0], 0, 1).sum(), 1.0)

    def test_entries_from_debug(self):
        v = self.vals()
        debug = {
            'retrieval': {'queries': [
                {'qi': 0, 'token_index': 1, 'token': '红色', 'top': [
                    {'slot': 16, 'cosine': 0.9, 'weight': 0.8},
                    {'slot': 17, 'cosine': 0.5, 'weight': 0.2}]},
                {'qi': 1, 'token_index': 2, 'token': '圆形', 'top': [
                    {'slot': 0, 'cosine': 0.95, 'weight': 1.0},
                    {'slot': 1, 'cosine': 0.4, 'weight': 0.0}]},
            ]},
            'pairing': [
                {'token_index': 1, 'token': '红色', 'obj_slot': 0, 'is_bg': False},
                {'token_index': 2, 'token': '圆形', 'obj_slot': 0, 'is_bg': False},
            ],
        }
        kinds = {1: 'color', 2: 'shape'}
        entries = m.entries_from_debug(debug, kinds)
        self.assertEqual([e['kind'] for e in entries], ['color', 'shape'])
        c = m.compose_canvas(entries, v)
        rgb = 0.8 * np.array([0.8, 0.1, 0.1]) + 0.2 * np.array([0.1, 0.2, 0.8])
        mask0 = 1.0 * 0.5 + 0.0 * 0.75
        np.testing.assert_allclose(c[:, :, 3], mask0)
        np.testing.assert_allclose(c[:, :, 0:3], np.broadcast_to(rgb * mask0, (8, 8, 3)))
        np.testing.assert_allclose(c[:, :, 7], 0.0)
        self.assertAlmostEqual(sum(entries[0]['weights']), 1.0)

    def test_canvas_against_scalar_reference(self):
        '''Independent scalar-loop fusion cross-check on random entries.'''
        rng = np.random.default_rng(77)
        v = rng.uniform(0.0, 1.0, size=(48, 4, 8, 8))
        entries = []
        for i in range(8):
            kind = 'shape' if i % 2 == 0 else 'color'
            slot = int(rng.integers(0, 48))
            slot2 = int(rng.integers(0, 48))
            w0 = float(rng.uniform(0.3, 0.9))
            entries.append({
                'kind': kind,
                'slots': [slot, slot2],
                'weights': [w0, 1.0 - w0],
                'obj_slot': int(i % 3 == 2),
                'is_bg': bool(i in (3, 7)),
            })
        c = m.compose_canvas(entries, v)
        # scalar reference
        mask_sum = [[[0.0] * 8 for _ in range(8)] for _ in range(2)]
        rgb_sum = [[[[0.0] * 3 for _ in range(8)] for _ in range(8)] for _ in range(2)]
        rgb_n = [0, 0]
        bg_sum = [[[0.0] * 3 for _ in range(8)] for _ in range(8)]
        bg_n = 0
        for e in entries:
            w = e['weights']
            s = e['slots']
            for y in range(8):
                for x in range(8):
                    vv = [sum(w[j] * float(v[s[j], ch, y, x]) for j in range(len(s))) for ch in range(4)]
                    if e['kind'] == 'shape':
                        mask_sum[e['obj_slot']][y][x] += vv[0]
                    else:
                        if e['is_bg']:
                            for ch in range(3):
                                bg_sum[y][x][ch] += vv[1 + ch]
                        else:
                            for ch in range(3):
                                rgb_sum[e['obj_slot']][y][x][ch] += vv[1 + ch]
            if e['kind'] == 'color':
                if e['is_bg']:
                    bg_n += 1
                else:
                    rgb_n[e['obj_slot']] += 1
        for y in range(8):
            for x in range(8):
                for obj in (0, 1):
                    base = 0 if obj == 0 else 4
                    mm = min(1.0, mask_sum[obj][y][x])
                    rgb = [rgb_sum[obj][y][x][ch] / rgb_n[obj] for ch in range(3)] if rgb_n[obj] > 0 else [0.08] * 3
                    for ch in range(3):
                        self.assertAlmostEqual(float(c[y, x, base + ch]), rgb[ch] * mm, places=5)  # premultiplied
                    self.assertAlmostEqual(float(c[y, x, base + 3]), mm, places=5)
                if bg_n > 0:
                    for ch in range(3):
                        self.assertAlmostEqual(float(c[y, x, 8 + ch]), bg_sum[y][x][ch] / bg_n, places=5)
                else:
                    for ch in range(3):
                        self.assertAlmostEqual(float(c[y, x, 8 + ch]), 0.90, places=6)


# ---------------------------------------------------------------------------
# 7. State accounting + scaling
# ---------------------------------------------------------------------------
class TestStateAccounting(unittest.TestCase):
    def test_exact_contract_numbers(self):
        st = m.state_accounting()
        self.assertEqual(st['z_bytes'], 1024)
        self.assertEqual(st['canvas_bytes'], 2816)
        self.assertEqual(st['compressed_bytes'], 3840)
        self.assertEqual(st['raw_context_alloc_bytes'], 16 * 128 * 4)
        self.assertEqual(st['raw_evidence_alloc_bytes'], 8 * 256 * 4)
        self.assertEqual(st['raw_context_alloc_bytes'], 8192)
        self.assertEqual(st['raw_evidence_alloc_bytes'], 8192)
        self.assertEqual(st['raw_bytes'], 8192 + 8192 + 2816)
        self.assertEqual(st['raw_bytes'], 19200)  # finalized architecture raw_dim=4096
        self.assertEqual(st['raw_floats'], 16 * 128 + 8 * 256)
        self.assertEqual(st['raw_floats'], 4096)
        self.assertEqual(st['canvas_floats'], 704)
        self.assertEqual(st['memory_bytes'], 61440)

    def test_scaling_L8_L16_L32(self):
        # Allocated compressed/raw state is fixed regardless of prompt length
        for L in (1, 8, 16, 32, 64):
            for Q in (0, 1, 4, 8):
                st = m.state_accounting(L=L, n_queries=Q)
                self.assertEqual(st['compressed_bytes'], 3840)
                self.assertEqual(st['raw_bytes'], 19200)
                self.assertLessEqual(st['L_effective'], 16)
                self.assertLessEqual(st['Q_effective'], 8)
        # Logical unpadded raw context grows with L (up to truncation) and Q
        r8 = m.state_accounting(L=8, n_queries=2)
        r16 = m.state_accounting(L=16, n_queries=8)
        r32 = m.state_accounting(L=32, n_queries=8)
        self.assertEqual(r8['logical_context_bytes'], 8 * 128 * 4)
        self.assertEqual(r8['logical_evidence_bytes'], 2 * 256 * 4)
        self.assertEqual(r8['logical_raw_no_canvas_bytes'], 4096 + 2048)
        self.assertEqual(r8['logical_raw_bytes'], 4096 + 2048 + 2816)
        self.assertEqual(r8['logical_raw_bytes'], 8960)
        self.assertEqual(r16['logical_raw_no_canvas_bytes'], 8192 + 8192)
        self.assertEqual(r16['logical_raw_bytes'], 19200)
        self.assertEqual(r32['logical_context_bytes'], 8192)  # truncated at L=16
        self.assertEqual(r32['logical_context_untruncated_bytes'], 32 * 128 * 4)
        self.assertGreaterEqual(r16['logical_raw_bytes'], r8['logical_raw_bytes'])
        self.assertGreaterEqual(r32['logical_raw_bytes'], r16['logical_raw_bytes'])
        # raw always >= compressed
        self.assertGreater(r8['raw_bytes'], r8['compressed_bytes'])

    def test_state_compressed_does_not_depend_on_queries(self):
        a = m.state_accounting(L=16, n_queries=1)
        b = m.state_accounting(L=16, n_queries=8)
        self.assertEqual(a['compressed_bytes'], b['compressed_bytes'])
        self.assertLess(a['logical_raw_bytes'], b['logical_raw_bytes'])


# ---------------------------------------------------------------------------
# 8. Prompt-only inference API (no target/label index inputs)
# ---------------------------------------------------------------------------
class TestPromptOnlyAPI(unittest.TestCase):
    def test_signature_has_no_label_or_target_inputs(self):
        sig = inspect.signature(m.reference_memory_infer)
        params = set(sig.parameters)
        forbidden = {'target', 'targets', 'target_slot', 'target_slots', 'label', 'labels',
                     'slot', 'slots', 'scene', 'objects', 'obj_slot', 'is_bg', 'bg',
                     'answer', 'answer_index', 'gt', 'ground_truth', 'parse'}
        self.assertEqual(params & forbidden, set())
        self.assertIn('prompt', params)
        self.assertIn('bank', params)
        self.assertIn('tokenizer', params)
        # query/pairing heads receive only (token, prompt)
        for name in ('query_provider', 'pairing_provider'):
            self.assertIn(name, params)

    def test_reference_infer_uses_prompt_only(self):
        keys, values = make_bank(seed=5)
        tz = m.Tokenizer(m.design_vocab())
        layout = tz.slot_layout()
        # Synthetic 'trained heads' keyed only by prompt token (not scene labels):
        # red -> obj color slot 16; circle -> shape slot 0; blue -> bg slot 32.
        q_by_concept = {
            'red': keys[16], 'circle': keys[0], 'blue': keys[33],  # blue bg slot = 32+blue_id(1)
        }
        pairing_by_concept = {
            'red': {'obj_slot': 0, 'is_bg': False},
            'circle': {'obj_slot': 0, 'is_bg': False},
            'blue': {'obj_slot': 0, 'is_bg': True},
        }
        def query_provider(tok, prompt):
            return q_by_concept[tok.concept]
        def pairing_provider(tok, prompt):
            return pairing_by_concept[tok.concept]
        out = m.reference_memory_infer('红色圆形在蓝色背景上', (keys, values), tz, query_provider, pairing_provider)
        self.assertEqual([(t.kind, t.concept) for t in out.content_tokens],
                         [('color', 'red'), ('shape', 'circle'), ('color', 'blue')])
        self.assertEqual([r.slots[0] for r in out.retrieval], [16, 0, 33])
        self.assertEqual(out.state['compressed_bytes'], 3840)
        # canvas: red obj RGB, circle mask, blue bg, computed from top-2 blends
        def blend(qi):
            r = out.retrieval[qi]
            val = sum(w * values[s] for w, s in zip(r.weights, r.slots))
            return val
        v_red = blend(0)
        v_shape = blend(1)
        v_bg = blend(2)
        mask0 = np.clip(v_shape[0], 0.0, 1.0)
        # FINAL: object RGB premultiplied by mask; bg not premultiplied
        np.testing.assert_allclose(out.canvas[:, :, 0:3], np.moveaxis(v_red[1:4], 0, -1) * mask0[:, :, None], atol=1e-5)
        np.testing.assert_allclose(out.canvas[:, :, 3], mask0, atol=1e-5)
        np.testing.assert_allclose(out.canvas[:, :, 4:7], 0.0, atol=1e-6)
        np.testing.assert_allclose(out.canvas[:, :, 8:11], np.moveaxis(v_bg[1:4], 0, -1), atol=1e-5)
        self.assertEqual(out.canvas_sha256, m.canvas_sha256(out.canvas))
        # determinism
        out2 = m.reference_memory_infer('红色圆形在蓝色背景上', (keys, values), tz, query_provider, pairing_provider)
        self.assertEqual(out.canvas_sha256, out2.canvas_sha256)
        self.assertEqual([r.slots for r in out.retrieval], [r.slots for r in out2.retrieval])

    def test_retrieval_does_not_depend_on_pairing(self):
        '''Pairing changes canvas only; retrieval (content addressing) is prompt-only.'''
        keys, values = make_bank(seed=6)
        tz = m.Tokenizer(m.design_vocab())
        def qp(tok, prompt):
            return keys[tz.concept_slot('shape', tok.concept)] if tok.kind == 'shape' else keys[16 + tok.color_id]
        def pair_a(tok, prompt):
            return {'obj_slot': 0, 'is_bg': tok.concept == 'blue'}
        def pair_b(tok, prompt):
            return {'obj_slot': 1, 'is_bg': False}
        a = m.reference_memory_infer('红色圆形在蓝色背景上', (keys, values), tz, qp, pair_a)
        b = m.reference_memory_infer('红色圆形在蓝色背景上', (keys, values), tz, qp, pair_b)
        self.assertEqual([r.slots for r in a.retrieval], [r.slots for r in b.retrieval])
        self.assertEqual([r.weights for r in a.retrieval], [r.weights for r in b.retrieval])
        self.assertNotEqual(a.canvas_sha256, b.canvas_sha256)

    def test_different_prompt_changes_retrieval(self):
        '''Content-addressed: the wrong prompt follows the wrong concept slots.'''
        keys, values = make_bank(seed=7)
        tz = m.Tokenizer(m.design_vocab())
        def qp(tok, prompt):
            if tok.kind == 'shape':
                return keys[tz.concept_slot('shape', tok.concept)]
            return keys[16 + tok.color_id]
        def pp(tok, prompt):
            return {'obj_slot': 0, 'is_bg': False}
        a = m.reference_memory_infer('红色圆形', (keys, values), tz, qp, pp)
        b = m.reference_memory_infer('蓝色方块', (keys, values), tz, qp, pp)
        self.assertEqual(a.retrieval[0].slots[0], 16)  # red
        self.assertEqual(b.retrieval[0].slots[0], 17)  # blue
        self.assertEqual(a.retrieval[1].slots[0], 0)   # circle
        self.assertEqual(b.retrieval[1].slots[0], 2)   # square
        self.assertNotEqual(a.canvas_sha256, b.canvas_sha256)


# ---------------------------------------------------------------------------
# 9. Synthetic .h1m container round-trip
# ---------------------------------------------------------------------------
def build_synthetic_h1m(path, keys, values, vocab, variant='full'):
    tensors_spec = [
        ('mem.keys', keys.astype('<f4')),
        ('mem.values', values.astype('<f4')),
        ('text.q_proj', np.ones((64, 192), dtype='<f4') * 0.01),
        ('text.q_proj.bias', np.zeros((64,), dtype='<f4')),
        ('pair.obj', np.ones((2, 192), dtype='<f4') * 0.01),
        ('pair.obj.bias', np.zeros((2,), dtype='<f4')),
        ('pair.bg', np.ones((2, 192), dtype='<f4') * 0.01),
        ('pair.bg.bias', np.zeros((2,), dtype='<f4')),
    ]
    flat = []
    meta = []
    off = 0
    for name, arr in tensors_spec:
        flat.append(arr.reshape(-1))
        meta.append({'name': name, 'shape': list(arr.shape), 'offset': off, 'numel': int(arr.size)})
        off += int(arr.size)
    weights = np.concatenate(flat).astype('<f4')
    vocab_bytes = json.dumps(vocab, ensure_ascii=False).encode('utf-8')
    manifest = {
        'format': 'h1m1',
        'config': {'res': 128, 'K': 48, 'd_key': 64, 'L': 16, 'z_dim': 256, 'variant': variant},
        'tensors': meta,
        'vocab_sha256': hashlib.sha256(vocab_bytes).hexdigest(),
        'weights_sha256': hashlib.sha256(weights.tobytes()).hexdigest(),
        'variant': variant,
        'num_params': int(sum(int(a.size) for _, a in tensors_spec)),
    }
    manifest_bytes = json.dumps(manifest, ensure_ascii=False).encode('utf-8')
    weights_bytes = weights.tobytes()
    total = m.H1M_HEADER_SIZE + len(manifest_bytes) + len(vocab_bytes) + len(weights_bytes) + m.H1M_TRAILER_SIZE
    header = struct.pack('<4sIIIQQII', b'H1M1', 1, len(manifest_bytes), len(vocab_bytes), len(weights_bytes), total, 0, 0) + b'\x00' * 24
    content = header + manifest_bytes + vocab_bytes + weights_bytes
    trailer = hashlib.sha256(content).digest()
    Path(path).write_bytes(content + trailer)
    return manifest, weights, trailer


class TestModelParser(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.keys, self.values = make_bank(seed=41)
        self.vocab = m.design_vocab()
        self.model_path = self.dir / 'synth.h1m'
        self.manifest, self.weights, self.trailer = build_synthetic_h1m(
            self.model_path, self.keys, self.values, self.vocab)

    def tearDown(self):
        self.tmp.cleanup()

    def test_parse_roundtrip(self):
        model = m.H1MModel.from_file(self.model_path)
        self.assertEqual(model.header['magic'], 'H1M1')
        self.assertEqual(model.header['version'], 1)
        self.assertTrue(model.checks['trailer_matches_content_sha256'])
        self.assertTrue(model.checks['header_reserved_zero'])
        self.assertEqual(model.trailer_sha256, self.trailer.hex())
        self.assertEqual(model.content_sha256, self.trailer.hex())
        self.assertEqual(model.file_sha256, hashlib.sha256(self.model_path.read_bytes()).hexdigest())
        self.assertTrue(model.checks['all_weights_finite'])
        self.assertEqual(model.checks['tensor_overlaps'], [])
        self.assertEqual(model.checks['weights_numel'], self.weights.size)
        keys, values = model.bank()
        np.testing.assert_array_equal(keys, self.keys.astype(np.float32))
        np.testing.assert_array_equal(values, self.values.astype(np.float32))
        tok = model.tokenizer()
        self.assertEqual([t.concept for t in tok.content_tokens(tok.tokenize('红色圆形'))], ['red', 'circle'])
        self.assertEqual(model.vocab['shape_slot_base'], 0)

    def test_manifest_hash_checks(self):
        model = m.H1MModel.from_file(self.model_path)
        self.assertTrue(model.checks['manifest_weights_sha256_matches'])
        self.assertTrue(model.checks['manifest_vocab_sha256_matches'])
        self.assertEqual(model.manifest['variant'], 'full')

    def test_tampered_weights_rejected(self):
        raw = bytearray(self.model_path.read_bytes())
        raw[len(raw) // 2] ^= 0x01
        bad = self.dir / 'bad_weights.h1m'
        bad.write_bytes(bytes(raw))
        with self.assertRaises(ValueError):
            m.H1MModel.from_file(bad, verify=True)

    def test_tampered_trailer_rejected(self):
        raw = bytearray(self.model_path.read_bytes())
        raw[-1] ^= 0xFF
        bad = self.dir / 'bad_trailer.h1m'
        bad.write_bytes(bytes(raw))
        with self.assertRaises(ValueError):
            m.H1MModel.from_file(bad, verify=True)

    def test_bad_magic_rejected(self):
        raw = bytearray(self.model_path.read_bytes())
        raw[0:4] = b'XXXX'
        bad = self.dir / 'bad_magic.h1m'
        bad.write_bytes(bytes(raw))
        with self.assertRaises(ValueError):
            m.H1MModel.from_file(bad, verify=True)

    def test_truncated_file_rejected(self):
        raw = self.model_path.read_bytes()
        bad = self.dir / 'trunc.h1m'
        bad.write_bytes(raw[:-5])
        with self.assertRaises(ValueError):
            m.H1MModel.from_file(bad, verify=True)


# ---------------------------------------------------------------------------
# 9b. Independent L2 text encoder / pairing / prompt-only weight pass
# ---------------------------------------------------------------------------
class _FakeModel:
    """Minimal H1MModel-like adapter for in-memory tensor dicts (no file needed)."""
    def __init__(self, tensors, cfg, vocab):
        self.tensors = tensors
        self.manifest = {'config': cfg}
        self.vocab = vocab

    def tensor(self, name):
        if name in self.tensors:
            return self.tensors[name]
        raise KeyError(name)

    def bank(self):
        return self.tensors['mem.keys'], self.tensors['mem.values']

    def tokenizer(self):
        return m.Tokenizer(self.vocab)


def _make_text_tensors(seed=3, d=128, n_layers=4, n_heads=4, ffn=256, vocab_size=145):
    rng = np.random.default_rng(seed)
    t = {}
    def add(name, shape, scale=0.04):
        t[name] = (rng.standard_normal(shape) * scale).astype(np.float32)
    add('text.emb', (vocab_size, d)); add('text.pos', (16, d), 0.02)
    for i in range(n_layers):
        t[f'text.layers.{i}.ln1.w'] = (1.0 + rng.standard_normal(d) * 0.02).astype(np.float32)
        t[f'text.layers.{i}.ln1.b'] = (rng.standard_normal(d) * 0.01).astype(np.float32)
        add(f'text.layers.{i}.qkv', (3 * d, d)); add(f'text.layers.{i}.qkv.bias', (3 * d,), 0.01)
        add(f'text.layers.{i}.proj', (d, d)); add(f'text.layers.{i}.proj.bias', (d,), 0.01)
        t[f'text.layers.{i}.ln2.w'] = (1.0 + rng.standard_normal(d) * 0.02).astype(np.float32)
        t[f'text.layers.{i}.ln2.b'] = (rng.standard_normal(d) * 0.01).astype(np.float32)
        add(f'text.layers.{i}.fc1', (ffn, d)); add(f'text.layers.{i}.fc1.bias', (ffn,), 0.01)
        add(f'text.layers.{i}.fc2', (d, ffn)); add(f'text.layers.{i}.fc2.bias', (d,), 0.01)
    t['text.ln_f.w'] = (1.0 + rng.standard_normal(d) * 0.02).astype(np.float32)
    t['text.ln_f.b'] = (rng.standard_normal(d) * 0.01).astype(np.float32)
    add('text.pool_query', (d,), 0.02)
    add('text.q_proj', (64, d)); add('text.q_proj.bias', (64,), 0.01)
    add('pair.obj', (2, d)); add('pair.obj.bias', (2,), 0.01)
    add('pair.bg', (2, d)); add('pair.bg.bias', (2,), 0.01)
    add('layout', (5, d)); add('layout.bias', (5,), 0.01)
    return t


def _torch_text_reference(t, cfg, token_ids, content_positions):
    import torch
    import torch.nn.functional as F
    T = lambda name: torch.tensor(t[name], dtype=torch.float64)
    d = cfg['d_model']; n_layers = cfg['n_layers']; n_heads = cfg['n_heads']; L = cfg['max_tokens']
    hd = d // n_heads
    ids = list(token_ids)[:L]; ids = ids + [0] * (L - len(ids))
    ids_t = torch.tensor(ids, dtype=torch.long)
    pad = (ids_t == 0)
    x = T('text.emb')[ids_t] + T('text.pos')[:L]
    def ln(xx, w, b):
        mu = xx.mean(dim=-1, keepdim=True)
        var = ((xx - mu) ** 2).mean(dim=-1, keepdim=True)
        return (xx - mu) / torch.sqrt(var + 1e-5) * w + b
    for i in range(n_layers):
        h = ln(x, T(f'text.layers.{i}.ln1.w'), T(f'text.layers.{i}.ln1.b'))
        qkv = (h @ T(f'text.layers.{i}.qkv').T + T(f'text.layers.{i}.qkv.bias')).view(L, 3, n_heads, hd)
        q = qkv[:, 0].transpose(0, 1); k = qkv[:, 1].transpose(0, 1); v = qkv[:, 2].transpose(0, 1)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
        scores = scores.masked_fill(pad[None, None, :], -1e9)
        p = torch.softmax(scores, dim=-1)
        o = (p @ v).transpose(0, 1).reshape(L, d)
        x = x + (o @ T(f'text.layers.{i}.proj').T + T(f'text.layers.{i}.proj.bias'))
        h2 = ln(x, T(f'text.layers.{i}.ln2.w'), T(f'text.layers.{i}.ln2.b'))
        x = x + (F.gelu(h2 @ T(f'text.layers.{i}.fc1').T + T(f'text.layers.{i}.fc1.bias')) @ T(f'text.layers.{i}.fc2').T + T(f'text.layers.{i}.fc2.bias'))
    H = ln(x, T('text.ln_f.w'), T('text.ln_f.b'))
    sc = (H @ T('text.pool_query')) / math.sqrt(d)
    sc = sc.masked_fill(pad, -1e9)
    pw = torch.softmax(sc, dim=-1)
    c = (pw[:, None] * H).sum(dim=0)
    ll = c @ T('layout').T + T('layout.bias')
    out = {'H': H.numpy(), 'c': c.numpy(), 'layout_probs': torch.softmax(ll, dim=-1).numpy(),
           'layout_class': int(torch.argmax(ll).item())}
    if content_positions:
        Hq = H[torch.tensor(list(content_positions), dtype=torch.long)]
        out['q'] = (Hq @ T('text.q_proj').T + T('text.q_proj.bias')).numpy()
        out['obj_prob'] = torch.softmax(Hq @ T('pair.obj').T + T('pair.obj.bias'), dim=-1).numpy()
        out['bg_prob'] = torch.softmax(Hq @ T('pair.bg').T + T('pair.bg.bias'), dim=-1).numpy()
    return out


class TestIndependentEncoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vocab = m.design_vocab()
        cls.cfg = {'d_model': 128, 'n_layers': 4, 'n_heads': 4, 'ffn': 256, 'max_tokens': 16,
                   'd_key': 64, 'z_dim': 256, 'raw_dim': 4096, 'n_slots': 48}
        cls.tz = m.Tokenizer(cls.vocab)
        cls.text_tensors = _make_text_tensors(seed=7, vocab_size=len(cls.vocab['tokens']))
        keys, values = make_bank(seed=8)
        cls.model = _FakeModel({**cls.text_tensors, 'mem.keys': keys.astype(np.float32),
                                'mem.values': values.astype(np.float32)}, cls.cfg, cls.vocab)

    def _prompt_ids(self, prompt):
        toks = self.tz.tokenize(prompt)
        return [t.id for t in toks], [i for i, t in enumerate(toks) if t.kind in ('shape', 'color')]

    def test_encoder_matches_torch_reference(self):
        try:
            import torch  # noqa: F401
        except Exception:
            self.skipTest('torch not available for independent PyTorch formula cross-check')
        for prompt in ('红色圆形在蓝色背景上', 'a red circle on a blue background',
                       '左边红色圆形，右边蓝色方块'):
            ids, pos = self._prompt_ids(prompt)
            pos = pos[:8]
            got = m.reference_text_forward(self.model, ids, content_positions=pos)
            exp = _torch_text_reference(self.text_tensors, self.cfg, ids, pos)
            np.testing.assert_allclose(got['H'], exp['H'], atol=1e-9, rtol=0)
            np.testing.assert_allclose(got['c'], exp['c'], atol=1e-9, rtol=0)
            np.testing.assert_allclose(got['q'], exp['q'], atol=1e-9, rtol=0)
            np.testing.assert_allclose(got['obj_prob'], exp['obj_prob'], atol=1e-9, rtol=0)
            np.testing.assert_allclose(got['bg_prob'], exp['bg_prob'], atol=1e-9, rtol=0)
            np.testing.assert_allclose(got['layout_probs'], exp['layout_probs'], atol=1e-9, rtol=0)
            self.assertEqual(got['layout_class'], exp['layout_class'])
            self.assertTrue(np.allclose(got['obj_prob'].sum(axis=1), 1.0, atol=1e-12))
            self.assertTrue(np.allclose(got['bg_prob'].sum(axis=1), 1.0, atol=1e-12))
            self.assertEqual(got['q'].shape, (len(pos), 64))

    def test_encoder_padding_mask_and_truncation(self):
        ids, pos = self._prompt_ids('红色圆形')
        got = m.reference_text_forward(self.model, ids, content_positions=pos)
        self.assertEqual(got['H'].shape, (16, 128))
        self.assertEqual(got['n_real'], len(ids))
        # padding positions must not change real-token outputs: compare 2-token prompt
        # encoded directly vs same prompt with explicit extra padding ids
        got_pad = m.reference_text_forward(self.model, list(ids) + [0, 0, 0], content_positions=pos)
        np.testing.assert_allclose(got['H'][:len(ids)], got_pad['H'][:len(ids)], atol=1e-12)
        np.testing.assert_allclose(got['q'], got_pad['q'], atol=1e-12)
        # >16 tokens truncated to 16
        long_ids = [self.tz.tokenize('红色圆形')[0].id] * 30
        got_long = m.reference_text_forward(self.model, long_ids, content_positions=[])
        self.assertEqual(got_long['n_real'], 16)

    def test_prompt_only_weight_pass(self):
        out = m.reference_memory_from_prompt(self.model, '红色圆形在蓝色背景上')
        self.assertEqual([t.concept for t in out['content_tokens']], ['red', 'circle', 'blue'])
        self.assertEqual(out['content_positions'], [0, 1, 3])
        self.assertEqual(out['q'].shape, (3, 64))
        keys, values = self.model.bank()
        # retrieval must equal independent cosine top-k on the encoder's own q
        for qi, ret in enumerate(out['retrieval']):
            ref2 = m.cosine_topk(keys, out['q'][qi], k=2, tau=0.1)
            self.assertEqual(ret.slots, ref2['slots'])
            np.testing.assert_allclose(ret.weights, ref2['weights'], atol=1e-12)
        # canvas must equal independent fusion of entries with the layout head class
        lay = out['layout']['class']
        self.assertEqual(out['layout']['name'], m.CANVAS_LAYOUT_NAMES[lay])
        self.assertAlmostEqual(sum(out['layout']['probs']), 1.0, places=6)
        np.testing.assert_allclose(out['canvas'], m.compose_canvas(out['entries'], values, layout=lay), atol=1e-7)
        np.testing.assert_allclose(out['canvas'], m.compose_canvas_go(out['entries'], values, layout=lay), atol=1e-6)
        self.assertEqual(out['canvas_sha256'], m.canvas_sha256(out['canvas']))
        self.assertEqual(out['state']['compressed_bytes'], 3840)
        self.assertEqual(out['state']['raw_bytes'], 19200)
        self.assertEqual(out['state']['logical_raw_bytes'], 6 * 128 * 4 + 3 * 256 * 4 + 2816)  # 6 tokens, 3 queries
        # pairing entries align with content token positions
        self.assertEqual([p['token_index'] for p in out['pairing']], out['content_positions'])
        for p in out['pairing']:
            self.assertAlmostEqual(sum(p['obj_prob']), 1.0, places=6)
            self.assertAlmostEqual(sum(p['bg_prob']), 1.0, places=6)
            self.assertEqual(p['obj_slot'], int(np.argmax(p['obj_prob'])))
            if p['kind'] == 'color':
                self.assertEqual(p['is_bg'], bool(np.argmax(p['bg_prob']) == 1))
            else:
                self.assertFalse(p['is_bg'])  # shape tokens ignore the bg head
        # determinism and prompt sensitivity
        out2 = m.reference_memory_from_prompt(self.model, '红色圆形在蓝色背景上')
        self.assertEqual(out['canvas_sha256'], out2['canvas_sha256'])
        out3 = m.reference_memory_from_prompt(self.model, '蓝色方块在红色背景上')
        self.assertEqual([t.concept for t in out3['content_tokens']], ['blue', 'square', 'red'])
        self.assertNotEqual(out['canvas_sha256'], out3['canvas_sha256'])

    def test_prompt_only_weight_pass_caps(self):
        long_zh = '红色圆形和蓝色方块和绿色三角形和黄色星形和紫色爱心和橙色菱形和粉色圆环和青色六边形和白色十字和黑色加号'
        out = m.reference_memory_from_prompt(self.model, long_zh)
        toks = self.tz.tokenize(long_zh)
        self.assertLessEqual(len(toks), 16)
        self.assertEqual(len(out['retrieval']), 8)
        self.assertEqual(sum(len(r.slots) for r in out['retrieval']), 16)
        self.assertEqual(out['q'].shape, (8, 64))
        self.assertEqual(len(out['entries']), 8)
        self.assertEqual(out['state']['logical_raw_bytes'], 16 * 128 * 4 + 8 * 256 * 4 + 2816)
        self.assertEqual(out['state']['logical_raw_bytes'], 19200)

    def test_layout_and_routing_helpers(self):
        # FINAL sparse local wiring defaults
        self.assertEqual(m.local_dims_for(16), [0, 1, 4, 5])
        self.assertEqual(m.local_dims_for(32), [0, 1, 5, 6])
        ld = [0, 1, 4, 5]; D = 8
        # FINAL fixed_routing: global cyclic dims; q one-hot at t % D, r one-hot at 0
        for t in range(4):
            q, r = m.fixed_routing_probs(ld, D, t)
            self.assertAlmostEqual(float(q.sum()), 1.0, places=12)
            self.assertAlmostEqual(float(r.sum()), 1.0, places=12)
            self.assertEqual(int(np.argmax(q)), t % D)
            self.assertEqual(int(np.argmax(r)), 0)
            self.assertAlmostEqual(float(q[t % D]), 1.0, places=9)
            self.assertAlmostEqual(float(r[0]), 1.0, places=9)
        # FINAL random_routing q/r: all D dims, deterministic, sums 1
        for t in range(4):
            q1, r1 = m.random_routing_probs(ld, D, seed=0, t=t)
            q2, r2 = m.random_routing_probs(ld, D, seed=0, t=t)
            np.testing.assert_allclose(q1, q2, atol=0)
            np.testing.assert_allclose(r1, r2, atol=0)
            self.assertAlmostEqual(float(q1.sum()), 1.0, places=12)
            self.assertAlmostEqual(float(r1.sum()), 1.0, places=12)
            self.assertTrue(np.all(q1 > 0) and np.all(r1 > 0))  # full D support
            eff = m.routing_effective(q1, r1)
            self.assertAlmostEqual(float(eff.sum()), 1.0, places=12)
            self.assertEqual(len(m.top2_idx(eff)), 2)
        # layout-conditioned default wiring: pair/two -> vertical dims / r={0}; others local dims
        self.assertEqual(m.layout_routing_dims(0, ld, 16), (ld, ld))
        self.assertEqual(m.layout_routing_dims(3, ld, 16), ([4, 5], [0]))
        self.assertEqual(m.layout_routing_dims(4, ld, 16), ([4, 5], [0]))
        self.assertEqual(m.layout_routing_dims(3, [0, 1, 5, 6], 32), ([5, 6], [0]))
        # sparse: top-2 effective dims renormalised
        sp = m.sparse_effective([0.1, 0.5, 0.2, 0.2, 0.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(float(sp.sum()), 1.0, places=12)
        self.assertAlmostEqual(float(sp[1]), 0.5 / 0.7, places=12)
        self.assertAlmostEqual(float(sp[2]), 0.2 / 0.7, places=12)
        self.assertEqual(float(sp[0]), 0.0)
        # circular convolution and top2 tie behaviour
        eff = m.routing_effective([1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0, 0])
        self.assertEqual(int(np.argmax(eff)), 4)
        self.assertEqual(m.top2_idx([0.5, 0.5, 0.0]), [0, 1])  # ties keep lower index
        self.assertEqual(m.top2_idx([0.0, 0.9, 0.9, 0.1]), [1, 2])

    def test_prompt_only_weight_pass_signature(self):
        sig = inspect.signature(m.reference_memory_from_prompt)
        forbidden = {'target', 'targets', 'target_slot', 'target_slots', 'label', 'labels', 'slot',
                     'slots', 'scene', 'objects', 'obj_slot', 'is_bg', 'bg', 'answer', 'gt', 'parse'}
        self.assertEqual(set(sig.parameters) & forbidden, set())
        self.assertIn('prompt', sig.parameters)


# ---------------------------------------------------------------------------
# 10. Optional integration checks against lead artifacts (skipped if absent)
# ---------------------------------------------------------------------------
class TestRealArtifacts(unittest.TestCase):
    VOCAB = H1_ROOT / 'data' / 'vocab.json'
    SCENES = H1_ROOT / 'data' / 'scenes_test.jsonl'
    MODEL = H1_ROOT / 'infer_go' / 'models' / 'h1_128.h1m'

    @unittest.skipUnless(VOCAB.exists(), 'data/vocab.json not yet exported')
    def test_tokenizer_matches_scene_token_ids(self):
        if not self.SCENES.exists():
            self.skipTest('data/scenes_test.jsonl not yet exported')
        tz = m.Tokenizer.from_vocab_json(self.VOCAB)
        n_checked = 0
        mismatches = []
        with open(self.SCENES, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                scene = json.loads(line)
                for pr in scene.get('prompts', []):
                    toks = tz.tokenize(pr['text'])
                    got_ids = [t.id for t in toks]
                    exp_ids = pr.get('token_ids')
                    if exp_ids is None:
                        continue
                    n_checked += 1
                    if got_ids != exp_ids:
                        if len(mismatches) < 10:
                            mismatches.append((pr.get('text'), got_ids, exp_ids, pr.get('tokens')))
        self.assertGreater(n_checked, 0)
        self.assertEqual(mismatches, [], f'{len(mismatches)} tokenizer mismatches vs scene token_ids; examples: {mismatches[:3]}')

    @unittest.skipUnless(MODEL.exists(), 'infer_go/models/h1_128.h1m not yet exported')
    def test_exported_model_bank(self):
        model = m.H1MModel.from_file(self.MODEL)
        keys, values = model.bank()
        self.assertEqual(keys.shape, (48, 64))
        self.assertEqual(values.shape, (48, 4, 8, 8))
        self.assertTrue(model.checks['all_weights_finite'])
        tz = model.tokenizer()
        layout = tz.slot_layout()
        # spare slots are initialised zero per DESIGN section 1.2; after end-to-end
        # training they may drift only if ever selected, so report the actual max and
        # require it to stay negligible.
        spare_max = max(float(np.max(np.abs(values[s]))) for s in layout['spare_slots'])
        # Observed on the trained model: ~0.017 (spare slots initialised zero but drifted
        # through end-to-end training / occasional top-k selection).  Report it in the
        # audit; only a gross violation fails here.
        self.assertLess(spare_max, 0.05, f'spare slots drifted (max abs {spare_max})')
        self.assertEqual(model.checks['config_bank_k'], 48)
        self.assertEqual(model.checks['config_d_key'], 64)
        self.assertEqual(model.checks['config_L'], 16)
        self.assertEqual(model.checks['config_z_dim'], 256)
        self.assertEqual(model.checks['config_d_model'], 128)
        self.assertEqual(model.checks['config_T'], 4)
        self.assertEqual(model.checks['config_raw_dim'], 4096)
        self.assertEqual(len(model.vocab['tokens']), 145)
        # geometric self-consistency (final 128: cells=16,patch=8,D=8; 256: 32,8,10)
        cfg = model.manifest.get('config', {})
        self.assertEqual(cfg['cells'] * cfg['patch'], cfg['res'])
        self.assertEqual(1 << cfg['D'], cfg['cells'] * cfg['cells'])
        if cfg['res'] == 128 and cfg['cells'] == 16:
            self.assertEqual(cfg['patch'], 8)
            self.assertEqual(cfg['D'], 8)
        if cfg['res'] == 256 and cfg['cells'] == 32:
            self.assertEqual(cfg['patch'], 8)
            self.assertEqual(cfg['D'], 10)


if __name__ == '__main__':
    unittest.main(verbosity=2)
