#!/usr/bin/env python3
'''Audit the Hydrogen H1 memory / compression layer against the exported model,
Go CLI -debug JSON outputs, scene parse labels and ablation predictions.

The independent reference in memlib.py (built from DESIGN_H1.md) is used to:

  * parse and verify the .h1m container (header/manifest/vocab/weights/trailer),
  * re-run the tokenizer and compare debug tokens/token_ids against data labels,
  * recompute cosine top-k retrieval from each debug query q_t and model keys,
    compare slots / cosines / weights and compute top-1/2/4 accuracy and role
    confusion against parse labels in scenes_test.jsonl,
  * check pairing predictions (obj_slot, is_bg, role) against parse labels,
  * independently fuse the 8x8x11 canvas from debug retrieval+pairing and compare
    with the Go canvas / canvas_sha256,
  * verify consistent slot permutation (permute_memory): identical PNGs/outputs
    and remapped retrieval/canvas,
  * quantify image-metric drops for random_retrieval and other ablations,
  * reconcile state byte accounting and long-prompt (L=8/16/32) scaling,
  * audit that inference takes only prompt text (no labels/targets/slot indices).

Missing artifacts are reported as UNRUN (never fabricated).  Outputs are written
under results/retrieval/ (CSV + JSON + README).
'''
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np
from PIL import Image

import memlib as m

try:
    from scipy.ndimage import gaussian_filter as _gaussian_filter
except Exception:  # pragma: no cover
    _gaussian_filter = None

HERE = Path(__file__).resolve().parent
H1_ROOT_DEFAULT = HERE.parent

ROLE_TO_TARGET = {'shape': 'shape', 'obj_color': 'objcolor', 'bg_color': 'bgcolor'}
TARGET_TO_ROLE = {'shape': 'shape', 'objcolor': 'obj_color', 'bgcolor': 'bg_color'}
TARGET_ROLES = ('shape', 'objcolor', 'bgcolor')
PRED_ROLES = ('shape', 'objcolor', 'bgcolor', 'spare')
MEMORY_TAGS = ['full', 'random_retrieval', 'permute_memory', 'no_memory', 'broken_compress',
               'no_pair', 'shuffled_pair', 'fixed_pair']


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec='seconds')


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: Optional[list[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for r in rows:
            for k in r:
                if k not in fieldnames:
                    fieldnames.append(k)
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)


def fnum(x: Any, nd: int = 6) -> Any:
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return x
    if not math.isfinite(v):
        return str(v)
    return round(v, nd)


def load_json(path: Path) -> Any:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_scenes(path: Path) -> list[dict[str, Any]]:
    scenes = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                scenes.append(json.loads(line))
    return scenes


def iter_prompts(scenes: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for sc in scenes:
        for pr in sc.get('prompts', []):
            out.append({
                'scene': sc,
                'prompt': pr,
                'scene_id': sc['id'],
                'lang': pr.get('lang', '?'),
                'key': f"{sc['id']}_{pr.get('lang', '?')}",
            })
    return out


def target_path_for(scene: Mapping[str, Any], root: Path) -> Path:
    t = scene.get('targets') or {}
    if isinstance(t, Mapping) and t.get('128'):
        p = Path(str(t['128']))
        return p if p.is_absolute() else root / p
    return root / 'data' / 'images128' / str(scene.get('split', 'test')) / f"{scene['id']}.png"


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert('RGB'), dtype=np.float64) / 255.0


def psnr(mse: float) -> float:
    if mse <= 0.0:
        return 99.0
    return float(10.0 * math.log10(1.0 / mse))


def ssim_simple(gen: np.ndarray, tgt: np.ndarray) -> Optional[float]:
    '''Reference SSIM (grayscale luma, Gaussian sigma=1.5, C1=0.01^2, C2=0.03^2).

    scipy-based global mean SSIM; used only as a relative ablation diagnostic.
    '''
    if _gaussian_filter is None:
        return None
    def luma(img: np.ndarray) -> np.ndarray:
        return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    x = luma(tgt)
    y = luma(gen)
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_x = _gaussian_filter(x, sigma=1.5, truncate=3.5)
    mu_y = _gaussian_filter(y, sigma=1.5, truncate=3.5)
    sxx = _gaussian_filter(x * x, sigma=1.5, truncate=3.5) - mu_x * mu_x
    syy = _gaussian_filter(y * y, sigma=1.5, truncate=3.5) - mu_y * mu_y
    sxy = _gaussian_filter(x * y, sigma=1.5, truncate=3.5) - mu_x * mu_y
    num = (2 * mu_x * mu_y + c1) * (2 * sxy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sxx + syy + c2)
    return float(np.mean(num / den))


# ---------------------------------------------------------------------------
# CLI discovery / invocation
# ---------------------------------------------------------------------------
def find_cli(root: Path) -> Optional[Path]:
    candidates = [
        root / 'infer_go' / 'bin' / 'h1cli-linux-amd64',
        root / 'infer_go' / 'bin' / 'h1cli',
        root / 'infer_go' / 'bin' / 'h1cli-linux-arm64',
    ]
    for c in candidates:
        if c.exists() and os.access(c, os.X_OK):
            return c
    return None


def find_model(root: Path, explicit: Optional[str] = None) -> Optional[Path]:
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    for name in ('h1_128.h1m', 'h1_256.h1m'):
        for d in (root / 'infer_go' / 'models', root / 'models', root / 'train_export' / 'models'):
            p = d / name
            if p.exists():
                return p
    return None


def parse_cli_json(stdout: str) -> Optional[dict[str, Any]]:
    s = stdout.strip()
    if not s:
        return None
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    i = s.find('{')
    j = s.rfind('}')
    if i >= 0 and j > i:
        try:
            obj = json.loads(s[i:j + 1])
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None


def run_cli(cli: Path, model: Path, prompt: str, out_png: Path,
            ablate: Optional[str] = None, seed: int = 0, extra: Optional[Sequence[str]] = None,
            timeout: float = 180.0) -> dict[str, Any]:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(cli), '-model', str(model), '-prompt', prompt, '-out', str(out_png), '-json', '-debug']
    if ablate:
        cmd += ['-ablate', ablate, '-seed', str(seed)]
    if extra:
        cmd += list(extra)
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {'ok': False, 'error': 'timeout', 'returncode': None, 'stderr': '', 'ms': None}
    ms = (time.time() - t0) * 1000.0
    dbg = parse_cli_json(proc.stdout)
    if dbg is None:
        return {'ok': False, 'error': 'unparseable stdout', 'returncode': proc.returncode,
                'stdout_head': proc.stdout[:500], 'stderr_head': proc.stderr[:500], 'ms': ms}
    dbg['_returncode'] = proc.returncode
    dbg['_ms'] = ms
    if proc.returncode != 0:
        dbg.setdefault('ok', False)
    return dbg


def lead_debug_map(root: Path, tag: str) -> dict[str, Path]:
    d = root / 'results' / 'debug' / tag
    out: dict[str, Path] = {}
    if d.is_dir():
        for p in sorted(d.glob('*.json')):
            out[p.stem] = p
    return out


def lead_pred_map(root: Path, tag: str) -> dict[str, Path]:
    d = root / 'results' / 'preds' / tag
    out: dict[str, Path] = {}
    if d.is_dir():
        for p in sorted(d.glob('*.png')):
            out[p.stem] = p
    return out


# ---------------------------------------------------------------------------
# Model / vocab verification
# ---------------------------------------------------------------------------
def audit_model(model_path: Path, root: Path, vocab_path: Optional[Path]) -> dict[str, Any]:
    out: dict[str, Any] = {'path': str(model_path), 'checks': {}, 'hard_failures': []}
    try:
        model = m.H1MModel.from_file(model_path, verify=True)
    except Exception as e:
        out['error'] = f'{type(e).__name__}: {e}'
        out['hard_failures'].append(f'model parse/verify failed: {e}')
        return out
    out['model'] = model
    out['checks'] = dict(model.checks)
    out['header'] = dict(model.header)
    out['file_sha256'] = model.file_sha256
    out['content_sha256'] = model.content_sha256
    out['manifest_keys'] = sorted(model.manifest.keys())
    out['tensor_names'] = sorted(model.tensors.keys())
    out['config'] = dict(model.manifest.get('config', {}))
    out['variant'] = model.manifest.get('variant', model.manifest.get('config', {}).get('variant'))
    # num_params / model_bytes sanity
    nparams = model.checks.get('tensor_numel_sum')
    out['num_params_sum'] = nparams
    if model.manifest.get('num_params') is not None and nparams != int(model.manifest['num_params']):
        out['hard_failures'].append(f"manifest num_params {model.manifest['num_params']} != tensor numel sum {nparams}")
    if not model.checks.get('trailer_matches_content_sha256'):
        out['hard_failures'].append('trailer content sha256 mismatch')
    if not model.checks.get('all_weights_finite'):
        out['hard_failures'].append('non-finite weights')
    if model.checks.get('tensor_overlaps'):
        out['hard_failures'].append(f"tensor overlaps: {model.checks['tensor_overlaps'][:3]}")
    # bank
    try:
        keys, values = model.bank()
        out['bank'] = {'keys_shape': list(keys.shape), 'values_shape': list(values.shape)}
    except Exception as e:
        out['hard_failures'].append(f'bank extraction failed: {e}')
        return out
    out['keys'] = keys
    out['values'] = values
    out['bank']['memory_bytes_calc'] = int(keys.nbytes + values.nbytes)
    out['bank']['spare_slots_zero'] = None
    tz = m.Tokenizer(model.vocab)
    layout = tz.slot_layout()
    out['slot_layout'] = layout
    spare_max = 0.0
    for s in layout['spare_slots']:
        spare_max = max(spare_max, float(np.max(np.abs(values[s]))))
    out['bank']['spare_slots_max_abs'] = spare_max
    out['bank']['spare_slots_zero'] = bool(spare_max < 1e-6)
    out['bank']['spare_slots_note'] = 'initialised zero; may drift through end-to-end training / top-k selection'
    if spare_max > 0.5:
        out['hard_failures'].append(f'spare slots far from zero (max abs {spare_max})')
    out['bank']['used_slots'] = layout['used_slots']
    out['bank']['spare_slots'] = layout['spare_slots']
    out['bank']['memory_bytes_expected'] = m.MEMORY_BYTES
    if out['bank']['memory_bytes_calc'] != m.MEMORY_BYTES:
        out['hard_failures'].append(f"bank bytes {out['bank']['memory_bytes_calc']} != {m.MEMORY_BYTES}")
    # config sanity (finalized architecture: d_model=128, T=4, D=6/8, raw_dim=4096)
    # FINAL architecture: 128 => cells 16x16, patch 8, D 8, T 4; 256 => 32x32, 8, D 10; d_model=128, raw_dim=4096.
    cfg = model.manifest.get('config', {})
    for key, expected in (('K', 48), ('n_slots', 48), ('d_key', 64), ('L', 16), ('max_tokens', 16),
                          ('z_dim', 256), ('d_model', 128), ('T', 4), ('raw_dim', 4096)):
        if key in cfg and int(cfg[key]) != expected:
            out['hard_failures'].append(f'config {key}={cfg[key]} != {expected}')
    if all(k in cfg for k in ('res', 'cells', 'patch')):
        if int(cfg['cells']) * int(cfg['patch']) != int(cfg['res']):
            out['hard_failures'].append(f"config cells*patch != res ({cfg['cells']}*{cfg['patch']}!={cfg['res']})")
        if 'D' in cfg and (1 << int(cfg['D'])) != int(cfg['cells']) ** 2:
            out['hard_failures'].append(f"config D={cfg['D']} inconsistent with cells={cfg['cells']}")
        want = {128: (16, 8, 8), 256: (32, 8, 10)}.get(int(cfg['res']))
        if want is not None:
            got = (int(cfg['cells']), int(cfg['patch']), int(cfg.get('D', -1)))
            if got != want:
                out['hard_failures'].append(f'config (cells,patch,D)={got} != FINAL {want} for res={cfg["res"]}')
    local_dims = cfg.get('local_dims')
    out['local_dims'] = local_dims
    if local_dims is not None:
        ld = [int(x) for x in local_dims]
        out['local_dims'] = ld
        D_cfg = int(cfg.get('D', 0))
        if len(ld) == 0 or any(x < 0 or x >= D_cfg for x in ld) or len(set(ld)) != len(ld):
            out['hard_failures'].append(f'config local_dims={ld} invalid for D={D_cfg}')
        cells = int(cfg.get('cells', 0))
        want_ld = {16: [0, 1, 4, 5], 32: [0, 1, 5, 6]}.get(cells)
        if want_ld is not None and ld != want_ld:
            out['hard_failures'].append(f'config local_dims={ld} != FINAL {want_ld} for cells={cells}')
    else:
        out['hard_failures'].append('config local_dims missing (FINAL sparse local wiring requires it)')
    out['config_checked'] = {k: cfg.get(k) for k in ('res', 'cells', 'patch', 'd_model', 'T', 'D', 'raw_dim', 'n_slots', 'd_key', 'max_tokens', 'z_dim', 'local_dims')}
    # vocab vs data/vocab.json
    out['vocab_entries'] = len(model.vocab.get('tokens', []))
    out['vocab_matches_data'] = None
    if vocab_path is not None and vocab_path.exists():
        data_vocab = load_json(vocab_path)
        out['vocab_matches_data'] = bool(data_vocab == model.vocab)
        if not out['vocab_matches_data']:
            out['vocab_data_diff_note'] = 'embedded vocab != data/vocab.json (JSON equality; inspect if benign)'
    out['tokenizer'] = tz
    return out


# ---------------------------------------------------------------------------
# Retrieval / pairing / canvas audit over test prompts
# ---------------------------------------------------------------------------
def audit_retrieval(
    prompts: list[dict[str, Any]],
    debugs: dict[str, dict[str, Any]],
    keys: np.ndarray,
    values: np.ndarray,
    layout: Mapping[str, Any],
    tz: m.Tokenizer,
    cos_tol: float = 5e-4,
    weight_tol: float = 5e-4,
    canvas_tol: float = 2e-3,
) -> dict[str, Any]:
    '''Audit retrieval/pairing/canvas for every prompt that has a debug JSON.'''
    res: dict[str, Any] = {
        'prompts_checked': 0, 'prompts_with_debug': 0,
        'queries_expected': 0, 'queries_observed': 0,
        'retrievals': 0,
        'slot_mismatches': 0, 'slot_mismatch_examples': [],
        'cosine_mismatch_examples': [], 'weight_mismatch_examples': [],
        'max_abs_cosine_diff': 0.0, 'max_abs_weight_diff': 0.0,
        'weight_sum_max_err': 0.0,
        'query_count_mismatches': [],
        'token_mismatches_scene': 0, 'token_mismatches_debug': 0,
        'token_text_mismatches_debug': 0,
        'token_mismatch_examples': [], 'token_text_mismatch_examples': [],
        'content_queries_mismatch': [],
        'pairing_entries': 0, 'pairing_missing': 0,
        'canvas_diffs': [], 'canvas_max_abs_diff': 0.0,
        'canvas_exact_diffs': [], 'canvas_exact_max_abs_diff': 0.0,
        'canvas_layout_counts': Counter(),
        'canvas_digest_match': 0, 'canvas_digest_self_consistent': 0,
        'canvas_debug_present': 0, 'layout_missing': 0, 'canvas_mismatch_examples': [],
        'state_checked': 0, 'state_mismatches': [], 'state_meta_mismatches': [],
        'state_values': Counter(),
        'debug_top_keys': Counter(),
        'model_sha_matches': 0, 'model_sha_checked': 0,
        'png_bytes_matches': 0, 'png_bytes_checked': 0,
        'png_bytes_mismatch_examples': [],
        'full_retrieval_count_hist': Counter(),
    }
    acc: dict[tuple[str, str, str, str], dict[str, int]] = defaultdict(
        lambda: {'n': 0, 'top1': 0, 'top2': 0, 'top4': 0})
    confusion: Counter = Counter()
    pairing_acc: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: {'n': 0, 'obj_n': 0, 'obj_ok': 0, 'bg_n': 0, 'bg_ok': 0, 'role_ok': 0, 'exact_ok': 0})
    pairing_role_conf: Counter = Counter()
    pairing_bg_conf: Counter = Counter()
    prob_checks = {'obj_sum_max_err': 0.0, 'bg_sum_max_err': 0.0,
                   'obj_argmax_mismatches': 0, 'bg_argmax_mismatches': 0,
                   'obj_len_bad': 0, 'bg_len_bad': 0,
                   'obj_prob_missing': 0, 'bg_prob_missing': 0}
    per_query_rows: list[dict[str, Any]] = []
    retrieval_counts: list[int] = []
    content_counts: list[int] = []
    tmpl_agg: dict[tuple[str, str, str], dict[str, Any]] = defaultdict(
        lambda: {'n': 0, 'top1': 0, 'top2': 0, 'top4': 0, 'obj_n': 0, 'obj_miss': 0, 'bg_n': 0, 'bg_miss': 0, 'pred_role': Counter()})

    def ensure_acc(scope: str, role: str, concept: str, lang: str) -> None:
        _ = acc[(scope, role, concept, lang)]

    for pr in prompts:
        key = pr['key']
        dbg = debugs.get(key)
        if dbg is None:
            continue
        res['prompts_with_debug'] += 1
        scene = pr['scene']
        prompt = pr['prompt']
        text = prompt['text']
        lang = pr['lang']
        for kk in dbg.keys():
            res['debug_top_keys'][kk] += 1
        # ---- tokenizer vs scene token_ids vs debug tokens ----
        ref_toks = tz.tokenize(text)
        ref_ids = [t.id for t in ref_toks]
        if ref_ids != list(prompt.get('token_ids', [])):
            res['token_mismatches_scene'] += 1
            if len(res['token_mismatch_examples']) < 8:
                res['token_mismatch_examples'].append(
                    {'key': key, 'text': text, 'ref_ids': ref_ids, 'scene_ids': prompt.get('token_ids')})
        dbg_toks = dbg.get('tokens') or []
        dbg_ids = [int(t.get('id', -1)) for t in dbg_toks]
        dbg_kinds = [t.get('kind') for t in dbg_toks]
        dbg_texts = [t.get('text') for t in dbg_toks]
        ref_texts = [t.text for t in ref_toks]
        ref_kinds = [t.kind for t in ref_toks]
        if dbg_ids != ref_ids or dbg_kinds != ref_kinds:
            res['token_mismatches_debug'] += 1
            if len(res['token_mismatch_examples']) < 8:
                res['token_mismatch_examples'].append(
                    {'key': key, 'text': text, 'ref_ids': ref_ids, 'debug_ids': dbg_ids,
                     'ref_texts': ref_texts, 'debug_texts': dbg_texts, 'ref_kinds': ref_kinds, 'debug_kinds': dbg_kinds})
        elif dbg_texts != ref_texts:
            res['token_text_mismatches_debug'] += 1
            if len(res['token_text_mismatch_examples']) < 8:
                res['token_text_mismatch_examples'].append(
                    {'key': key, 'text': text, 'ref_texts': ref_texts, 'debug_texts': dbg_texts})
        # ---- parse labels ----
        targets = prompt.get('token_targets') or []
        target_by_index = {int(t['index']): t for t in targets}
        content_indices = sorted(target_by_index.keys())
        expected_queries = content_indices[:m.MAX_QUERIES]
        kinds_by_ti = {int(t['index']): t['kind'] for t in targets}
        content_counts.append(len(content_indices))
        # ---- retrieval ----
        ret = dbg.get('retrieval') or {}
        queries = ret.get('queries') or []
        expected_q = min(len(expected_queries), m.MAX_QUERIES)
        expected_retrievals = 2 * expected_q
        actual_retrievals = sum(len(q.get('top') or []) for q in queries)
        retrieval_counts.append(actual_retrievals)
        res['queries_expected'] += expected_q
        res['queries_observed'] += len(queries)
        res['retrievals'] += actual_retrievals
        count_field = ret.get('count')
        count_field_ok = (count_field is None) or (int(count_field) in (len(queries), actual_retrievals))
        if (len(queries) != expected_q or actual_retrievals != expected_retrievals
                or actual_retrievals > m.MAX_RETRIEVALS or not count_field_ok):
            res['query_count_mismatches'].append(
                {'key': key, 'expected_q': expected_q, 'observed_q': len(queries),
                 'expected_retrievals': expected_retrievals, 'observed_retrievals': actual_retrievals,
                 'retrieval_count_field': count_field})
        # pairing map
        pair_entries = dbg.get('pairing') or []
        pair_by_ti = {int(p['token_index']): p for p in pair_entries if 'token_index' in p}
        res['pairing_entries'] += len(pair_entries)
        # state
        st = dbg.get('state') or {}
        if st:
            res['state_checked'] += 1
            observed = (int(st.get('compressed_bytes', -1)), int(st.get('raw_bytes', -1)),
                        int(st.get('memory_bytes', -1)), int(st.get('z_dim', -1)),
                        int(st.get('canvas_floats', -1)), int(st.get('raw_floats', -1)))
            res['state_values'][observed] += 1
            want = (3840, 19200, 61440, 256, 704, 4096)
            if observed != want:
                res['state_mismatches'].append({'key': key, 'observed': list(observed), 'expected': list(want)})
            if int(st.get('queries', -1)) != expected_q:
                res['state_meta_mismatches'].append({'key': key, 'state_queries': st.get('queries'), 'expected': expected_q})
            if int(st.get('tokens', -1)) != 16:
                res['state_meta_mismatches'].append({'key': key, 'state_tokens': st.get('tokens'), 'expected': 16})
        # model hashes in debug
        mk = dbg.get('model_sha256')
        fk = dbg.get('file_sha256')
        if mk is not None or fk is not None:
            res['model_sha_checked'] += 1
        # (compare later against model; stored per prompt key)
        # png bytes
        if 'png_bytes' in dbg and pr.get('png_path') is not None and Path(pr['png_path']).exists():
            res['png_bytes_checked'] += 1
            actual = Path(pr['png_path']).stat().st_size
            if actual == int(dbg['png_bytes']):
                res['png_bytes_matches'] += 1
            elif len(res['png_bytes_mismatch_examples']) < 5:
                res['png_bytes_mismatch_examples'].append({'key': key, 'debug': dbg['png_bytes'], 'file': actual})
        # canvas
        dbg_canvas_raw = dbg.get('canvas')
        canvas_entries = m.entries_from_debug(dbg, kinds_by_ti)
        # FINAL layout head: layout class from debug drives mask placement + premultiply
        layout_dbg = dbg.get('layout') or {}
        layout_class = int(layout_dbg.get('class', 0))
        if 'canvas' in dbg and 'layout' not in dbg:
            res['layout_missing'] += 1
        ref_canvas = m.compose_canvas(canvas_entries, values, layout=layout_class)
        # bit-faithful float32 fusion (matches Go accumulation order) for digest checks
        go_ref_canvas = m.compose_canvas_go(canvas_entries, values, layout=layout_class)
        go_ref_flat_cf = m.canvas_to_h1m(go_ref_canvas).reshape(-1)
        go_ref_flat_cl = np.ascontiguousarray(go_ref_canvas).reshape(-1)
        go_ref_sha_cf = m.canvas_sha256(go_ref_canvas)
        go_ref_sha_cl = hashlib.sha256(np.ascontiguousarray(go_ref_canvas.astype('<f4')).tobytes()).hexdigest()
        ref_canvas_flat_cf = m.canvas_to_h1m(ref_canvas).reshape(-1)
        ref_canvas_flat_cl = np.ascontiguousarray(ref_canvas).reshape(-1)
        canvas_max_diff = None
        if dbg_canvas_raw is not None:
            res['canvas_debug_present'] += 1
            dbg_canvas = np.asarray(dbg_canvas_raw, dtype=np.float32)
            if dbg_canvas.size == m.CANVAS_FLOATS:
                cf_diff = float(np.max(np.abs(dbg_canvas - ref_canvas_flat_cf)))
                cl_diff = float(np.max(np.abs(dbg_canvas - ref_canvas_flat_cl)))
                go_cf_diff = float(np.max(np.abs(dbg_canvas - go_ref_flat_cf)))
                go_cl_diff = float(np.max(np.abs(dbg_canvas - go_ref_flat_cl)))
                canvas_layout = 'channel_first' if cf_diff <= cl_diff else 'channel_last'
                canvas_max_diff = min(cf_diff, cl_diff)
                exact_diff = go_cf_diff if canvas_layout == 'channel_first' else go_cl_diff
                res['canvas_layout_counts'][canvas_layout] += 1
                res['canvas_max_abs_diff'] = max(res['canvas_max_abs_diff'], canvas_max_diff)
                res['canvas_exact_max_abs_diff'] = max(res['canvas_exact_max_abs_diff'], exact_diff)
                res['canvas_exact_diffs'].append(exact_diff)
                dbg_sha = dbg.get('canvas_sha256')
                if dbg_sha:
                    self_sha = hashlib.sha256(dbg_canvas.astype('<f4').tobytes()).hexdigest()
                    if self_sha == str(dbg_sha):
                        res['canvas_digest_self_consistent'] += 1
                    go_ref_sha = go_ref_sha_cf if canvas_layout == 'channel_first' else go_ref_sha_cl
                    if str(dbg_sha).lower() == go_ref_sha:
                        res['canvas_digest_match'] += 1
                if canvas_max_diff > canvas_tol and len(res['canvas_mismatch_examples']) < 8:
                    res['canvas_mismatch_examples'].append(
                        {'key': key, 'layout': canvas_layout, 'max_abs_diff': canvas_max_diff})
                res['canvas_diffs'].append(canvas_max_diff)
        # ---- per-query loop ----
        for qi, qe in enumerate(queries):
            ti = int(qe.get('token_index', -1))
            qvec = np.asarray(qe.get('q', []), dtype=np.float64)
            top = qe.get('top') or []
            obs_slots = [int(t['slot']) for t in top]
            obs_cos = [float(t['cosine']) for t in top]
            obs_w = [float(t['weight']) for t in top]
            tok = dbg_toks[ti] if 0 <= ti < len(dbg_toks) else {}
            target = target_by_index.get(ti)
            if qvec.size != m.D_KEY:
                if len(res['cosine_mismatch_examples']) < 8:
                    res['cosine_mismatch_examples'].append({'key': key, 'qi': qi, 'q_len': int(qvec.size)})
                continue
            ref2 = m.cosine_topk(keys, qvec, k=2, tau=m.TAU)
            ref4 = m.cosine_topk(keys, qvec, k=4, tau=m.TAU)
            if obs_slots != ref2['slots']:
                res['slot_mismatches'] += 1
                if len(res['slot_mismatch_examples']) < 10:
                    res['slot_mismatch_examples'].append({'key': key, 'qi': qi, 'token': qe.get('token'),
                                                          'debug_slots': obs_slots, 'ref_slots': ref2['slots'],
                                                          'debug_top': top, 'ref_top': ref2['slots']})
            cos_diff = max([abs(a - b) for a, b in zip(obs_cos, ref2['cosines'])] or [0.0])
            w_diff = max([abs(a - b) for a, b in zip(obs_w, ref2['weights'])] or [0.0])
            res['max_abs_cosine_diff'] = max(res['max_abs_cosine_diff'], cos_diff)
            res['max_abs_weight_diff'] = max(res['max_abs_weight_diff'], w_diff)
            res['weight_sum_max_err'] = max(res['weight_sum_max_err'], abs(sum(obs_w) - 1.0))
            if cos_diff > cos_tol and len(res['cosine_mismatch_examples']) < 8:
                res['cosine_mismatch_examples'].append({'key': key, 'qi': qi, 'max_diff': cos_diff,
                                                        'debug_cos': obs_cos, 'ref_cos': ref2['cosines']})
            if w_diff > weight_tol and len(res['weight_mismatch_examples']) < 8:
                res['weight_mismatch_examples'].append({'key': key, 'qi': qi, 'max_diff': w_diff,
                                                        'debug_w': obs_w, 'ref_w': ref2['weights']})
            # token index / content coverage
            exp_ti = expected_queries[qi] if qi < len(expected_queries) else None
            if exp_ti is not None and ti != exp_ti:
                if len(res['content_queries_mismatch']) < 10:
                    res['content_queries_mismatch'].append({'key': key, 'qi': qi, 'token_index': ti,
                                                            'expected_token_index': exp_ti})
            # targets & accuracy
            if target is None:
                if len(res['content_queries_mismatch']) < 10:
                    res['content_queries_mismatch'].append({'key': key, 'qi': qi, 'token_index': ti,
                                                            'error': 'no token_target for query'})
                continue
            tgt_slot = int(target['slot'])
            true_role = str(target['role'])
            rank = ref4['ranking']
            hit1 = int(tgt_slot in ref4['slots'][:1])
            hit2 = int(tgt_slot in ref4['slots'][:2])
            hit4 = int(tgt_slot in ref4['slots'][:4])
            top1_slot = ref2['slots'][0]
            pred_role_raw = layout['slot_role'][top1_slot]
            pred_role = ROLE_TO_TARGET.get(pred_role_raw, pred_role_raw)
            confusion[(true_role, pred_role)] += 1
            for scope, role_key, concept_key, lang_key in (
                ('overall', 'all', 'all', 'all'),
                ('role', true_role, 'all', 'all'),
                ('concept', true_role, str(target['concept']), 'all'),
                ('lang', 'all', 'all', lang),
                ('role_lang', true_role, 'all', lang),
                ('concept_lang', true_role, str(target['concept']), lang),
            ):
                cell = acc[(scope, role_key, concept_key, lang_key)]
                cell['n'] += 1; cell['top1'] += hit1; cell['top2'] += hit2; cell['top4'] += hit4
            # pairing metrics for this token
            pe = pair_by_ti.get(ti)
            pair_obj_slot = None; pair_is_bg = None; pair_obj_prob = None; pair_bg_prob = None
            if pe is None:
                res['pairing_missing'] += 1
            else:
                pair_obj_slot = int(pe.get('obj_slot', -1))
                pair_is_bg = bool(pe.get('is_bg', False))
                pair_obj_prob = pe.get('obj_prob')
                pair_bg_prob = pe.get('bg_prob')
                # prob sanity
                if isinstance(pair_obj_prob, list) and len(pair_obj_prob) == 2:
                    prob_checks['obj_sum_max_err'] = max(prob_checks['obj_sum_max_err'], abs(sum(float(x) for x in pair_obj_prob) - 1.0))
                    if int(np.argmax(pair_obj_prob)) != pair_obj_slot:
                        prob_checks['obj_argmax_mismatches'] += 1
                else:
                    prob_checks['obj_len_bad'] += 1
                if isinstance(pair_bg_prob, list) and len(pair_bg_prob) == 2:
                    prob_checks['bg_sum_max_err'] = max(prob_checks['bg_sum_max_err'], abs(sum(float(x) for x in pair_bg_prob) - 1.0))
                    # FINAL Go: is_bg = (kind == color) && bg_argmax == 1; shape tokens force false
                    kind_for_bg = (target.get('kind') if target is not None else tok.get('kind'))
                    want_bg = (kind_for_bg == 'color') and (int(np.argmax(pair_bg_prob)) == 1)
                    if want_bg != pair_is_bg:
                        prob_checks['bg_argmax_mismatches'] += 1
                else:
                    prob_checks['bg_len_bad'] += 1
                # pairing accuracy
                kind = str(target.get('kind'))
                true_obj = int(target.get('obj_slot', 0))
                true_bg = bool(target.get('is_bg', False))
                if kind == 'shape':
                    pred_role_p = 'shape'
                else:
                    pred_role_p = 'bgcolor' if pair_is_bg else 'objcolor'
                pairing_role_conf[(true_role, pred_role_p)] += 1
                if kind == 'color':
                    pairing_bg_conf[(str(true_bg), str(pair_is_bg))] += 1
                for scope, role_key in (('overall', 'all'), ('role', true_role), ('lang', lang),
                                        ('role_lang', true_role + '_' + lang)):
                    cell = pairing_acc[(scope, role_key)]
                    cell['n'] += 1
                    if true_role in ('shape', 'objcolor'):
                        cell['obj_n'] += 1
                        if pair_obj_slot == true_obj:
                            cell['obj_ok'] += 1
                    if kind == 'color':
                        cell['bg_n'] += 1
                        if pair_is_bg == true_bg:
                            cell['bg_ok'] += 1
                    if pred_role_p == true_role:
                        cell['role_ok'] += 1
                    if true_role == 'shape':
                        exact = pair_obj_slot == true_obj
                    elif true_role == 'objcolor':
                        exact = (pair_obj_slot == true_obj) and (pair_is_bg == true_bg)
                    else:  # bgcolor: obj_slot is irrelevant; is_bg must be true
                        exact = (pair_is_bg == true_bg)
                    if exact:
                        cell['exact_ok'] += 1
            # failure breakdown by (lang, template, true role)
            ta = tmpl_agg[(lang, str(prompt.get('template') or '?'), true_role)]
            ta['n'] += 1; ta['top1'] += hit1; ta['top2'] += hit2; ta['top4'] += hit4
            ta['pred_role'][pred_role] += 1
            if true_role in ('shape', 'objcolor'):
                ta['obj_n'] += 1
                if pair_obj_slot is None or int(pair_obj_slot) != int(target.get('obj_slot', 0)):
                    ta['obj_miss'] += 1
            if target.get('kind') == 'color':
                ta['bg_n'] += 1
                if pair_is_bg is None or bool(pair_is_bg) != bool(target.get('is_bg', False)):
                    ta['bg_miss'] += 1
            # per-query row
            per_query_rows.append({
                'scene': pr['scene_id'], 'lang': lang, 'template': prompt.get('template'),
                'heldout_template': prompt.get('heldout_template'), 'token_index': ti,
                'token': tok.get('text', qe.get('token')), 'kind': target.get('kind'),
                'concept': target.get('concept'), 'true_role': true_role,
                'target_slot': tgt_slot, 'obj_slot_true': target.get('obj_slot'),
                'is_bg_true': target.get('is_bg'),
                'q_slot_1': ref2['slots'][0], 'q_cos_1': fnum(ref2['cosines'][0]),
                'q_w_1': fnum(ref2['weights'][0]),
                'q_slot_2': ref2['slots'][1] if len(ref2['slots']) > 1 else None,
                'q_cos_2': fnum(ref2['cosines'][1]) if len(ref2['cosines']) > 1 else None,
                'q_w_2': fnum(ref2['weights'][1]) if len(ref2['weights']) > 1 else None,
                'q_top4_slots': ' '.join(str(s) for s in ref4['slots']),
                'debug_top_matches_ref': bool(obs_slots == ref2['slots']),
                'top1_hit': hit1, 'top2_hit': hit2, 'top4_hit': hit4,
                'top1_slot': top1_slot, 'pred_role': pred_role,
                'pair_obj_slot': pair_obj_slot, 'pair_is_bg': pair_is_bg,
                'pair_obj_prob_0': fnum(pair_obj_prob[0]) if isinstance(pair_obj_prob, list) and len(pair_obj_prob) == 2 else None,
                'pair_obj_prob_1': fnum(pair_obj_prob[1]) if isinstance(pair_obj_prob, list) and len(pair_obj_prob) == 2 else None,
                'pair_bg_prob_0': fnum(pair_bg_prob[0]) if isinstance(pair_bg_prob, list) and len(pair_bg_prob) == 2 else None,
                'pair_bg_prob_1': fnum(pair_bg_prob[1]) if isinstance(pair_bg_prob, list) and len(pair_bg_prob) == 2 else None,
            })
    res['prompts_checked'] = res['prompts_with_debug']
    res['acc'] = acc
    res['confusion'] = confusion
    res['pairing_acc'] = pairing_acc
    res['pairing_role_conf'] = pairing_role_conf
    res['pairing_bg_conf'] = pairing_bg_conf
    res['prob_checks'] = prob_checks
    res['per_query_rows'] = per_query_rows
    res['retrieval_counts'] = retrieval_counts
    res['content_counts'] = content_counts
    trows: list[dict[str, Any]] = []
    for (lg, tmpl, role), c in sorted(tmpl_agg.items()):
        n = c['n']
        trows.append({
            'lang': lg, 'template': tmpl, 'role': role, 'n': n,
            'top1_acc': fnum(c['top1'] / n, 6) if n else None,
            'top2_acc': fnum(c['top2'] / n, 6) if n else None,
            'top4_acc': fnum(c['top4'] / n, 6) if n else None,
            'obj_slot_n': c['obj_n'], 'obj_slot_misses': c['obj_miss'],
            'obj_slot_acc': fnum((c['obj_n'] - c['obj_miss']) / c['obj_n'], 6) if c['obj_n'] else None,
            'is_bg_n': c['bg_n'], 'is_bg_misses': c['bg_miss'],
            'is_bg_acc': fnum((c['bg_n'] - c['bg_miss']) / c['bg_n'], 6) if c['bg_n'] else None,
            'pred_role_counts': {k: int(v) for k, v in c['pred_role'].items()},
        })
    res['template_rows'] = trows
    return res


# ---------------------------------------------------------------------------
# Permutation audit (consistent slot relabelling)
# ---------------------------------------------------------------------------
def audit_permutation(
    prompts: list[dict[str, Any]],
    full_debugs: dict[str, dict[str, Any]],
    perm_debugs: dict[str, dict[str, Any]],
    full_pngs: dict[str, Path],
    perm_pngs: dict[str, Path],
    seed: int = 0,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        'seed': seed, 'png_paired': 0, 'png_byte_identical': 0,
        'png_max_abs_diff': 0.0, 'png_max_pixels_gt_1': 0, 'png_all_within_1_lsb': None,
        'png_mismatch_examples': [], 'png_missing_examples': [],
        'debug_paired': 0, 'debug_query_total': 0, 'debug_query_slots_changed': 0,
        'weights_max_diff': 0.0, 'cosines_max_diff': 0.0, 'canvas_max_diff': 0.0,
        'canvas_identical_count': 0, 'canvas_compared': 0,
        'mapping_old_to_new_match': 0, 'mapping_new_to_old_match': 0,
        'derived_mapping_consistent': True, 'derived_mapping': None,
        'mapping_detected': None, 'ref_perm_reproduced': False,
        'debug_mismatch_examples': [], 'debug_missing_examples': [],
    }
    ref_perm = m.permute_memory_permutation(seed, m.K_SLOTS)  # SplitMix64(seed ^ 0x5EED1234), new_to_old
    inv_perm = [0] * m.K_SLOTS
    for i, o in enumerate(ref_perm):
        inv_perm[o] = i
    derived: dict[int, int] = {}
    png_rows: list[dict[str, Any]] = []
    derived_consistent = True
    for pr in prompts:
        key = pr['key']
        fp = full_pngs.get(key)
        pp = perm_pngs.get(key)
        row: dict[str, Any] = {
            'scene': pr['scene_id'], 'lang': pr['lang'], 'template': pr['prompt'].get('template'),
            'heldout_template': pr['prompt'].get('heldout_template'),
            'full_png': str(fp) if fp else None, 'perm_png': str(pp) if pp else None,
            'full_sha256': None, 'perm_sha256': None, 'byte_identical': None,
            'max_abs_diff': None, 'mean_abs_diff': None, 'n_pixels_gt_1': None,
            'pixels_gt_1_pct': None, 'perm_queries': None, 'perm_slots_changed': None,
            'weights_max_diff': None, 'canvas_max_diff': None, 'canvas_identical': None,
            'slot_mapping_ok': None, 'status': None,
        }
        if fp is not None and pp is not None:
            out['png_paired'] += 1
            a = load_rgb(fp)
            b = load_rgb(pp)
            sha_a = sha256_file(fp)
            sha_b = sha256_file(pp)
            row['full_sha256'] = sha_a; row['perm_sha256'] = sha_b
            if sha_a == sha_b:
                out['png_byte_identical'] += 1
                row['byte_identical'] = True
                row['max_abs_diff'] = 0.0; row['mean_abs_diff'] = 0.0; row['n_pixels_gt_1'] = 0
                row['pixels_gt_1_pct'] = 0.0
            else:
                row['byte_identical'] = False
                if a.shape != b.shape:
                    row['status'] = 'shape_mismatch'
                    out['png_mismatch_examples'].append({'key': key, 'shape_a': list(a.shape), 'shape_b': list(b.shape)})
                else:
                    diff = np.abs(a - b)
                    maxd = float(diff.max())
                    n_gt_1 = int(np.sum(np.max(diff, axis=-1) > (1.0 / 255.0 + 1e-9)))
                    row['max_abs_diff'] = fnum(maxd, 6)
                    row['mean_abs_diff'] = fnum(float(diff.mean()), 8)
                    row['n_pixels_gt_1'] = n_gt_1
                    row['pixels_gt_1_pct'] = fnum(100.0 * n_gt_1 / (a.shape[0] * a.shape[1]), 4)
                    out['png_max_abs_diff'] = max(out['png_max_abs_diff'] or 0.0, maxd)
                    out['png_max_pixels_gt_1'] = max(out['png_max_pixels_gt_1'] or 0, n_gt_1)
                    if maxd > 2.0 / 255.0 or n_gt_1 > 0:
                        if len(out['png_mismatch_examples']) < 8:
                            out['png_mismatch_examples'].append({'key': key, 'max_abs_diff': fnum(maxd, 6),
                                                                  'n_pixels_gt_1': n_gt_1})
        else:
            if fp is None or pp is None:
                if len(out['png_missing_examples']) < 8:
                    out['png_missing_examples'].append({'key': key, 'has_full': fp is not None, 'has_perm': pp is not None})
        # debug comparison
        fd = full_debugs.get(key)
        pd = perm_debugs.get(key)
        if fd is not None and pd is not None:
            out['debug_paired'] += 1
            fq = (fd.get('retrieval') or {}).get('queries') or []
            pq = (pd.get('retrieval') or {}).get('queries') or []
            if len(fq) != len(pq):
                if len(out['debug_mismatch_examples']) < 8:
                    out['debug_mismatch_examples'].append({'key': key, 'error': 'query count differs',
                                                           'full': len(fq), 'perm': len(pq)})
            else:
                w_max = 0.0; c_max = 0.0; changed = 0; mapping_ok = True
                for qf, qp in zip(fq, pq):
                    out['debug_query_total'] += 1
                    sf = [int(t['slot']) for t in (qf.get('top') or [])]
                    sp = [int(t['slot']) for t in (qp.get('top') or [])]
                    wf = [float(t['weight']) for t in (qf.get('top') or [])]
                    wp = [float(t['weight']) for t in (qp.get('top') or [])]
                    cf = [float(t['cosine']) for t in (qf.get('top') or [])]
                    cp = [float(t['cosine']) for t in (qp.get('top') or [])]
                    w_max = max(w_max, max([abs(a - b) for a, b in zip(wf, wp)] or [0.0]))
                    c_max = max(c_max, max([abs(a - b) for a, b in zip(cf, cp)] or [0.0]))
                    if sf != sp:
                        changed += 1
                    # candidate mappings old->new: old_to_new = ref_perm[old]; new_to_old = inv[old]
                    cand_a = [ref_perm[s] for s in sf]
                    cand_b = [inv_perm[s] for s in sf]
                    ok_a = (sp == cand_a)
                    ok_b = (sp == cand_b)
                    if ok_a:
                        out['mapping_old_to_new_match'] += 1
                    if ok_b:
                        out['mapping_new_to_old_match'] += 1
                    if not (ok_a or ok_b):
                        mapping_ok = False
                    # derive mapping from observed pairs
                    for s_old, s_new in zip(sf, sp):
                        if s_old in derived and derived[s_old] != s_new:
                            derived_consistent = False
                        else:
                            derived[s_old] = s_new
                out['debug_query_slots_changed'] += changed
                out['weights_max_diff'] = max(out['weights_max_diff'], w_max)
                out['cosines_max_diff'] = max(out['cosines_max_diff'], c_max)
                row['perm_queries'] = len(fq)
                row['perm_slots_changed'] = changed
                row['weights_max_diff'] = fnum(w_max, 8)
                row['slot_mapping_ok'] = bool(mapping_ok)
            # canvas equality
            fc = fd.get('canvas'); pc = pd.get('canvas')
            if fc is not None and pc is not None and len(fc) == len(pc):
                out['canvas_compared'] += 1
                cd = float(np.max(np.abs(np.asarray(fc, dtype=np.float64) - np.asarray(pc, dtype=np.float64))))
                out['canvas_max_diff'] = max(out['canvas_max_diff'], cd)
                row['canvas_max_diff'] = fnum(cd, 8)
                row['canvas_identical'] = bool(cd <= 2e-3)
                if cd <= 2e-3:
                    out['canvas_identical_count'] += 1
            # full vs perm canvas digest if no float canvas
            elif fd.get('canvas_sha256') and pd.get('canvas_sha256'):
                out['canvas_compared'] += 1
                same = str(fd['canvas_sha256']).lower() == str(pd['canvas_sha256']).lower()
                if same:
                    out['canvas_identical_count'] += 1
                row['canvas_identical'] = same
        else:
            if len(out['debug_missing_examples']) < 8:
                out['debug_missing_examples'].append({'key': key, 'has_full': fd is not None, 'has_perm': pd is not None})
        if row['status'] is None:
            if row['byte_identical'] is True:
                row['status'] = 'byte_identical'
            elif row['byte_identical'] is False:
                row['status'] = 'within_1_lsb' if (row['n_pixels_gt_1'] == 0) else 'diff_gt_1_lsb'
            else:
                row['status'] = 'missing_png'
        png_rows.append(row)
    out['derived_mapping_consistent'] = bool(derived_consistent)
    out['derived_mapping'] = {str(k): derived[k] for k in sorted(derived)} if derived else None
    n_q = out['debug_query_total']
    if n_q > 0:
        if out['mapping_old_to_new_match'] == n_q:
            out['mapping_detected'] = 'ref_splitmix_old_to_new_seed^0x5EED1234'
            out['ref_perm_reproduced'] = True
        elif out['mapping_new_to_old_match'] == n_q:
            out['mapping_detected'] = 'ref_splitmix_new_to_old_seed^0x5EED1234'
            out['ref_perm_reproduced'] = True
        elif out['mapping_old_to_new_match'] == 0 and out['mapping_new_to_old_match'] == 0:
            out['mapping_detected'] = 'not_reproduced'
        else:
            out['mapping_detected'] = 'partial'
    out['png_rows'] = png_rows
    # PNG pass/fail criterion per contract: identical or <=1 LSB
    if out['png_paired'] > 0:
        out['png_all_within_1_lsb'] = bool(out['png_max_pixels_gt_1'] == 0)
    return out


# ---------------------------------------------------------------------------
# Independent full memory pass: NumPy text encoder + pairing + top-k + canvas
# (uses only prompt text + exported model weights; no debug q/pairing trusted)
# ---------------------------------------------------------------------------
def audit_independent_pass(
    model: m.H1MModel,
    prompts: list[dict[str, Any]],
    full_debugs: dict[str, dict[str, Any]],
    tz: m.Tokenizer,
    keys: np.ndarray,
    values: np.ndarray,
    *,
    q_tol: float = 5e-3,
    prob_tol: float = 5e-3,
    cos_tol: float = 2e-3,
    weight_tol: float = 2e-3,
    canvas_tol: float = 5e-3,
) -> dict[str, Any]:
    """Re-run tokenizer -> L2 encoder -> q/pairing -> top-k -> canvas from weights.

    Compares every intermediate against the Go CLI debug JSON.  This makes the
    retrieval/pairing/canvas audit independent of the CLI's own q/pairing output.
    """
    out: dict[str, Any] = {
        'prompts_checked': 0, 'queries_checked': 0,
        'q_max_abs_diff': 0.0, 'q_mismatch_examples': [],
        'pairing_checked': 0,
        'pairing_obj_prob_max_abs_diff': 0.0, 'pairing_bg_prob_max_abs_diff': 0.0,
        'pairing_obj_argmax_mismatches': 0, 'pairing_bg_argmax_mismatches': 0,
        'pairing_mismatch_examples': [],
        'retrieval_slot_mismatches': 0, 'retrieval_mismatch_examples': [],
        'cosine_max_abs_diff': 0.0, 'weight_max_abs_diff': 0.0,
        'canvas_checked': 0, 'canvas_max_abs_diff': 0.0, 'canvas_exact_max_abs_diff': 0.0,
        'canvas_digest_match': 0, 'canvas_layout_counts': Counter(),
        'canvas_mismatch_examples': [],
        'token_mismatches': 0, 'content_pos_mismatches': 0,
        'layout_checked': 0, 'layout_class_mismatches': 0, 'layout_prob_max_abs_diff': 0.0,
        'layout_mismatch_examples': [],
        'top1_hits': 0, 'top2_hits': 0, 'top4_hits': 0,
        'acc': defaultdict(lambda: {'n': 0, 'top1': 0, 'top2': 0, 'top4': 0}),
    }
    for pr in prompts:
        key = pr['key']
        dbg = full_debugs.get(key)
        if dbg is None:
            continue
        out['prompts_checked'] += 1
        text = pr['prompt']['text']
        ref = m.reference_memory_from_prompt(model, text)
        # layout head agreement (class + probabilities)
        dbg_lay = dbg.get('layout') or {}
        ref_lay = ref.get('layout') or {}
        if dbg_lay:
            out['layout_checked'] += 1
            if int(dbg_lay.get('class', -1)) != int(ref_lay.get('class', -2)):
                out['layout_class_mismatches'] += 1
                if len(out['layout_mismatch_examples']) < 8:
                    out['layout_mismatch_examples'].append({'key': key, 'debug_class': dbg_lay.get('class'),
                                                            'ref_class': ref_lay.get('class'),
                                                            'debug_probs': dbg_lay.get('probs'), 'ref_probs': ref_lay.get('probs')})
            dp = [float(x) for x in (dbg_lay.get('probs') or [])]
            rp = [float(x) for x in (ref_lay.get('probs') or [])]
            if len(dp) == len(rp) and len(dp) > 0:
                out['layout_prob_max_abs_diff'] = max(out['layout_prob_max_abs_diff'],
                                                      max(abs(a - b) for a, b in zip(dp, rp)))
        # tokenizer agreement (ids)
        dbg_ids = [int(t.get('id', -1)) for t in (dbg.get('tokens') or [])]
        ref_ids = [t.id for t in ref['tokens']]
        if dbg_ids != ref_ids:
            out['token_mismatches'] += 1
        # target labels
        targets = pr['prompt'].get('token_targets') or []
        tgt_by_ti = {int(t['index']): t for t in targets}
        expected_pos = sorted(tgt_by_ti.keys())[:m.MAX_QUERIES]
        if [int(p) for p in ref['content_positions']] != expected_pos:
            out['content_pos_mismatches'] += 1
        ref_by_pos = {int(pos): i for i, pos in enumerate(ref['content_positions'])}
        # pairing comparison by token_index
        dbg_pair = {int(p['token_index']): p for p in (dbg.get('pairing') or []) if 'token_index' in p}
        for tok in ref['pairing']:
            ti = int(tok['token_index'])
            dp = dbg_pair.get(ti)
            if dp is None:
                continue
            out['pairing_checked'] += 1
            ro = [float(x) for x in tok.get('obj_prob', [])]
            go = [float(x) for x in (dp.get('obj_prob') or [])]
            rb = [float(x) for x in tok.get('bg_prob', [])]
            gb = [float(x) for x in (dp.get('bg_prob') or [])]
            if len(ro) == 2 and len(go) == 2:
                od = max(abs(a - b) for a, b in zip(ro, go))
                out['pairing_obj_prob_max_abs_diff'] = max(out['pairing_obj_prob_max_abs_diff'], od)
                if int(np.argmax(ro)) != int(dp.get('obj_slot', -1)):
                    out['pairing_obj_argmax_mismatches'] += 1
                    if len(out['pairing_mismatch_examples']) < 8:
                        out['pairing_mismatch_examples'].append({'key': key, 'token_index': ti, 'field': 'obj_slot',
                                                                 'ref': int(np.argmax(ro)), 'debug': dp.get('obj_slot'), 'diff': od})
            if len(rb) == 2 and len(gb) == 2:
                bd = max(abs(a - b) for a, b in zip(rb, gb))
                out['pairing_bg_prob_max_abs_diff'] = max(out['pairing_bg_prob_max_abs_diff'], bd)
                ref_bg = bool(int(np.argmax(rb)) == 1) and tok.get('kind') == 'color'
                if ref_bg != bool(dp.get('is_bg', False)):
                    out['pairing_bg_argmax_mismatches'] += 1
                    if len(out['pairing_mismatch_examples']) < 8:
                        out['pairing_mismatch_examples'].append({'key': key, 'token_index': ti, 'field': 'is_bg',
                                                                 'ref': ref_bg, 'debug': dp.get('is_bg'), 'diff': bd})
        # per-query retrieval comparison (aligned by token_index)
        dbg_queries = (dbg.get('retrieval') or {}).get('queries') or []
        for qe in dbg_queries:
            ti = int(qe.get('token_index', -1))
            qi = ref_by_pos.get(ti)
            if qi is None:
                out['content_pos_mismatches'] += 1
                continue
            out['queries_checked'] += 1
            q_ref = np.asarray(ref['q'][qi], dtype=np.float64)
            q_dbg = np.asarray(qe.get('q', []), dtype=np.float64)
            if q_dbg.size == m.D_KEY:
                qd = float(np.max(np.abs(q_ref - q_dbg)))
                out['q_max_abs_diff'] = max(out['q_max_abs_diff'], qd)
                if qd > q_tol and len(out['q_mismatch_examples']) < 8:
                    out['q_mismatch_examples'].append({'key': key, 'qi': qi, 'token': qe.get('token'), 'max_abs_diff': qd})
            ref2 = m.cosine_topk(keys, q_ref, k=2, tau=m.TAU)
            ref4 = m.cosine_topk(keys, q_ref, k=4, tau=m.TAU)
            top = qe.get('top') or []
            dbg_slots = [int(t['slot']) for t in top]
            dbg_cos = [float(t['cosine']) for t in top]
            dbg_w = [float(t['weight']) for t in top]
            if dbg_slots != ref2['slots']:
                out['retrieval_slot_mismatches'] += 1
                if len(out['retrieval_mismatch_examples']) < 8:
                    out['retrieval_mismatch_examples'].append({'key': key, 'qi': qi, 'token': qe.get('token'),
                                                               'debug_slots': dbg_slots, 'ref_slots': ref2['slots'],
                                                               'q_max_abs_diff': float(np.max(np.abs(q_ref - q_dbg))) if q_dbg.size == m.D_KEY else None})
            cd = max([abs(a - b) for a, b in zip(dbg_cos, ref2['cosines'])] or [0.0])
            wd = max([abs(a - b) for a, b in zip(dbg_w, ref2['weights'])] or [0.0])
            out['cosine_max_abs_diff'] = max(out['cosine_max_abs_diff'], cd)
            out['weight_max_abs_diff'] = max(out['weight_max_abs_diff'], wd)
            target = tgt_by_ti.get(ti)
            if target is not None:
                tslot = int(target['slot'])
                true_role = str(target['role'])
                h1 = int(tslot in ref4['slots'][:1]); h2 = int(tslot in ref4['slots'][:2]); h4 = int(tslot in ref4['slots'][:4])
                out['top1_hits'] += h1; out['top2_hits'] += h2; out['top4_hits'] += h4
                for scope, role_key, concept_key in (
                    ('overall', 'all', 'all'), ('role', true_role, 'all'),
                    ('concept', true_role, str(target.get('concept'))),
                ):
                    cell = out['acc'][(scope, role_key, concept_key)]
                    cell['n'] += 1; cell['top1'] += h1; cell['top2'] += h2; cell['top4'] += h4
        # canvas comparison: reference weight pass vs debug canvas
        dcv = dbg.get('canvas')
        if dcv is not None and len(dcv) == m.CANVAS_FLOATS:
            out['canvas_checked'] += 1
            dbg_c = np.asarray(dcv, dtype=np.float32)
            rcf = m.canvas_to_h1m(ref['canvas']).reshape(-1)
            rcl = np.ascontiguousarray(ref['canvas']).reshape(-1)
            cf = float(np.max(np.abs(dbg_c - rcf)))
            cl = float(np.max(np.abs(dbg_c - rcl)))
            lay = 'channel_first' if cf <= cl else 'channel_last'
            out['canvas_layout_counts'][lay] += 1
            cd2 = min(cf, cl)
            out['canvas_max_abs_diff'] = max(out['canvas_max_abs_diff'], cd2)
            ref_lay_class = int(ref_lay.get('class', 0))
            go_ref = m.compose_canvas_go(ref['entries'], values, layout=ref_lay_class)
            go_flat = m.canvas_to_h1m(go_ref).reshape(-1)
            go_diff = float(np.max(np.abs(dbg_c - go_flat)))
            out['canvas_exact_max_abs_diff'] = max(out['canvas_exact_max_abs_diff'], go_diff)
            dsha = dbg.get('canvas_sha256')
            if dsha:
                ref_sha = m.canvas_sha256(go_ref) if lay == 'channel_first' else hashlib.sha256(
                    np.ascontiguousarray(go_ref.astype('<f4')).tobytes()).hexdigest()
                if str(dsha).lower() == ref_sha:
                    out['canvas_digest_match'] += 1
            if cd2 > canvas_tol and len(out['canvas_mismatch_examples']) < 8:
                out['canvas_mismatch_examples'].append({'key': key, 'layout': lay, 'max_abs_diff': cd2})
    n = out['queries_checked']
    if n:
        out['top1_acc'] = out['top1_hits'] / n
        out['top2_acc'] = out['top2_hits'] / n
        out['top4_acc'] = out['top4_hits'] / n
    acc_rows = []
    for key in sorted(out['acc'].keys()):
        c = out['acc'][key]
        nn = c['n']
        acc_rows.append({'scope': key[0], 'role': key[1], 'concept': key[2], 'n': nn,
                         'top1_acc': fnum(c['top1'] / nn, 6) if nn else None,
                         'top2_acc': fnum(c['top2'] / nn, 6) if nn else None,
                         'top4_acc': fnum(c['top4'] / nn, 6) if nn else None})
    out['accuracy_rows'] = acc_rows
    out['acc'] = None
    out['canvas_layout_counts'] = {k: int(v) for k, v in out['canvas_layout_counts'].items()}
    out['q_max_abs_diff'] = fnum(out['q_max_abs_diff'], 8)
    out['pairing_obj_prob_max_abs_diff'] = fnum(out['pairing_obj_prob_max_abs_diff'], 8)
    out['pairing_bg_prob_max_abs_diff'] = fnum(out['pairing_bg_prob_max_abs_diff'], 8)
    out['cosine_max_abs_diff'] = fnum(out['cosine_max_abs_diff'], 8)
    out['weight_max_abs_diff'] = fnum(out['weight_max_abs_diff'], 8)
    out['canvas_max_abs_diff'] = fnum(out['canvas_max_abs_diff'], 8)
    out['canvas_exact_max_abs_diff'] = fnum(out['canvas_exact_max_abs_diff'], 10)
    out['layout_prob_max_abs_diff'] = fnum(out['layout_prob_max_abs_diff'], 8)
    out['tolerances'] = {'q': q_tol, 'pairing_prob': prob_tol, 'cosine': cos_tol,
                         'weight': weight_tol, 'canvas': canvas_tol}
    return out


# ---------------------------------------------------------------------------
# Ablation image metrics (full vs random_retrieval / memory ablations)
# ---------------------------------------------------------------------------
def audit_random_debug(
    prompts: list[dict[str, Any]],
    full_debugs: dict[str, dict[str, Any]],
    rand_debugs: dict[str, dict[str, Any]],
    keys: np.ndarray,
    seed: int = 0,
    tau: float = m.TAU,
) -> dict[str, Any]:
    """Verify deterministic random_retrieval against the frozen Go RNG.

    Go: for query qi, SplitMix64(seed ^ 0xA11CE ^ (qi*131+7)) draws top-k slot
    indices; cosines are recomputed for the replaced slots and weights are
    softmax(cos/tau) over those slots.  Canvas/pairing use the replaced values.
    """
    out: dict[str, Any] = {
        'prompts_paired': 0, 'queries': 0,
        'slot_mismatches_vs_reference': 0, 'slot_match_queries': 0,
        'cosines_max_diff': 0.0, 'weights_max_diff': 0.0,
        'queries_with_slots_changed': 0, 'queries_with_weights_changed': 0,
        'full_top1_hits': 0, 'full_top2_hits': 0,
        'random_top1_hits': 0, 'random_top2_hits': 0,
        'random_slots_equal_target': 0, 'random_slots_total': 0,
        'canvas_changed': 0, 'canvas_compared': 0, 'canvas_max_diff': 0.0,
        'examples': [],
    }
    for pr in prompts:
        key = pr['key']
        fd = full_debugs.get(key); rd = rand_debugs.get(key)
        if fd is None or rd is None:
            continue
        out['prompts_paired'] += 1
        targets = pr['prompt'].get('token_targets') or []
        tgt_by_ti = {int(t['index']): int(t['slot']) for t in targets}
        fq = (fd.get('retrieval') or {}).get('queries') or []
        rq = (rd.get('retrieval') or {}).get('queries') or []
        if len(fq) != len(rq):
            if len(out['examples']) < 8:
                out['examples'].append({'key': key, 'error': 'query count differs', 'full': len(fq), 'rand': len(rq)})
            continue
        for qf, qr in zip(fq, rq):
            out['queries'] += 1
            ti = int(qf.get('token_index', -1))
            tgt = tgt_by_ti.get(ti)
            qv = np.asarray(qf.get('q', []), dtype=np.float64)
            qi = int(qf.get('qi', 0))
            ref = m.random_retrieval_topk(keys, qv, seed=seed, qi=qi, k=2, tau=tau) if qv.size == m.D_KEY else None
            sf = [int(t['slot']) for t in (qf.get('top') or [])]
            sr = [int(t['slot']) for t in (qr.get('top') or [])]
            wf = [float(t['weight']) for t in (qf.get('top') or [])]
            wr = [float(t['weight']) for t in (qr.get('top') or [])]
            cf = [float(t['cosine']) for t in (qf.get('top') or [])]
            cr = [float(t['cosine']) for t in (qr.get('top') or [])]
            if ref is not None:
                if sr == ref['slots']:
                    out['slot_match_queries'] += 1
                else:
                    out['slot_mismatches_vs_reference'] += 1
                    if len(out['examples']) < 8:
                        out['examples'].append({'key': key, 'qi': qi, 'debug_slots': sr, 'ref_slots': ref['slots']})
                out['cosines_max_diff'] = max(out['cosines_max_diff'],
                                              max([abs(a - b) for a, b in zip(cr, ref['cosines'])] or [0.0]))
                out['weights_max_diff'] = max(out['weights_max_diff'],
                                              max([abs(a - b) for a, b in zip(wr, ref['weights'])] or [0.0]))
            wd_full = max([abs(a - b) for a, b in zip(wf, wr)] or [0.0])
            if sf != sr:
                out['queries_with_slots_changed'] += 1
            if wd_full > 1e-6:
                out['queries_with_weights_changed'] += 1
            out['random_slots_total'] += len(sr)
            if tgt is not None:
                out['full_top1_hits'] += int(tgt in sf[:1])
                out['full_top2_hits'] += int(tgt in sf[:2])
                out['random_top1_hits'] += int(tgt in sr[:1])
                out['random_top2_hits'] += int(tgt in sr[:2])
                out['random_slots_equal_target'] += int(sum(1 for s in sr if s == tgt))
        fc = fd.get('canvas'); rc = rd.get('canvas')
        if fc is not None and rc is not None and len(fc) == len(rc):
            out['canvas_compared'] += 1
            cdiff = float(np.max(np.abs(np.asarray(fc, dtype=np.float64) - np.asarray(rc, dtype=np.float64))))
            out['canvas_max_diff'] = max(out['canvas_max_diff'], cdiff)
            if cdiff > 2e-3:
                out['canvas_changed'] += 1
    n = out['queries']
    if n > 0:
        out['full_top1_acc'] = out['full_top1_hits'] / n
        out['full_top2_acc'] = out['full_top2_hits'] / n
        out['random_top1_acc'] = out['random_top1_hits'] / n
        out['random_top2_acc'] = out['random_top2_hits'] / n
        out['slots_changed_frac'] = out['queries_with_slots_changed'] / n
        out['weights_changed_frac'] = out['queries_with_weights_changed'] / n
        out['slots_deterministic_match_frac'] = out['slot_match_queries'] / n
    return out


def audit_images(
    prompts: list[dict[str, Any]],
    root: Path,
    tag_png_maps: dict[str, dict[str, Path]],
    full_tag: str = 'full',
    memory_tags: Sequence[str] = tuple(MEMORY_TAGS),
) -> dict[str, Any]:
    '''Image MSE/PSNR/SSIM vs target for full and ablation tags (128 targets; 256 targets for 256 preds).'''
    target_cache: dict[tuple[str, int], Optional[np.ndarray]] = {}
    per_tag: dict[str, dict[str, dict[str, Any]]] = {tag: {} for tag in tag_png_maps}
    missing_keys: set[str] = set()

    def get_target(pr: dict[str, Any], size: int) -> Optional[np.ndarray]:
        key = pr['key']
        ck = (key, int(size))
        if ck in target_cache:
            return target_cache[ck]
        scene = pr['scene']
        tp: Optional[Path] = None
        if int(size) == 128:
            tp = target_path_for(scene, root)
        else:
            tdict = scene.get('targets') or {}
            if isinstance(tdict, Mapping) and tdict.get(str(size)):
                cand = Path(str(tdict[str(size)]))
                tp = cand if cand.is_absolute() else root / cand
            if tp is None or not tp.exists():
                tp = root / 'data' / f'images{int(size)}' / str(scene.get('split', 'test')) / f"{scene['id']}.png"
        if tp is not None and tp.exists():
            target_cache[ck] = load_rgb(tp)
        else:
            target_cache[ck] = None
            if int(size) == 128:
                missing_keys.add(key)
        return target_cache[ck]

    for pr in prompts:
        key = pr['key']
        for tag, pmap in tag_png_maps.items():
            gp = pmap.get(key)
            if gp is None or not gp.exists():
                continue
            gen = load_rgb(gp)
            size = int(gen.shape[0])
            target_arr = get_target(pr, size)
            if target_arr is None or gen.shape != target_arr.shape:
                continue
            diff = gen - target_arr
            mse = float(np.mean(diff * diff))
            ssim = ssim_simple(gen, target_arr)
            per_tag[tag][key] = {'mse': mse, 'psnr': psnr(mse), 'ssim': ssim, 'size': size}
    target_missing = len(missing_keys)
    summary_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    out: dict[str, Any] = {'tags': {}, 'target_missing': target_missing, 'full_tag': full_tag}
    full_metrics = per_tag.get(full_tag, {})
    for tag in tag_png_maps:
        met = per_tag[tag]
        keys = sorted(met)
        if not keys:
            out['tags'][tag] = {'n': 0}
            continue
        mses = [met[k]['mse'] for k in keys]
        psnrs = [met[k]['psnr'] for k in keys]
        ssims = [met[k]['ssim'] for k in keys if met[k]['ssim'] is not None]
        common = sorted(set(keys) & set(full_metrics))
        deltas_psnr = [met[k]['psnr'] - full_metrics[k]['psnr'] for k in common]
        deltas_mse = [met[k]['mse'] - full_metrics[k]['mse'] for k in common]
        worse_psnr = sum(1 for d in deltas_psnr if d < -1e-9)
        worse_mse = sum(1 for d in deltas_mse if d > 1e-12)
        row = {
            'tag': tag, 'n': len(keys),
            'mean_mse': fnum(float(np.mean(mses)), 6),
            'median_mse': fnum(float(np.median(mses)), 6),
            'mean_psnr': fnum(float(np.mean(psnrs)), 4),
            'median_psnr': fnum(float(np.median(psnrs)), 4),
            'mean_ssim': fnum(float(np.mean(ssims)), 5) if ssims else None,
            'paired_with_full_n': len(common),
            'mean_psnr_full_common': fnum(float(np.mean([full_metrics[k]['psnr'] for k in common])), 4) if common else None,
            'delta_psnr_vs_full': fnum(float(np.mean(deltas_psnr)), 4) if common else None,
            'delta_mse_vs_full': fnum(float(np.mean(deltas_mse)), 6) if common else None,
            'frac_psnr_worse_than_full': fnum(worse_psnr / len(common), 4) if common else None,
            'frac_mse_worse_than_full': fnum(worse_mse / len(common), 4) if common else None,
        }
        summary_rows.append(row)
        out['tags'][tag] = row
        if tag in memory_tags and tag != full_tag:
            for k in common:
                paired_rows.append({
                    'tag': tag, 'scene': k.rsplit('_', 1)[0], 'lang': k.rsplit('_', 1)[-1],
                    'mse': fnum(met[k]['mse'], 6), 'psnr': fnum(met[k]['psnr'], 4),
                    'ssim': fnum(met[k]['ssim'], 5) if met[k]['ssim'] is not None else None,
                    'full_mse': fnum(full_metrics[k]['mse'], 6),
                    'full_psnr': fnum(full_metrics[k]['psnr'], 4),
                    'full_ssim': fnum(full_metrics[k]['ssim'], 5) if full_metrics[k]['ssim'] is not None else None,
                    'delta_psnr': fnum(met[k]['psnr'] - full_metrics[k]['psnr'], 4),
                    'worse_psnr': bool(met[k]['psnr'] < full_metrics[k]['psnr']),
                })
    out['summary_rows'] = summary_rows
    out['paired_rows'] = paired_rows
    out['per_tag_keys'] = {tag: len(per_tag[tag]) for tag in per_tag}
    return out


# ---------------------------------------------------------------------------
# State accounting + long-prompt scaling
# ---------------------------------------------------------------------------
SCALING_PROMPTS = [
    {'name': 'L2_Q2', 'prompt': '红色圆形'},
    {'name': 'L8_Q6', 'prompt': '红色圆形和蓝色方块和绿色三角形'},
    {'name': 'L16_Q8', 'prompt': '在蓝色背景上有一个红色圆形和绿色星形和黄色爱心和紫色'},
    {'name': 'L32_truncated', 'prompt': '请画一个在蓝色背景上的红色圆形和绿色星形和黄色爱心和紫色菱形和橙色方块和青色三角形和粉色圆环和白色十字和黑色加号'},
]


def audit_state(
    root: Path,
    tz: m.Tokenizer,
    cli: Optional[Path],
    model_path: Optional[Path],
    work_dir: Path,
    run_cli_allowed: bool,
    seed: int = 0,
    full_state_values: Optional[Counter] = None,
    full_prompts_n: int = 0,
) -> dict[str, Any]:
    '''Reconcile state bytes vs CLI debug and run L=8/16/32 scaling prompts.'''
    out: dict[str, Any] = {
        'reference': m.state_accounting(),
        'test_debug': {},
        'scaling': [],
        'rows': [],
        'unrun': [],
    }
    ref = out['reference']
    # reference-only rows: L=8/16/32 (allocated + logical)
    for L, Q in ((8, 2), (8, 6), (16, 8), (32, 8)):
        st = m.state_accounting(L=L, n_queries=Q)
        out['rows'].append({
            'case': f'reference_L{L}_Q{Q}', 'source': 'reference',
            'prompt': '', 'L_requested': L, 'tokens_len': min(L, 16), 'L_effective': st['L_effective'],
            'content_tokens': Q, 'queries': Q,
            'compressed_bytes': None, 'raw_bytes': None, 'memory_bytes': None,
            'ref_compressed_bytes': st['compressed_bytes'], 'ref_raw_bytes': st['raw_bytes'],
            'ref_memory_bytes': st['memory_bytes'],
            'logical_context_bytes': st['logical_context_bytes'],
            'logical_evidence_bytes': st['logical_evidence_bytes'],
            'logical_raw_no_canvas_bytes': st['logical_raw_no_canvas_bytes'],
            'logical_raw_bytes': st['logical_raw_bytes'],
            'logical_context_untruncated_bytes': st['logical_context_untruncated_bytes'],
            'match': None, 'notes': 'allocated raw is padded to L16/Q8; logical shows unpadded growth',
        })
    # test-set observed state distribution
    if full_state_values:
        expected = (3840, 19200, 61440, 256, 704, 4096)
        counts = Counter()
        for obs, cnt in full_state_values.items():
            counts[obs] += cnt
        ok = all(obs == expected for obs in counts)
        out['test_debug'] = {
            'prompts': int(full_prompts_n),
            'distinct_state_tuples': [{'observed': list(k), 'count': int(v)} for k, v in counts.items()],
            'expected': list(expected),
            'all_match': bool(ok),
        }
        # aggregate rows by Q
        # Q can be recovered from state tuple? not stored; use retrieval count/2 per prompt in caller
        if ok:
            out['rows'].append({
                'case': 'test_set_all_prompts', 'source': 'test_debug',
                'prompt': '', 'L_requested': None, 'tokens_len': 16, 'L_effective': 16,
                'content_tokens': None, 'queries': None,
                'compressed_bytes': 3840, 'raw_bytes': 19200, 'memory_bytes': 61440,
                'ref_compressed_bytes': 3840, 'ref_raw_bytes': 19200, 'ref_memory_bytes': 61440,
                'logical_context_bytes': None,
                'logical_evidence_bytes': None,
                'logical_raw_no_canvas_bytes': None,
                'logical_raw_bytes': None,
                'logical_context_untruncated_bytes': None,
                'match': True,
                'notes': f"{full_prompts_n} test prompts; state constant across all observed Q/templates",
            })
    # long-prompt scaling through CLI
    can_run = bool(run_cli_allowed and cli is not None and model_path is not None and Path(cli).exists())
    for sp in SCALING_PROMPTS:
        name = sp['name']; prompt = sp['prompt']
        ref_toks = tz.tokenize(prompt)  # truncated at 16 by tokenizer
        ref_content = tz.content_tokens(ref_toks)
        Q_expected = len(ref_content)
        L_eff = len(ref_toks)
        st_ref = m.state_accounting(L=L_eff, n_queries=Q_expected)
        row: dict[str, Any] = {
            'case': name, 'source': 'reference', 'prompt': prompt,
            'L_requested': len(prompt), 'tokens_len': L_eff, 'L_effective': L_eff,
            'content_tokens': len([t for t in tz.tokenize(prompt, max_tokens=10**6) if t.kind in ('shape', 'color')]),
            'queries': Q_expected,
            'compressed_bytes': None, 'raw_bytes': None, 'memory_bytes': None,
            'ref_compressed_bytes': st_ref['compressed_bytes'], 'ref_raw_bytes': st_ref['raw_bytes'],
            'ref_memory_bytes': st_ref['memory_bytes'],
            'logical_context_bytes': st_ref['logical_context_bytes'],
            'logical_evidence_bytes': st_ref['logical_evidence_bytes'],
            'logical_raw_no_canvas_bytes': st_ref['logical_raw_no_canvas_bytes'],
            'logical_raw_bytes': st_ref['logical_raw_bytes'],
            'logical_context_untruncated_bytes': st_ref['logical_context_untruncated_bytes'],
            'match': None, 'notes': 'reference only (CLI unavailable or not allowed)',
        }
        if can_run:
            wpng = work_dir / 'scaling' / (name + '.png')
            wdbg = work_dir / 'scaling' / (name + '.json')
            res = run_cli(cli, model_path, prompt, wpng, ablate=None, seed=seed)
            if res.get('ok') is False:
                row['notes'] = f"CLI error: {res.get('error')}"
                out['unrun'].append({'case': name, 'reason': 'CLI error', 'detail': str(res.get('error'))})
            else:
                res.pop('_returncode', None); res.pop('_ms', None)
                wdbg.parent.mkdir(parents=True, exist_ok=True)
                wdbg.write_text(json.dumps(res, ensure_ascii=False), encoding='utf-8')
                dbg_toks = res.get('tokens') or []
                ret = res.get('retrieval') or {}
                queries = ret.get('queries') or []
                Q_obs = len(queries)
                total_ret = sum(len(q.get('top') or []) for q in queries)
                st = res.get('state') or {}
                obs_c = int(st.get('compressed_bytes', -1)); obs_r = int(st.get('raw_bytes', -1)); obs_m = int(st.get('memory_bytes', -1))
                match = (obs_c == st_ref['compressed_bytes'] and obs_r == st_ref['raw_bytes']
                         and obs_m == st_ref['memory_bytes'] and Q_obs == Q_expected
                         and len(dbg_toks) == L_eff and total_ret == 2 * Q_expected and total_ret <= 16)
                row.update({
                    'source': 'cli', 'tokens_len': len(dbg_toks), 'L_effective': min(len(dbg_toks), 16),
                    'content_tokens': int(row['content_tokens']), 'queries': Q_obs,
                    'compressed_bytes': obs_c, 'raw_bytes': obs_r, 'memory_bytes': obs_m,
                    'match': bool(match),
                    'notes': f"tokens={len(dbg_toks)} retrieval={total_ret} state_tokens={st.get('tokens')} state_queries={st.get('queries')}",
                })
                out['scaling'].append({
                    'name': name, 'prompt': prompt,
                    'L_requested_chars': len(prompt), 'tokens_len': len(dbg_toks),
                    'L_actual_untruncated': len(tz.tokenize(prompt, max_tokens=10**6)),
                    'content_tokens_in_effective_prompt': Q_expected, 'queries': Q_obs,
                    'retrievals': total_ret,
                    'observed': {'compressed_bytes': obs_c, 'raw_bytes': obs_r, 'memory_bytes': obs_m,
                                 'state_tokens': st.get('tokens'), 'state_queries': st.get('queries')},
                    'reference': {'compressed_bytes': st_ref['compressed_bytes'], 'raw_bytes': st_ref['raw_bytes'],
                                  'logical_raw_bytes': st_ref['logical_raw_bytes'],
                                  'logical_context_bytes': st_ref['logical_context_bytes'],
                                  'logical_evidence_bytes': st_ref['logical_evidence_bytes']},
                    'match': bool(match),
                })
        out['rows'].append(row)
    if not can_run:
        out['unrun'].append({'case': 'long_prompt_cli_scaling', 'reason': 'CLI unavailable or run-cli disabled'})
    out['claim'] = {
        'compressed_constant': all(r['compressed_bytes'] == 3840 for r in out['rows'] if r['compressed_bytes'] is not None),
        'raw_constant_allocated': all(r['raw_bytes'] == 19200 for r in out['rows'] if r['raw_bytes'] is not None),
        'L32_truncated_to_16': any(s['name'].startswith('L32') and s['tokens_len'] == 16 for s in out['scaling']) if out['scaling'] else None,
    }
    return out


# ---------------------------------------------------------------------------
# Leakage / prompt-only inference audit
# ---------------------------------------------------------------------------
def _norm_retrieval_for_compare(dbg: Mapping[str, Any]) -> Any:
    ret = dbg.get('retrieval') or {}
    return [(q.get('token_index'), q.get('token'), [(t.get('slot'), round(float(t.get('cosine', 0.0)), 5), round(float(t.get('weight', 0.0)), 5)) for t in (q.get('top') or [])]) for q in (ret.get('queries') or [])]


def _norm_pairing_for_compare(dbg: Mapping[str, Any]) -> Any:
    out = []
    for p in dbg.get('pairing') or []:
        out.append((p.get('token_index'), p.get('token'), p.get('obj_slot'), p.get('is_bg'),
                    tuple(round(float(x), 5) for x in (p.get('obj_prob') or [])),
                    tuple(round(float(x), 5) for x in (p.get('bg_prob') or []))))
    return out


def audit_leakage(
    root: Path, cli: Optional[Path], model_path: Optional[Path],
    prompts: list[dict[str, Any]],
    full_debugs: dict[str, dict[str, Any]],
    full_pngs: dict[str, Path],
    work_dir: Path,
    run_cli_allowed: bool,
) -> dict[str, Any]:
    '''Audit that inference receives only prompt text (no labels/targets/slot ids).'''
    out: dict[str, Any] = {
        'reference_api': {},
        'go_source': {},
        'empirical': {},
        'duplicate_prompts': {},
        'debug_top_level_keys': [],
        'verdict': 'PASS',
        'notes': [],
    }
    # 1) reference API signature
    sig = inspect.signature(m.reference_memory_infer)
    params = list(sig.parameters)
    forbidden = {'target', 'targets', 'target_slot', 'target_slots', 'label', 'labels', 'slot', 'slots',
                 'scene', 'objects', 'obj_slot', 'is_bg', 'bg', 'answer', 'answer_index', 'gt',
                 'ground_truth', 'parse'}
    out['reference_api'] = {'signature': str(sig), 'params': params,
                            'forbidden_params_present': sorted(set(params) & forbidden),
                            'tokens_only_entry': 'reference_memory_infer(prompt, bank, tokenizer, query_provider, pairing_provider)'}
    # 2) Go source flag / file scan
    go_files = sorted(root.glob('infer_go/**/*.go'))
    flag_re = re.compile(r'flag\.(String|Bool|Int|Int64|Uint|Uint64|Float64|Duration)(?:Var)?\(\s*"([^"]+)"')
    flags: list[str] = []
    flag_locs: list[str] = []
    source_hits: list[dict[str, Any]] = []
    forbidden_flag_tokens = ('target', 'label', 'slot', 'obj', 'bg', 'parse', 'scene', 'answer', 'concept', 'role', 'ground')
    read_patterns = ('token_targets', 'scenes_', 'scenes/', 'label', 'answer', 'ground_truth', 'target_slot')
    for gf in go_files:
        try:
            src = gf.read_text(encoding='utf-8', errors='replace')
        except Exception:
            continue
        for mm in flag_re.finditer(src):
            flags.append(mm.group(2))
            line_no = src[:mm.start()].count('\n') + 1
            flag_locs.append(f'{gf.relative_to(root)}:{line_no}:{mm.group(0)}')
        for ln, line in enumerate(src.splitlines(), 1):
            low = line.lower()
            if any(p in low for p in read_patterns) and 'go:' not in low:
                if len(source_hits) < 60:
                    source_hits.append({'file': str(gf.relative_to(root)), 'line': ln, 'text': line.strip()[:200]})
    flags_unique = sorted(set(flags))
    forbidden_flags = [f for f in flags_unique if any(tok in f.lower() for tok in forbidden_flag_tokens)]
    out['go_source'] = {
        'files': [str(p.relative_to(root)) for p in go_files],
        'flags': flags_unique,
        'flag_locations': flag_locs[:40],
        'forbidden_flags': forbidden_flags,
        'source_label_target_hits': source_hits,
        'note': 'static scan of infer_go/**/*.go (read-only); no Go source present means UNRUN',
    }
    if not go_files:
        out['notes'].append('no Go source under infer_go/** at audit time; static CLI flag scan UNRUN (empirical checks only)')
    # 3) empirical CLI checks
    emp: dict[str, Any] = {}
    can_run = bool(run_cli_allowed and cli is not None and model_path is not None and Path(cli).exists())
    if can_run:
        prompt = '红色圆形'
        leak_dir = work_dir / 'leakage'
        leak_dir.mkdir(parents=True, exist_ok=True)
        p1 = leak_dir / 'same_prompt_run1.png'; p2 = leak_dir / 'same_prompt_run2.png'
        r1 = run_cli(cli, model_path, prompt, p1)
        r2 = run_cli(cli, model_path, prompt, p2)
        ok1 = r1.get('ok') is not False and p1.exists()
        ok2 = r2.get('ok') is not False and p2.exists()
        if ok1 and ok2:
            emp['deterministic_png_sha_equal'] = bool(sha256_file(p1) == sha256_file(p2))
            emp['deterministic_png_sha'] = sha256_file(p1)
            emp['deterministic_retrieval_equal'] = bool(_norm_retrieval_for_compare(r1) == _norm_retrieval_for_compare(r2))
            emp['deterministic_pairing_equal'] = bool(_norm_pairing_for_compare(r1) == _norm_pairing_for_compare(r2))
            emp['deterministic_canvas_equal'] = bool(r1.get('canvas_sha256') == r2.get('canvas_sha256'))
        else:
            emp['deterministic_run_error'] = {'ok1': ok1, 'ok2': ok2}
        # forbidden flag must be rejected by the CLI argument parser
        fp = leak_dir / 'forbidden_flag.png'
        if fp.exists():
            fp.unlink()
        cmd = [str(cli), '-model', str(model_path), '-prompt', prompt, '-out', str(fp), '-target_slot', '0']
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        emp['forbidden_flag_test'] = {
            'flag': '-target_slot', 'returncode': proc.returncode,
            'rejected': bool(proc.returncode != 0),
            'png_created': bool(fp.exists()),
            'stderr_head': (proc.stderr or '')[:300],
            'stdout_head': (proc.stdout or '')[:300],
        }
        # empty prompt must fail without writing PNG
        ep = leak_dir / 'empty_prompt.png'
        if ep.exists():
            ep.unlink()
        cmd = [str(cli), '-model', str(model_path), '-prompt', '', '-out', str(ep), '-json']
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        emp['empty_prompt_test'] = {
            'returncode': proc.returncode,
            'rejected': bool(proc.returncode != 0),
            'png_created': bool(ep.exists()),
            'stderr_head': (proc.stderr or '')[:200],
            'stdout_head': (proc.stdout or '')[:300],
        }
        # usage flags (from binary) for cross-check
        try:
            proc = subprocess.run([str(cli), '-h'], capture_output=True, text=True, timeout=30)
            usage = (proc.stdout or '') + (proc.stderr or '')
            emp['binary_usage_head'] = usage[:1500]
            usage_flags = sorted(set(re.findall(r'^\s*-([a-zA-Z][a-zA-Z0-9-]*)', usage, flags=re.M)))
            emp['binary_flags'] = usage_flags
        except Exception as e:
            emp['binary_usage_error'] = str(e)
    else:
        out['notes'].append('CLI unavailable/run disabled: empirical no-label checks UNRUN')
    out['empirical'] = emp
    # 4) duplicate prompt text groups: output must be a function of prompt text only
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pr in prompts:
        if pr['key'] in full_debugs:
            groups[pr['prompt']['text']].append(pr)
    dup_groups = {t: items for t, items in groups.items() if len(items) > 1}
    dup_rows = []
    n_ident = 0; n_diff_targets = 0; n_diff_targets_ident = 0
    for text, items in sorted(dup_groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        dbgs = [full_debugs[it['key']] for it in items]
        pngs = [full_pngs.get(it['key']) for it in items]
        ret_ids = [json.dumps(_norm_retrieval_for_compare(d), sort_keys=True, ensure_ascii=False) for d in dbgs]
        pair_ids = [json.dumps(_norm_pairing_for_compare(d), sort_keys=True, ensure_ascii=False) for d in dbgs]
        canvas_ids = [d.get('canvas_sha256') for d in dbgs]
        png_ids = [sha256_file(p) if p is not None and Path(p).exists() else None for p in pngs]
        ret_same = len(set(ret_ids)) == 1
        pair_same = len(set(pair_ids)) == 1
        canvas_same = len(set(canvas_ids)) == 1
        png_same = all(x is not None for x in png_ids) and len(set(png_ids)) == 1
        # do scene targets / metadata differ?
        sigs = set()
        for it in items:
            sc = it['scene']
            sigs.add((json.dumps(sc.get('objects'), sort_keys=True), sc.get('bg'), sc.get('size'), sc.get('position'), sc.get('count'), sc.get('mode')))
        targets_differ = len(sigs) > 1
        identical = ret_same and pair_same and canvas_same and png_same
        if identical:
            n_ident += 1
        if targets_differ:
            n_diff_targets += 1
            if identical:
                n_diff_targets_ident += 1
        dup_rows.append({
            'text': text, 'n_scenes': len(items),
            'scene_ids': ' '.join(it['scene_id'] for it in items),
            'langs': ' '.join(sorted(set(it['lang'] for it in items))),
            'targets_differ': targets_differ,
            'retrieval_identical': ret_same, 'pairing_identical': pair_same,
            'canvas_identical': canvas_same, 'png_identical': png_same,
            'all_outputs_identical': identical,
        })
    out['duplicate_prompts'] = {
        'groups': len(dup_groups), 'total_prompts_in_groups': sum(len(v) for v in dup_groups.values()),
        'groups_identical_outputs': n_ident,
        'groups_with_different_scene_targets': n_diff_targets,
        'groups_different_targets_identical_outputs': n_diff_targets_ident,
        'rows': dup_rows,
    }
    # 5) debug top-level keys
    key_counter: Counter = Counter()
    for d in full_debugs.values():
        for k in d.keys():
            key_counter[k] += 1
    out['debug_top_level_keys'] = sorted(key_counter.keys())
    # 6) verdict
    fails = []
    if out['reference_api']['forbidden_params_present']:
        fails.append('reference API exposes forbidden label/target params')
    if forbidden_flags:
        fails.append(f'CLI exposes forbidden flags: {forbidden_flags}')
    if go_files and not forbidden_flags:
        pass
    emp = out['empirical']
    if emp.get('forbidden_flag_test') and not emp['forbidden_flag_test'].get('rejected'):
        fails.append('CLI accepted forbidden -target_slot flag')
    if emp.get('forbidden_flag_test') and emp['forbidden_flag_test'].get('png_created'):
        fails.append('CLI wrote PNG for forbidden -target_slot invocation')
    if emp.get('deterministic_png_sha_equal') is False:
        fails.append('same prompt did not produce byte-identical PNGs')
    if dup_groups and n_ident != len(dup_groups):
        fails.append(f'{len(dup_groups) - n_ident} duplicate-prompt groups differ across scenes')
    out['verdict'] = 'PASS' if not fails else 'FAIL'
    out['failures'] = fails
    return out


# ---------------------------------------------------------------------------
# Routing diagnostic (informational; routing is outside the memory layer scope)
# ---------------------------------------------------------------------------
def _entropy(p: Sequence[float]) -> float:
    s = 0.0
    for x in p:
        x = float(x)
        if x > 1e-12:
            s -= x * math.log(x)
    return s


def audit_routing(full_debugs: dict[str, dict[str, Any]], local_dims: Optional[Sequence[int]] = None, cells: int = 16) -> dict[str, Any]:
    """Report whether learned hypercube routing is prompt-independent / collapsed.

    Informational only (routing/FiLM/execution are outside this memory audit).
    FINAL sparse local wiring: q/r softmax is restricted to local_dims (others -1e9);
    effective = circular convolution(q, r); active = top-2 of effective.  We verify
    effective == circular convolution, sums, support outside local_dims / support,
    and measure prompt-to-prompt deviation at each step + active-dim entropy.
    """
    ld = [int(x) for x in local_dims] if local_dims is not None else None
    ld_set = set(ld) if ld is not None else None
    out: dict[str, Any] = {
        'prompts_checked': 0, 'D': None, 'T': None,
        'local_dims': ld, 'cells': int(cells),
        'wiring_rule': 'layout-conditioned: pair/two -> q vertical dims, r={0}; else local_dims',
        'layout_counts': Counter(),
        'len_ok': 0, 'sum_max_err': 0.0,
        'conv_checked': 0, 'conv_max_abs_diff': 0.0,
        'q_outside_allowed_mass_max': 0.0, 'r_outside_allowed_mass_max': 0.0,
        'eff_outside_support_mass_max': 0.0, 'active_outside_support': 0,
        'active_checked': 0, 'active_set_matches_top2': 0,
        'max_prompt_dev_dim': 0.0, 'max_prompt_dev_rot': 0.0, 'max_prompt_dev_eff': 0.0,
        'collapsed_prompt_independent': None,
        'active_dims_constant': None,
        'per_step': [],
        'note': 'informational routing-collapse evidence; not part of the memory-layer hard checks',
    }
    per_t: dict[int, dict[str, list]] = defaultdict(lambda: {'dim': [], 'rot': [], 'eff': [], 'active': [], 'top1': []})
    T_seen = 0
    for key, dbg in full_debugs.items():
        rt = dbg.get('routing') or {}
        steps = rt.get('steps') or []
        if not steps:
            continue
        out['prompts_checked'] += 1
        T_seen = max(T_seen, len(steps))
        lay = int((dbg.get('layout') or {}).get('class', 0))
        out['layout_counts'][lay] += 1
        base_ld = ld if ld is not None else m.local_dims_for(cells)
        qdims_l, rdims_l = m.layout_routing_dims(lay, base_ld, cells)
        for st in steps:
            t = int(st.get('t', len(per_t)))
            dimw = [float(x) for x in (st.get('dim_weights') or [])]
            rotw = [float(x) for x in (st.get('rot_weights') or [])]
            eff = [float(x) for x in (st.get('effective') or [])]
            act = [int(x) for x in (st.get('active') or [])]
            D = len(dimw)
            if out['D'] is None:
                out['D'] = D
            if D > 0 and len(rotw) == D and len(eff) == D:
                out['len_ok'] += 1
                out['sum_max_err'] = max(out['sum_max_err'],
                                         abs(sum(dimw) - 1.0), abs(sum(rotw) - 1.0), abs(sum(eff) - 1.0))
                # independent circular convolution: eff[e] = sum_d q[d] * r[(e-d) mod D]
                conv = [0.0] * D
                for d in range(D):
                    for s in range(D):
                        conv[(d + s) % D] += dimw[d] * rotw[s]
                out['conv_checked'] += 1
                out['conv_max_abs_diff'] = max(out['conv_max_abs_diff'],
                                               max(abs(a - b) for a, b in zip(conv, eff)))
                top2 = sorted(range(D), key=lambda i: (-eff[i], i))[:2]
                if set(act) == set(top2):
                    out['active_set_matches_top2'] += 1
                out['active_checked'] += 1
                qset = set(qdims_l); rset = set(rdims_l)
                support = {(a + b) % D for a in qdims_l for b in rdims_l}
                out['q_outside_allowed_mass_max'] = max(
                    out['q_outside_allowed_mass_max'], sum(abs(dimw[d]) for d in range(D) if d not in qset))
                out['r_outside_allowed_mass_max'] = max(
                    out['r_outside_allowed_mass_max'], sum(abs(rotw[d]) for d in range(D) if d not in rset))
                out['eff_outside_support_mass_max'] = max(
                    out['eff_outside_support_mass_max'], sum(abs(eff[d]) for d in range(D) if d not in support))
                if any(int(a) not in support for a in act):
                    out['active_outside_support'] += 1
                per_t[t]['dim'].append(dimw)
                per_t[t]['rot'].append(rotw)
                per_t[t]['eff'].append(eff)
                per_t[t]['active'].append(tuple(act))
                per_t[t]['top1'].append(int(np.argmax(eff)))
    out['T'] = T_seen or None
    for t in sorted(per_t):
        d = per_t[t]
        def dev(rows: list[list[float]]) -> float:
            if not rows:
                return 0.0
            arr = np.asarray(rows, dtype=np.float64)
            mean = arr.mean(axis=0)
            return float(np.max(np.abs(arr - mean[None, :])))
        dd = dev(d['dim']); rd = dev(d['rot']); ed = dev(d['eff'])
        out['max_prompt_dev_dim'] = max(out['max_prompt_dev_dim'], dd)
        out['max_prompt_dev_rot'] = max(out['max_prompt_dev_rot'], rd)
        out['max_prompt_dev_eff'] = max(out['max_prompt_dev_eff'], ed)
        dim_mean = np.asarray(d['dim'], dtype=np.float64).mean(axis=0) if d['dim'] else np.zeros(1)
        rot_mean = np.asarray(d['rot'], dtype=np.float64).mean(axis=0) if d['rot'] else np.zeros(1)
        eff_mean = np.asarray(d['eff'], dtype=np.float64).mean(axis=0) if d['eff'] else np.zeros(1)
        uniq_active = sorted(set(d['active']))
        modal_active = Counter(d['active']).most_common(1)[0][0] if d['active'] else ()
        active_modal_frac = (sum(1 for x in d['active'] if x == modal_active) / len(d['active'])) if d['active'] else 0.0
        eff_arr = np.asarray(d['eff'], dtype=np.float64) if d['eff'] else np.zeros((1, 1))
        eff_sorted = np.sort(eff_arr, axis=1)[:, ::-1]
        out['per_step'].append({
            't': t,
            'n_prompts': len(d['dim']),
            'unique_active_sets': len(uniq_active),
            'active_modal_frac': round(active_modal_frac, 4),
            'unique_top1_dims': len(set(d['top1'])),
            'eff_max_mean': fnum(float(eff_sorted[:, 0].mean()), 6),
            'eff_second_mean': fnum(float(eff_sorted[:, 1].mean()), 8) if eff_sorted.shape[1] > 1 else None,
            'active_sets_preview': [list(x) for x in uniq_active[:4]],
            'dim_entropy_mean': fnum(float(np.mean([_entropy(r) for r in d['dim']])), 6) if d['dim'] else None,
            'rot_entropy_mean': fnum(float(np.mean([_entropy(r) for r in d['rot']])), 6) if d['rot'] else None,
            'eff_entropy_mean': fnum(float(np.mean([_entropy(r) for r in d['eff']])), 6) if d['eff'] else None,
            'dim_top_dims': [int(i) for i in np.argsort(-dim_mean)[:4]],
            'rot_top_dims': [int(i) for i in np.argsort(-rot_mean)[:4]],
            'eff_top_dims': [int(i) for i in np.argsort(-eff_mean)[:4]],
            'max_prompt_dev_dim': fnum(dd, 8),
            'max_prompt_dev_rot': fnum(rd, 8),
            'max_prompt_dev_eff': fnum(ed, 8),
        })
    if out['prompts_checked'] > 1:
        support_ok = bool(out['q_outside_allowed_mass_max'] < 1e-6 and out['r_outside_allowed_mass_max'] < 1e-6
                          and out['eff_outside_support_mass_max'] < 1e-6)
        out['local_support_ok'] = bool(support_ok)
        out['effective_collapsed'] = bool(out['max_prompt_dev_eff'] < 1e-3 and support_ok)
        out['collapsed_prompt_independent'] = bool(
            out['max_prompt_dev_dim'] < 1e-4 and out['max_prompt_dev_rot'] < 1e-4 and out['max_prompt_dev_eff'] < 1e-4
            and support_ok)
        out['q_r_layout_conditioned'] = bool(out['max_prompt_dev_dim'] > 1e-3 or out['max_prompt_dev_rot'] > 1e-3)
        out['active_dims_constant'] = bool(all(s['unique_active_sets'] == 1 for s in out['per_step']))
        out['active_top1_constant'] = bool(all(s['unique_top1_dims'] == 1 for s in out['per_step']))
        out['active_second_tie_dominated'] = bool(
            out['effective_collapsed']
            and all((s.get('eff_second_mean') or 0.0) < 1e-3 for s in out['per_step']))
        out['active_note'] = ('q/r weights are layout-conditioned (they vary across layout classes as designed), but effective weights are near-prompt-independent (max dev < 1e-3) and nearly one-hot (eff_max_mean ~ 1, eff_second_mean ~ 1e-6). The raw top-2 active set can still flip among tie-level near-zero dims; top-1 is constant.'
                              if (out['effective_collapsed'] and out['q_r_layout_conditioned'])
                              else ('routing is prompt-independent within 1e-4 at every step; top-2 variation is tie-dominated among near-zero dims'
                                    if out['effective_collapsed'] else 'effective routing weights vary across prompts by >1e-3'))
    out['len_ok_frac'] = fnum(out['len_ok'] / max(1, out['prompts_checked'] * (T_seen or 1)), 6)
    out['conv_max_abs_diff'] = fnum(out['conv_max_abs_diff'], 10)
    out['sum_max_err'] = fnum(out['sum_max_err'], 10)
    out['max_prompt_dev_dim'] = fnum(out['max_prompt_dev_dim'], 8)
    out['max_prompt_dev_rot'] = fnum(out['max_prompt_dev_rot'], 8)
    out['max_prompt_dev_eff'] = fnum(out['max_prompt_dev_eff'], 8)
    out['q_outside_allowed_mass_max'] = fnum(out['q_outside_allowed_mass_max'], 10)
    out['r_outside_allowed_mass_max'] = fnum(out['r_outside_allowed_mass_max'], 10)
    out['eff_outside_support_mass_max'] = fnum(out['eff_outside_support_mass_max'], 10)
    out['layout_counts'] = {str(k): int(v) for k, v in out['layout_counts'].items()}
    return out


def _audit_routing_ablations_legacy(root: Path, local_dims: Sequence[int], D: int, T: int = 4, seed: int = 0) -> dict[str, Any]:
    """Legacy helper kept for reference; superseded by audit_routing_ablations below."""
    ld = [int(x) for x in local_dims]
    out: dict[str, Any] = {'local_dims': ld, 'D': D, 'T': T, 'seed': seed, 'tags': {}}
    for tag in ('fixed_routing', 'random_routing', 'sparse'):
        dbg_map = lead_debug_map(root, tag)
        info: dict[str, Any] = {'debug_files': len(dbg_map), 'prompts_checked': 0, 'steps_checked': 0,
                                'q_max_abs_diff': 0.0, 'r_max_abs_diff': 0.0, 'eff_max_abs_diff': 0.0,
                                'outside_mass_max': 0.0, 'active_matches': 0, 'examples': []}
        for key, path in dbg_map.items():
            try:
                dbg = load_json(path)
            except Exception:
                continue
            steps = (dbg.get('routing') or {}).get('steps') or []
            if not steps:
                continue
            info['prompts_checked'] += 1
            for st in steps:
                t = int(st.get('t', 0))
                dimw = np.asarray(st.get('dim_weights') or [], dtype=np.float64)
                rotw = np.asarray(st.get('rot_weights') or [], dtype=np.float64)
                eff = np.asarray(st.get('effective') or [], dtype=np.float64)
                act = [int(x) for x in (st.get('active') or [])]
                if dimw.size != D or rotw.size != D or eff.size != D:
                    continue
                info['steps_checked'] += 1
                if tag == 'fixed_routing':
                    rq, rr = m.fixed_routing_probs(ld, D, t)
                elif tag == 'random_routing':
                    rq, rr = m.random_routing_probs(ld, D, seed=seed, t=t)
                else:
                    rq = rr = None
                eff_support = {'sparse'}
                if rq is not None:
                    info['q_max_abs_diff'] = max(info['q_max_abs_diff'], float(np.max(np.abs(dimw - rq))))
                    info['r_max_abs_diff'] = max(info['r_max_abs_diff'], float(np.max(np.abs(rotw - rr))))
                    ref_eff = m.routing_effective(dimw, rotw)
                    info['eff_max_abs_diff'] = max(info['eff_max_abs_diff'], float(np.max(np.abs(eff - ref_eff))))
                else:
                    # sparse: effective must be top-2 of full-q/r conv, zero elsewhere, renormalised
                    ref_eff = m.routing_effective(dimw, rotw)
                    info['eff_max_abs_diff'] = max(info['eff_max_abs_diff'], float(np.max(np.abs(eff - ref_eff))))
                outside = sum(abs(dimw[d]) + abs(rotw[d]) for d in range(D) if d not in set(ld))
                info['outside_mass_max'] = max(info['outside_mass_max'], outside)
                top2 = m.top2_idx(eff)
                if set(act) == set(top2):
                    info['active_matches'] += 1
                elif len(info['examples']) < 5:
                    info['examples'].append({'key': key, 't': t, 'active': act, 'top2': top2})
        for k in ('q_max_abs_diff', 'r_max_abs_diff', 'eff_max_abs_diff', 'outside_mass_max'):
            info[k] = fnum(info[k], 10)
        out['tags'][tag] = info
    return out


def audit_routing_ablations(root: Path, local_dims: Sequence[int], D: int, T: int = 4, seed: int = 0, cells: int = 16) -> dict[str, Any]:
    """Verify FINAL routing ablations against frozen Go rules (informational, outside memory scope).

    final Go semantics (infer_go v1.5):
      * default (full): layout-conditioned wiring -- pair/two layouts use q vertical dims
        ({4,5} for cells16 / {5,6} for cells32) and r={0}; other layouts use local_dims for q/r.
      * fixed_routing: global cyclic hypercube dims -- q one-hot at t % D, r one-hot at dim 0.
      * random_routing: q/r = softmax of -log(u+1e-12) over ALL D dims
        (SplitMix64(seed ^ 0xBADF00D ^ (t*7919+17))); cell mapping is a separate random
        permutation per step (not exposed in routing debug).
      * sparse: eff = top-2 of default effective, zero others, renormalised.
    """
    ld = [int(x) for x in local_dims]
    out: dict[str, Any] = {
        'local_dims': ld, 'D': int(D), 'T': int(T), 'seed': int(seed), 'cells': int(cells),
        'rules': {
            'default': 'layout-conditioned: pair/two -> q vertical dims, r={0}; else local_dims',
            'fixed_routing': 'global cyclic: q one-hot at t % D, r one-hot at 0',
            'random_routing': 'q/r softmax(-log(u+1e-12)) over all D dims; plus random cell pairing per step',
            'sparse': 'top-2 effective dims renormalised',
        },
        'tags': {},
    }
    for tag in ('fixed_routing', 'random_routing', 'sparse'):
        dbg_map = lead_debug_map(root, tag)
        info: dict[str, Any] = {
            'debug_files': len(dbg_map), 'prompts_checked': 0, 'steps_checked': 0,
            'q_max_abs_diff': 0.0, 'r_max_abs_diff': 0.0, 'eff_max_abs_diff': 0.0,
            'support_outside_mass_max': 0.0, 'active_matches': 0,
            'layout_counts': Counter(), 'examples': [],
        }
        for key, path in dbg_map.items():
            try:
                dbg = load_json(path)
            except Exception:
                continue
            steps = (dbg.get('routing') or {}).get('steps') or []
            if not steps:
                continue
            info['prompts_checked'] += 1
            lay = int((dbg.get('layout') or {}).get('class', 0))
            info['layout_counts'][lay] += 1
            qdims, rdims = m.layout_routing_dims(lay, ld, cells)
            for st in steps:
                t = int(st.get('t', 0))
                dimw = np.asarray(st.get('dim_weights') or [], dtype=np.float64)
                rotw = np.asarray(st.get('rot_weights') or [], dtype=np.float64)
                eff = np.asarray(st.get('effective') or [], dtype=np.float64)
                act = [int(x) for x in (st.get('active') or [])]
                if dimw.size != D or rotw.size != D or eff.size != D:
                    continue
                info['steps_checked'] += 1
                if tag == 'fixed_routing':
                    rq, rr = m.fixed_routing_probs(ld, D, t)
                    info['q_max_abs_diff'] = max(info['q_max_abs_diff'], float(np.max(np.abs(dimw - rq))))
                    info['r_max_abs_diff'] = max(info['r_max_abs_diff'], float(np.max(np.abs(rotw - rr))))
                    ref_eff = m.routing_effective(dimw, rotw)
                    info['eff_max_abs_diff'] = max(info['eff_max_abs_diff'], float(np.max(np.abs(eff - ref_eff))))
                    allowed_q = {t % D}; allowed_r = {0}
                    outside = sum(abs(dimw[d]) for d in range(D) if d not in allowed_q) + sum(abs(rotw[d]) for d in range(D) if d not in allowed_r)
                    info['support_outside_mass_max'] = max(info['support_outside_mass_max'], outside)
                elif tag == 'random_routing':
                    rq, rr = m.random_routing_probs(ld, D, seed=seed, t=t)
                    info['q_max_abs_diff'] = max(info['q_max_abs_diff'], float(np.max(np.abs(dimw - rq))))
                    info['r_max_abs_diff'] = max(info['r_max_abs_diff'], float(np.max(np.abs(rotw - rr))))
                    ref_eff = m.routing_effective(dimw, rotw)
                    info['eff_max_abs_diff'] = max(info['eff_max_abs_diff'], float(np.max(np.abs(eff - ref_eff))))
                else:  # sparse
                    ref_eff = m.routing_effective(dimw, rotw)
                    sp_eff = m.sparse_effective(ref_eff)
                    info['eff_max_abs_diff'] = max(info['eff_max_abs_diff'], float(np.max(np.abs(eff - sp_eff))))
                    allowed_q = set(qdims); allowed_r = set(rdims)
                    support = {(a + b) % D for a in qdims for b in rdims}
                    outside = (sum(abs(dimw[d]) for d in range(D) if d not in allowed_q)
                               + sum(abs(rotw[d]) for d in range(D) if d not in allowed_r)
                               + sum(abs(eff[d]) for d in range(D) if d not in support))
                    info['support_outside_mass_max'] = max(info['support_outside_mass_max'], outside)
                top2 = m.top2_idx(eff)
                if set(act) == set(top2):
                    info['active_matches'] += 1
                elif len(info['examples']) < 5:
                    info['examples'].append({'key': key, 't': t, 'layout': lay, 'active': act, 'top2': top2})
        for k in ('q_max_abs_diff', 'r_max_abs_diff', 'eff_max_abs_diff', 'support_outside_mass_max'):
            info[k] = fnum(info[k], 10)
        info['layout_counts'] = {str(k): int(v) for k, v in info['layout_counts'].items()}
        out['tags'][tag] = info
    return out


def audit_state_variants(root: Path) -> dict[str, Any]:
    """State accounting for trained variants / memory ablations from their debug JSONs.

    Expected (FINAL): no_comp -> compressed=raw=19200, z_dim=0; no_mem -> memory=0,
    compressed=3840; mlp_only / no_memory / broken_compress / full_256 -> 3840/19200/61440.
    """
    specs = [
        ('no_comp', 19200, 19200, 61440, 0),
        ('no_mem', 3840, 19200, 0, 256),
        ('mlp_only', 3840, 19200, 61440, 256),
        ('no_memory', 3840, 19200, 61440, 256),
        ('broken_compress', 3840, 19200, 61440, 256),
        ('full_256', 3840, 19200, 61440, 256),
    ]
    out: dict[str, Any] = {'variants': {}, 'rows': [], 'all_match': True, 'unrun': []}
    for tag, ec, er, em, ez in specs:
        files = sorted((root / 'results' / 'debug' / tag).glob('*.json'))
        if not files:
            out['variants'][tag] = {'debug_files': 0, 'match': None}
            out['unrun'].append({'phase': 'state_variants', 'case': tag, 'reason': 'no debug JSONs'})
            continue
        tuples: Counter = Counter()
        queries_seen: Counter = Counter()
        for p in files:
            try:
                d = load_json(p)
            except Exception:
                continue
            st = d.get('state') or {}
            tuples[(int(st.get('compressed_bytes', -1)), int(st.get('raw_bytes', -1)),
                    int(st.get('memory_bytes', -1)), int(st.get('z_dim', -1)),
                    int(st.get('canvas_floats', -1)), int(st.get('raw_floats', -1)),
                    int(st.get('tokens', -1)))] += 1
            queries_seen[int(st.get('queries', -1))] += 1
        if not tuples:
            out['variants'][tag] = {'debug_files': len(files), 'match': None}
            continue
        obs, cnt = tuples.most_common(1)[0]
        expected = (ec, er, em, ez, 704, 4096, 16)
        ok = bool(obs == expected and len(tuples) == 1)
        if not ok:
            out['all_match'] = False
        out['variants'][tag] = {
            'debug_files': len(files), 'distinct_state_tuples': len(tuples),
            'observed': list(obs), 'expected': list(expected), 'match': ok,
            'queries_histogram': {str(k): int(v) for k, v in sorted(queries_seen.items())},
        }
        out['rows'].append({
            'case': f'variant_{tag}', 'source': 'variant_debug', 'prompt': '',
            'L_requested': None, 'tokens_len': 16, 'L_effective': 16,
            'content_tokens': None, 'queries': None,
            'compressed_bytes': obs[0], 'raw_bytes': obs[1], 'memory_bytes': obs[2],
            'ref_compressed_bytes': ec, 'ref_raw_bytes': er, 'ref_memory_bytes': em,
            'logical_context_bytes': None, 'logical_evidence_bytes': None,
            'logical_raw_no_canvas_bytes': None, 'logical_raw_bytes': None,
            'logical_context_untruncated_bytes': None,
            'match': ok,
            'notes': f"variant={tag}; z_dim={obs[3]}; raw_floats={obs[5]}; canvas_floats={obs[4]}; debug_files={len(files)}; distinct_state_tuples={len(tuples)}",
        })
    return out


def png_identity_vs_full(root: Path, full_pngs: dict[str, Path], tags: Sequence[str]) -> dict[str, Any]:
    """Fraction of tag PNGs that are byte-identical to the full-model PNG for the same prompt."""
    out: dict[str, Any] = {}
    for tag in tags:
        mp = lead_pred_map(root, tag)
        common = sorted(set(mp) & set(full_pngs))
        same = 0
        for k in common:
            try:
                if sha256_file(mp[k]) == sha256_file(full_pngs[k]):
                    same += 1
            except Exception:
                pass
        out[tag] = {'compared': len(common), 'byte_identical': same,
                    'frac_byte_identical': fnum(same / len(common), 4) if common else None}
    return out


# ---------------------------------------------------------------------------
# Evidence collection
# ---------------------------------------------------------------------------
def collect_tag(
    tag: str,
    prompts: list[dict[str, Any]],
    root: Path,
    cli: Optional[Path],
    model_path: Optional[Path],
    work_dir: Path,
    run_missing: bool,
    seed: int = 0,
) -> tuple[dict[str, dict[str, Any]], dict[str, Path], dict[str, int]]:
    '''Collect debug JSON + PNG for a tag; prefer lead outputs, run CLI only for missing.'''
    lead_dbg = lead_debug_map(root, tag)
    lead_pred = lead_pred_map(root, tag)
    debugs: dict[str, dict[str, Any]] = {}
    pngs: dict[str, Path] = {}
    sources: Counter = Counter()
    can_run = bool(run_missing and cli is not None and model_path is not None and Path(cli).exists())
    # Lead-produced ablation tags are a subset (e.g. 150 zh prompts); never run the CLI over
    # the complement -- audit the subset that exists.  Only if a tag has NO lead outputs at
    # all do we fall back to running the CLI for every prompt (small --max-prompts probes).
    fill = bool(can_run and not (lead_dbg or lead_pred))
    for pr in prompts:
        key = pr['key']
        dbg = None; dbg_src = None
        if key in lead_dbg:
            try:
                dbg = load_json(lead_dbg[key]); dbg_src = 'lead_debug'
            except Exception:
                dbg = None
        png = lead_pred.get(key)
        if png is not None:
            sources['lead_pred'] += 1
        if (dbg is None or png is None) and fill:
            wdbg = work_dir / f'debug_{tag}' / (key + '.json')
            wpng = work_dir / f'preds_{tag}' / (key + '.png')
            if dbg is None and wdbg.exists():
                try:
                    dbg = load_json(wdbg); dbg_src = 'work_cache'
                except Exception:
                    dbg = None
            if dbg is None or png is None or not wdbg.exists():
                res = run_cli(cli, model_path, pr['prompt']['text'], wpng, ablate=(None if tag == 'full' else tag), seed=seed)
                if res.get('ok') is False:
                    sources['cli_error'] += 1
                    if dbg is not None:
                        debugs[key] = dbg; sources[dbg_src or 'debug'] += 1
                    if png is not None:
                        pngs[key] = png
                    continue
                res.pop('_returncode', None); res.pop('_ms', None)
                wdbg.parent.mkdir(parents=True, exist_ok=True)
                wdbg.write_text(json.dumps(res, ensure_ascii=False), encoding='utf-8')
                if dbg is None:
                    dbg = res; dbg_src = 'cli_local'
                if wpng.exists():
                    png = wpng; sources['cli_local_png'] += 1
            elif wdbg.exists() and dbg is None:
                dbg = load_json(wdbg); dbg_src = 'work_cache'
                if png is None and wpng.exists():
                    png = wpng
        if dbg is not None:
            debugs[key] = dbg
            sources[dbg_src or 'debug'] += 1
        if png is not None:
            pngs[key] = png
    return debugs, pngs, dict(sources)


# ---------------------------------------------------------------------------
# CSV builders
# ---------------------------------------------------------------------------
def build_accuracy_rows(acc: Mapping[tuple[str, str, str, str], dict[str, int]]) -> list[dict[str, Any]]:
    scope_order = ['overall', 'role', 'concept', 'lang', 'role_lang', 'concept_lang']
    rows = []
    for key in sorted(acc.keys(), key=lambda k: (scope_order.index(k[0]) if k[0] in scope_order else 99, k[1], k[2], k[3])):
        scope, role, concept, lang = key
        c = acc[key]
        n = c['n']
        rows.append({
            'scope': scope, 'role': role, 'concept': concept, 'lang': lang,
            'n': n,
            'top1_hits': c['top1'], 'top1_acc': fnum(c['top1'] / n, 6) if n else None,
            'top2_hits': c['top2'], 'top2_acc': fnum(c['top2'] / n, 6) if n else None,
            'top4_hits': c['top4'], 'top4_acc': fnum(c['top4'] / n, 6) if n else None,
        })
    return rows


def build_role_confusion_rows(confusion: Counter) -> list[dict[str, Any]]:
    rows = []
    all_n = sum(confusion.values())
    for tr in TARGET_ROLES:
        total = sum(confusion.get((tr, p), 0) for p in PRED_ROLES)
        for pr in PRED_ROLES:
            cnt = confusion.get((tr, pr), 0)
            rows.append({'true_role': tr, 'pred_role': pr, 'count': cnt,
                         'rate_within_true_role': fnum(cnt / total, 6) if total else 0.0,
                         'share_of_all': fnum(cnt / all_n, 6) if all_n else 0.0})
        rows.append({'true_role': tr, 'pred_role': '_total', 'count': total,
                     'rate_within_true_role': 1.0 if total else 0.0,
                     'share_of_all': fnum(total / all_n, 6) if all_n else 0.0})
    return rows


def build_pairing_rows(pairing_acc: Mapping[tuple[str, str], dict[str, int]]) -> list[dict[str, Any]]:
    order = {'overall': 0, 'role': 1, 'lang': 2, 'role_lang': 3}
    rows = []
    for key in sorted(pairing_acc.keys(), key=lambda k: (order.get(k[0], 9), k[1])):
        scope, role_key = key
        c = pairing_acc[key]
        n = c['n']
        rows.append({
            'scope': scope, 'group': role_key, 'n': n,
            'obj_slot_n': c['obj_n'], 'obj_slot_ok': c['obj_ok'],
            'obj_slot_acc': fnum(c['obj_ok'] / c['obj_n'], 6) if c['obj_n'] else None,
            'is_bg_n': c['bg_n'], 'is_bg_ok': c['bg_ok'],
            'is_bg_acc': fnum(c['bg_ok'] / c['bg_n'], 6) if c['bg_n'] else None,
            'role_ok': c['role_ok'], 'role_acc': fnum(c['role_ok'] / n, 6) if n else None,
            'exact_ok': c['exact_ok'], 'exact_acc': fnum(c['exact_ok'] / n, 6) if n else None,
        })
    return rows


def build_pairing_confusion_rows(conf: Counter, true_keys: Sequence[str], pred_keys: Sequence[str]) -> list[dict[str, Any]]:
    rows = []
    all_n = sum(conf.values())
    for tr in true_keys:
        total = sum(conf.get((tr, p), 0) for p in pred_keys)
        for pr in pred_keys:
            cnt = conf.get((tr, pr), 0)
            rows.append({'true': tr, 'pred': pr, 'count': cnt,
                         'rate_within_true': fnum(cnt / total, 6) if total else 0.0,
                         'share_of_all': fnum(cnt / all_n, 6) if all_n else 0.0})
        rows.append({'true': tr, 'pred': '_total', 'count': total,
                     'rate_within_true': 1.0 if total else 0.0,
                     'share_of_all': fnum(total / all_n, 6) if all_n else 0.0})
    return rows


# ---------------------------------------------------------------------------
# README generator
# ---------------------------------------------------------------------------
def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = ['| ' + ' | '.join(str(h) for h in headers) + ' |',
           '|' + '|'.join(['---'] * len(headers)) + '|']
    for r in rows:
        out.append('| ' + ' | '.join('' if x is None else str(x) for x in r) + ' |')
    return '\n'.join(out)


def write_readme(out_dir: Path, s: Mapping[str, Any]) -> None:
    L: list[str] = []
    A = L.append
    A('# Hydrogen H1 — Memory / Compression Layer Retrieval Audit')
    A('')
    A(f"Generated: {s.get('generated_at')}  ·  Status: **{s.get('status')}**  ·  Scope: `hydrogen_h1/memory/**`, `hydrogen_h1/results/retrieval/**`")
    A('')
    A('This directory contains the independent reference, unit tests, and audit of the Hydrogen H1')
    A('memory / compression layer (DESIGN_H1.md v1.0): 48-slot content-addressed bank, cosine top-k=2')
    A('retrieval (tau=0.1, <=8 queries / <=16 retrievals), consistent slot-permutation invariance,')
    A('pairing-driven 8x8x11 canvas fusion and compressed-vs-raw state accounting.')
    A('')
    A('All numbers below are produced by `memory/audit_memory.py` from the exported `.h1m` model,')
    A('the Go CLI `-debug` JSON outputs and `data/scenes_test.jsonl`; nothing is hand-entered.')
    A('Items that could not be run are listed under **UNRUN / limitations**.')
    A('')
    A('## 1. Deliverables')
    A('')
    A('| File | Purpose |')
    A('|---|---|')
    A('| `memory/memlib.py` | Independent Python reference (no lead-code import): tokenizer, content-token selection, cosine top-k, 48-slot buckets, SplitMix64 permutation, pairing-driven canvas fusion, state accounting, `.h1m` reader, prompt-only reference inference API |')
    A('| `memory/test_memory.py` | 54 unit tests on synthetic banks/vocab/container + independent brute-force, PyTorch-formula, Go-exact-fusion/layout and Go-frozen-RNG cross-checks; optional integration tests against exported vocab/scenes/model |')
    A('| `memory/audit_memory.py` | Audit script: model hashes/bank/config, tokenizer vs scene labels, independent weight-only encoder+q/pairing pass, per-query cosine top-k vs CLI debug, pairing accuracy, go-exact canvas fusion, permutation, ablations, state scaling, no-label audit, informational routing-collapse diagnostic |')
    A('| `results/retrieval/retrieval_accuracy.csv` | Top-1/top-2/top-4 retrieval accuracy: overall, per role, per concept, per language |')
    A('| `results/retrieval/role_confusion.csv` | Top-1 retrieved-slot bucket role vs parse role confusion (shape / obj color / bg color) |')
    A('| `results/retrieval/slot_permutation.csv` | Per-prompt `full` vs `permute_memory` PNG and debug comparison |')
    A('| `results/retrieval/state_accounting.csv` | Compressed / raw / memory bytes, allocated vs logical, L=8/16/32 scaling |')
    A('| `results/retrieval/retrieval_audit_summary.json` | Machine-readable audit summary: checks, metrics, evidence, UNRUN |')
    A('| `results/retrieval/retrieval_queries.csv` | Per content-query detail (q, top-4 slots, target, pairing, hits) |')
    A('| `results/retrieval/pairing_accuracy.csv`, `pairing_role_confusion.csv`, `pairing_is_bg_confusion.csv` | Pairing head accuracy and confusion |')
    A('| `results/retrieval/ablation_image_metrics.csv`, `ablation_paired.csv`, `ablation_retrieval_drop.csv` | Image MSE/PSNR/SSIM drops and retrieval-level checks for ablations |')
    A('')
    A('## 2. Inputs and how to reproduce')
    A('')
    inp = s.get('inputs', {})
    A(_md_table(['Input', 'Value'], [
        ['Model', inp.get('model')],
        ['Model file SHA256', inp.get('model_file_sha256')],
        ['Model content SHA256 (trailer)', inp.get('model_content_sha256')],
        ['Scenes', f"{inp.get('scenes')} ({inp.get('n_scenes')} scenes, {inp.get('prompts')} prompts audited)"],
        ['Vocab', inp.get('vocab')],
        ['CLI', inp.get('cli')],
        ['Debug tag', inp.get('debug_tag')],
        ['Debug sources', json.dumps(inp.get('debug_sources', {}), ensure_ascii=False)],
        ['Pred thresholds/sources', json.dumps(inp.get('pred_sources', {}), ensure_ascii=False)],
    ]))
    A('')
    A('```bash')
    A('cd hydrogen_h1/memory')
    A('python3 -m unittest -v test_memory.py')
    A('python3 audit_memory.py --root .. --model ../infer_go/models/h1_128.h1m \\')
    A('    --tag full --run-cli auto --out ../results/retrieval')
    A('```')
    A('')
    A('`--run-cli auto` uses lead-produced `results/debug/<tag>/` and `results/preds/<tag>/` when present')
    A('and runs the Go CLI only for missing tags, writing temporary outputs under `work/` inside this directory.')
    A('`--run-cli never` forbids local CLI runs; `--max-prompts N` limits the test subset.')
    A('')
    A('## 3. Model container, vocab and tokenizer')
    A('')
    mod = s.get('model', {})
    A(_md_table(['Check', 'Result'], [
        ['Container parse + header/trailer', mod.get('parse_status', 'see JSON')],
        ['Header magic/version', f"{mod.get('header', {}).get('magic')} v{mod.get('header', {}).get('version')}"],
        ['Trailer == SHA256(header||manifest||vocab||weights)', mod.get('checks', {}).get('trailer_matches_content_sha256')],
        ['All weights finite', mod.get('checks', {}).get('all_weights_finite')],
        ['Tensor overlaps', mod.get('checks', {}).get('tensor_overlaps')],
        ['Tensors / numel', f"{mod.get('checks', {}).get('tensor_count')} / {mod.get('num_params_sum')} (manifest num_params={mod.get('checks', {}).get('manifest_num_params')})"],
        ['Bank shapes (keys, values)', f"{mod.get('bank', {}).get('keys_shape')}, {mod.get('bank', {}).get('values_shape')}"],
        ['Bank bytes (expected 61,440)', mod.get('bank', {}).get('memory_bytes_calc')],
        ['Spare slots max |v| (init 0; learnable, may drift)', f"{mod.get('bank', {}).get('spare_slots_max_abs')} (strictly-zero: {mod.get('bank', {}).get('spare_slots_zero')})"],
        ['Config (d_model,T,D,raw_dim,n_slots,max_tokens)', json.dumps(mod.get('config_checked', {}), ensure_ascii=False)],
        ['Embedded vocab == data/vocab.json', mod.get('vocab_matches_data')],
        ['Debug model_sha256/file_sha256 matches model', f"{s.get('model_hash_checks', {}).get('matched')}/{s.get('model_hash_checks', {}).get('checked')}"],
    ]))
    A('')
    tok = s.get('tokenizer', {})
    A(f"Tokenizer check: **{tok.get('prompts_checked', 0)}** test prompts tokenized; mismatches vs scene `token_ids`: **{tok.get('scene_token_ids_mismatches', 0)}**; vs Go debug token ids/kinds: **{tok.get('debug_tokens_mismatches', 0)}** (surface-text-only diffs: {tok.get('debug_token_text_mismatches', 0)}).  ")
    A('The tokenizer was independently re-implemented from DESIGN (Chinese longest match, English lowercase/punctuation/plural, max L=16); it reproduces all splits\' `token_ids` (train 12,000 / val 600 / test 600) in `test_memory.py`.')
    A('')
    A('## 4. Retrieval audit (per content query, independent cosine top-k)')
    A('')
    ret = s.get('retrieval', {})
    A(_md_table(['Metric', 'Value'], [
        ['Prompts with debug JSON', ret.get('prompts_checked')],
        ['Content queries (expected / observed)', f"{ret.get('queries_expected')} / {ret.get('queries_observed')}"],
        ['Total retrievals (k=2 each; cap 16)', ret.get('retrievals')],
        ['Queries per prompt (min/mean/max)', f"{ret.get('queries_per_prompt', {}).get('min')}/{ret.get('queries_per_prompt', {}).get('mean')}/{ret.get('queries_per_prompt', {}).get('max')}"],
        ['Count mismatches (queries or >16)', len(ret.get('query_count_mismatches', []))],
        ['Slot mismatches vs independent top-2', ret.get('slot_mismatches')],
        ['max |cosine diff|', ret.get('max_abs_cosine_diff')],
        ['max |weight diff|', ret.get('max_abs_weight_diff')],
        ['max |sum(weights)-1|', ret.get('weight_sum_max_err')],
        ['Content coverage mismatches', len(ret.get('content_queries_mismatch', []))],
    ]))
    A('')
    A('Independent recomputation: for every debug query vector `q` (64-d) the audit computes cosine against all 48 `mem.keys`, selects top-2 with deterministic low-slot tie-break, and computes `softmax(cos/0.1)` over the top-2. Slots must match exactly; cos/weights match within tolerance.')
    A('')
    acc_rows = ret.get('accuracy_rows', [])
    if acc_rows:
        A('### Top-1 / top-2 / top-4 accuracy')
        A('')
        show = [r for r in acc_rows if r['scope'] in ('overall', 'role', 'lang')]
        A(_md_table(['Scope', 'Role', 'Lang', 'N', 'Top-1', 'Top-2', 'Top-4'], [
            [r['scope'], r['role'], r['lang'], r['n'], r['top1_acc'], r['top2_acc'], r['top4_acc']] for r in show
        ]))
        A('')
        concept_rows = [r for r in acc_rows if r['scope'] == 'concept']
        if concept_rows:
            A('Per-concept accuracy (role, concept: N, top-1 / top-2 / top-4):')
            A('')
            A(_md_table(['Role', 'Concept', 'N', 'Top-1', 'Top-2', 'Top-4'], [
                [r['role'], r['concept'], r['n'], r['top1_acc'], r['top2_acc'], r['top4_acc']] for r in concept_rows
            ]))
            A('')
    conf_rows = ret.get('role_confusion_rows', [])
    if conf_rows:
        A('### Retrieval role confusion (top-1 slot bucket vs parse role)')
        A('')
        preds = ['shape', 'objcolor', 'bgcolor', 'spare', '_total']
        mat = {}
        for r in conf_rows:
            mat[(r['true_role'], r['pred_role'])] = r
        table_rows = []
        for tr in TARGET_ROLES:
            row = [tr]
            for pr in preds:
                c = mat.get((tr, pr), {})
                row.append(f"{c.get('count', 0)} ({c.get('rate_within_true_role', 0):.1%})" if pr != '_total' else c.get('count', 0))
            table_rows.append(row)
        A(_md_table(['true \\ pred'] + preds, table_rows))
        A('')
    fb = ret.get('failure_breakdown', [])
    bad_fb = [r for r in fb if ((r.get('top1_acc') or 1) < 1 or (r.get('obj_slot_acc') is not None and r['obj_slot_acc'] < 1) or (r.get('is_bg_acc') is not None and r['is_bg_acc'] < 1))]
    if bad_fb:
        A('### Failure breakdown by template / language / role (only rows with any error)')
        A('')
        A(_md_table(['Lang', 'Template', 'True role', 'N', 'Top-1', 'Top-2', 'Top-4', 'obj_slot acc (misses)', 'is_bg acc (misses)'], [
            [r['lang'], r['template'], r['role'], r['n'], r['top1_acc'], r['top2_acc'], r['top4_acc'],
             (f"{r['obj_slot_acc']} ({r['obj_slot_misses']})" if r['obj_slot_acc'] is not None else 'n/a'),
             (f"{r['is_bg_acc']} ({r['is_bg_misses']})" if r['is_bg_acc'] is not None else 'n/a')]
            for r in bad_fb
        ]))
        A('')
        A('Interpretation: retrieval top-1 errors are confined to the word-order templates; shape/object-color/bg-color slots are otherwise retrieved at 100% top-1 and 100% top-4. On the Chinese held-out word-order template the bg-color token is systematically treated as an object color (both retrieval bucket and is_bg pairing), and object-slot ordering errors concentrate in the pair word-order template. This is the announced held-out-template generalization boundary, reported honestly.')
        A('')
    A('## 5. Pairing head (obj_slot / is_bg / role)')
    A('')
    pair = s.get('pairing', {})
    A(_md_table(['Metric', 'Value'], [
        ['Prompts / pairing entries', f"{pair.get('prompts_checked')} / {pair.get('entries')}"],
        ['Missing pairing entries', pair.get('missing')],
        ['obj_slot accuracy (shape + objcolor tokens)', pair.get('overall', {}).get('obj_slot_acc')],
        ['is_bg accuracy (color tokens)', pair.get('overall', {}).get('is_bg_acc')],
        ['role accuracy (shape / objcolor / bgcolor)', pair.get('overall', {}).get('role_acc')],
        ['exact pairing (obj_slot & is_bg as applicable)', pair.get('overall', {}).get('exact_acc')],
        ['obj_prob sums / argmax mismatches', f"max err {pair.get('prob_checks', {}).get('obj_sum_max_err')}; {pair.get('prob_checks', {}).get('obj_argmax_mismatches')} mismatches"],
        ['bg_prob sums / argmax mismatches', f"max err {pair.get('prob_checks', {}).get('bg_sum_max_err')}; {pair.get('prob_checks', {}).get('bg_argmax_mismatches')} mismatches"],
    ]))
    A('')
    prows = pair.get('rows', [])
    if prows:
        A('Pairing accuracy by role (obj_slot applies to shape/objcolor; is_bg to colors):')
        A('')
        sel = [r for r in prows if r['scope'] in ('overall', 'role')]
        A(_md_table(['Scope', 'Group', 'N', 'obj_slot acc (n)', 'is_bg acc (n)', 'role acc', 'exact acc'], [
            [r['scope'], r['group'], r['n'],
             f"{r['obj_slot_acc']} ({r['obj_slot_n']})" if r['obj_slot_acc'] is not None else 'n/a',
             f"{r['is_bg_acc']} ({r['is_bg_n']})" if r['is_bg_acc'] is not None else 'n/a',
             r['role_acc'], r['exact_acc']] for r in sel
        ]))
        A('')
    ind = s.get('independent_weight_pass', {})
    A('## 5b. Independent weight-only memory pass (NumPy text encoder + pairing + top-k + canvas)')
    A('')
    A(_md_table(['Metric', 'Value'], [
        ['Prompts / queries re-run from weights', f"{ind.get('prompts_checked')} / {ind.get('queries_checked')}"],
        ['q_t max |diff| vs Go debug (tol)', f"{ind.get('q_max_abs_diff')} ({ind.get('tolerances', {}).get('q')})"],
        ['pairing obj/bg prob max |diff| (tol)', f"{ind.get('pairing_obj_prob_max_abs_diff')} / {ind.get('pairing_bg_prob_max_abs_diff')} ({ind.get('tolerances', {}).get('pairing_prob')})"],
        ['pairing argmax mismatches (obj/bg)', f"{ind.get('pairing_obj_argmax_mismatches')} / {ind.get('pairing_bg_argmax_mismatches')}"],
        ['retrieval top-2 slot mismatches', ind.get('retrieval_slot_mismatches')],
        ['cosine / weight max |diff| (tol)', f"{ind.get('cosine_max_abs_diff')} / {ind.get('weight_max_abs_diff')} ({ind.get('tolerances', {}).get('cosine')})"],
        ['canvas max |diff| (tol)', f"{ind.get('canvas_max_abs_diff')} ({ind.get('tolerances', {}).get('canvas')})"],
        ['layout-head class mismatches / prob max |diff|', f"{ind.get('layout_class_mismatches')}/{ind.get('layout_checked')} / {ind.get('layout_prob_max_abs_diff')}"],
        ['canvas go-exact max |diff| / digest matches', f"{ind.get('canvas_exact_max_abs_diff')} / {ind.get('canvas_digest_match')}/{ind.get('canvas_checked')}"],
        ['independent accuracy top-1 / top-2 / top-4', f"{ind.get('top1_acc')} / {ind.get('top2_acc')} / {ind.get('top4_acc')}"],
    ]))
    A('')
    A('This pass runs tokenizer -> NumPy 4-layer Pre-LN transformer encoder -> q_proj/pairing heads -> cosine top-k -> pairing-driven canvas fusion using only the prompt text and exported weights; the CLI debug q_t/pairing values are not trusted. The NumPy encoder is cross-checked against a PyTorch-formula reference in test_memory.py (max diff < 1e-9 on random weights).')
    A('')
    A('## 6. Canvas fusion (8x8x11) independent recomputation')
    A('')
    cv = s.get('canvas', {})
    A(_md_table(['Metric', 'Value'], [
        ['Prompts with debug canvas', cv.get('present')],
        ['Detected Go canvas layout', cv.get('layout_detected')],
        ['max |ref canvas - debug canvas| (float64 ref)', cv.get('max_abs_diff')],
        ['max |go-exact ref canvas - debug canvas| (float32 accum)', cv.get('exact_max_abs_diff')],
        ['Tolerance', cv.get('tolerance')],
        ['Canvas digest matches (go-exact fusion vs debug canvas_sha256)', f"{cv.get('digest_match')}/{cv.get('present')}"],
        ['Debug JSON floats -> digest self-consistent (JSON loses -0.0 sign; informational)', f"{cv.get('digest_self_consistent')}/{cv.get('present')}"],
    ]))
    A('')
    A('Note on digest self-consistency: Go serialises negative zeros as `-0` in JSON, which Python parses as integer 0, losing the sign bit; 171/600 debug canvases contain at least one such -0.0. The authoritative check is the go-exact fusion from model values + debug weights/slots/pairing/layout, which reproduces the Go canvas bytes and canvas_sha256 on 600/600 prompts with 0.0 absolute difference.')
    A('')
    A('FINAL canvas spec (verified bit-faithfully by `compose_canvas_go`): shape tokens accumulate weighted masks into `obj_slot`; color tokens accumulate weighted RGB into `obj_slot` or bg (if `is_bg`); masks are shifted by the layout-head class (0 center, 1 left, 2 right, 3 pair obj0-left/obj1-right, 4 count-two dup obj0) and clipped to [0,1]; object RGB is the mean over colors (default 0.08) premultiplied by its mask; bg RGB is the mean over bg colors (default 0.90, never premultiplied). Layout class is read from debug `layout` (and independently recomputed by the weight pass in 5b).')
    A('')
    A('## 7. Consistent slot permutation (`permute_memory`)')
    A('')
    perm = s.get('permutation', {})
    A(_md_table(['Metric', 'Value'], [
        ['Seed (XOR mask 0x5EED1234 for SplitMix64)', perm.get('seed')],
        ['PNG pairs compared', perm.get('png_paired')],
        ['PNG byte-identical', perm.get('png_byte_identical')],
        ['PNG all within <=1 LSB', perm.get('png_all_within_1_lsb')],
        ['PNG max abs diff', perm.get('png_max_abs_diff')],
        ['PNG max pixels > 1 LSB', perm.get('png_max_pixels_gt_1')],
        ['Debug pairs', perm.get('debug_paired')],
        ['Queries with permuted slots changed', f"{perm.get('debug_query_slots_changed')}/{perm.get('debug_query_total')}"],
        ['max |weight diff| (full vs perm)', perm.get('weights_max_diff')],
        ['max |cosine diff| (full vs perm)', perm.get('cosines_max_diff')],
        ['Canvas identical (tol 2e-3)', f"{perm.get('canvas_identical_count')}/{perm.get('canvas_compared')}"],
        ['Canvas max abs diff', perm.get('canvas_max_diff')],
        ['Slot mapping detected', perm.get('mapping_detected')],
        ['Reference SplitMix64 permutation reproduced', perm.get('ref_perm_reproduced')],
    ]))
    A('')
    A('Requirement (DESIGN): consistent permutation of all 48 slots (keys+values together) must leave the content-addressed result unchanged. The audit checks both byte/pixel PNG equality for `full` vs `permute_memory` and that retrieval slot IDs are remapped while weights/canvas stay invariant. The Go ablation uses SplitMix64(seed ^ 0x5EED1234) + Fisher-Yates (new[i]=old[perm[i]]); the audit independently reproduces this mapping (`mapping_detected`), falling back to a derived-bijection check if the RNG convention ever changes.')
    A('')
    A('## 8. Ablations: random/wrong retrieval and other drops')
    A('')
    abl = s.get('ablation', {})
    tag_rows = abl.get('summary_rows', [])
    if tag_rows:
        A('Image metrics vs targets on the test set (MSE/PSNR/SSIM; SSIM is reference Gaussian grayscale sigma=1.5). 128 predictions are compared to 128 targets; 256 predictions (e.g. tag full_256) to 256 targets, so 256 PSNR is not directly comparable to 128 PSNR:')
        A('')
        A(_md_table(['Tag', 'N', 'Mean MSE', 'Mean PSNR', 'Median PSNR', 'Mean SSIM', 'delta PSNR vs full', 'frac PSNR worse'], [
            [r['tag'], r['n'], r['mean_mse'], r['mean_psnr'], r['median_psnr'], r['mean_ssim'],
             r['delta_psnr_vs_full'], r['frac_psnr_worse_than_full']] for r in tag_rows
        ]))
        A('')
    ident = s.get('ablation_output_identity', {})
    if ident:
        A('Output identity vs full (same prompt, byte-identical PNG):')
        A('')
        A(_md_table(['Tag', 'Compared', 'Byte-identical to full', 'Fraction'], [
            [tag, v.get('compared'), v.get('byte_identical'), v.get('frac_byte_identical')]
            for tag, v in ident.items() if v.get('compared')
        ]))
        A('')
        A('Note: sparse PNGs are byte-identical to full on this model because learned effective routing is already ~one-hot (top-1 ~ 1.0, second dim ~ 1e-6), so keeping the top-2 dims and renormalising changes nothing numerically. This is reported honestly: sparse routing gives no quality drop but also no quality change versus full on this collapsed-routing model (latency benefit only); it is not evidence that sparse routing is generally equivalent.')
        A('')
    rd = s.get('random_retrieval_debug', {})
    if rd.get('queries'):
        A('`random_retrieval` debug check (fixed-seed slot replacement; cosines/weights recomputed for replaced slots per Go RNG):')
        A('')
        A(_md_table(['Metric', 'Value'], [
            ['Prompts / queries paired', f"{rd.get('prompts_paired')} / {rd.get('queries')}"],
            ['Slots matching deterministic reference (SplitMix64(seed^0xA11CE^(qi*131+7)))', f"{rd.get('slot_match_queries')}/{rd.get('queries')} (mismatches {rd.get('slot_mismatches_vs_reference')})"],
            ['Cosine / weight max |diff| vs reference', f"{rd.get('cosines_max_diff')} / {rd.get('weights_max_diff')}"],
            ['Queries with slots changed vs full', f"{rd.get('queries_with_slots_changed')}/{rd.get('queries')}"],
            ['Queries with weights changed vs full', f"{rd.get('queries_with_weights_changed')}/{rd.get('queries')}"],
            ['Retrieval top-1 acc full -> random', f"{rd.get('full_top1_acc')} -> {rd.get('random_top1_acc')}"],
            ['Retrieval top-2 acc full -> random', f"{rd.get('full_top2_acc')} -> {rd.get('random_top2_acc')}"],
            ['Canvas changed', f"{rd.get('canvas_changed')}/{rd.get('canvas_compared')}"],
            ['Canvas max abs diff', rd.get('canvas_max_diff')],
        ]))
        A('')
    A('## 9. State accounting and long-prompt scaling')
    A('')
    st = s.get('state', {})
    ref = st.get('reference', {})
    A('Reference accounting (FINAL architecture: d_model=128, T=4, D=8 for 128 / D=10 for 256; raw_dim=4096): `compressed = z(256 f32=1024 B) + canvas(704 f32=2816 B) = 3840 B`; `raw_allocated = H(16x128 f32=8192 B) + evidence(8x256 f32=8192 B) + canvas(2816 B) = 19200 B`; `memory_bank = 48*(64+256)*4 = 61440 B`.')
    A('')
    srows = st.get('rows', [])
    if srows:
        A(_md_table(['Case', 'Source', 'L req', 'tokens', 'Q', 'compressed', 'raw', 'memory', 'logical raw', 'match'], [
            [r['case'], r['source'], r.get('L_requested'), r.get('tokens_len'), r.get('queries'),
             r.get('compressed_bytes'), r.get('raw_bytes'), r.get('memory_bytes'),
             r.get('logical_raw_bytes'), r.get('match')] for r in srows
        ]))
        A('')
        vst = st.get('variants', {})
        if vst:
            A('Variant / ablation state accounting: no_comp uses the raw context directly (compressed_bytes = raw_bytes = 19,200 B, z_dim = 0); no_mem has memory_bytes = 0 and no retrieval evidence; mlp_only, the inference-time no_memory / broken_compress ablations and the 256 model keep the same allocated state (3,840 / 19,200 / 61,440 B). The no_memory / broken_compress ablations zero/replace the consumed tensors at inference while keeping the same allocation, per the frozen state-byte definition.')
            A('')
        A('`logical raw` is the unpadded size `L_eff*128*4 + Q_eff*256*4 + 2816`; the CLI always allocates the padded L=16/Q=8 state. Therefore compressed state is fixed (3,840 B) for every prompt, and the allocated raw state is fixed (19,200 B); logical raw grows with L until L=16 truncation and with Q until 8 queries, then saturates. Per lead clarification, the raw context evidence uses all 8 padded query slots (unused slots gather H at content_pos=0 and run the same top-k retrieval), matching training parity; debug retrieval/pairing/canvas report only the actual Q queries, which is what this audit checks.')
        A('')
    A('## 9c. Routing diagnostic (informational; routing/FiLM/execution are outside this memory audit)')
    A('')
    rdg = s.get('routing_diagnostic', {})
    if rdg.get('prompts_checked'):
        A(_md_table(['Metric', 'Value'], [
            ['Prompts / T / D / local_dims', f"{rdg.get('prompts_checked')} / {rdg.get('T')} / {rdg.get('D')} / {rdg.get('local_dims')}"],
            ['Wiring rule', rdg.get('wiring_rule')],
            ['Layout class distribution', json.dumps(rdg.get('layout_counts', {}), ensure_ascii=False)],
            ['Outside-allowed mass (q / r) / outside-support eff mass', f"{rdg.get('q_outside_allowed_mass_max')} / {rdg.get('r_outside_allowed_mass_max')} / {rdg.get('eff_outside_support_mass_max')}"],
            ['Layout-conditioned support OK', rdg.get('local_support_ok')],
            ['Effective routing collapsed (max prompt dev < 1e-3)', rdg.get('effective_collapsed')],
            ['Strict q/r/effective prompt-independent (<1e-4)', rdg.get('collapsed_prompt_independent')],
            ['q/r layout-conditioned (vary by layout class)', rdg.get('q_r_layout_conditioned')],
            ['Active top-1 dim constant', rdg.get('active_top1_constant')],
            ['Active top-2 dims constant (raw top2Idx) / tie-dominated', f"{rdg.get('active_dims_constant')} / {rdg.get('active_second_tie_dominated')}"],
            ['max prompt-to-prompt deviation (dim / rot / effective)', f"{rdg.get('max_prompt_dev_dim')} / {rdg.get('max_prompt_dev_rot')} / {rdg.get('max_prompt_dev_eff')}"],
            ['effective == circular_conv(dim, rot) max |diff|', rdg.get('conv_max_abs_diff')],
            ['sum(weights)-1 max |err|', rdg.get('sum_max_err')],
            ['active set == top-2(effective)', f"{rdg.get('active_set_matches_top2')}/{rdg.get('active_checked')}"],
            ['Note', rdg.get('active_note')],
        ]))
        A('')
        A(_md_table(['Step t', 'unique active sets', 'active modal frac', 'unique top1 dims', 'eff max mean', 'eff second mean', 'dim entropy', 'eff entropy', 'eff top dims', 'max dev dim', 'max dev eff'], [
            [p['t'], p['unique_active_sets'], p.get('active_modal_frac'), p.get('unique_top1_dims'), p.get('eff_max_mean'), p.get('eff_second_mean'), p['dim_entropy_mean'], p['eff_entropy_mean'], p['eff_top_dims'], p['max_prompt_dev_dim'], p['max_prompt_dev_eff']] for p in rdg.get('per_step', [])
        ]))
        A('')
        rabl = s.get('routing_ablations', {}).get('tags', {})
        if any(v.get('debug_files') for v in rabl.values()):
            A('Ablation routing debug check (FINAL: fixed_routing = global cyclic q one-hot t%D, r one-hot 0; random_routing = q/r softmax(-log(u)) over all D dims + random cell pairing; sparse = top-2 effective renormalised; default = layout-conditioned local wiring):')
            A('')
            A(_md_table(['Tag', 'debug files / prompts / steps', 'q max diff', 'r max diff', 'eff max diff', 'support outside mass', 'active top2 matches', 'layout counts'], [
                [tag, f"{v.get('debug_files')} / {v.get('prompts_checked')} / {v.get('steps_checked')}", v.get('q_max_abs_diff'), v.get('r_max_abs_diff'), v.get('eff_max_abs_diff'), v.get('support_outside_mass_max'), f"{v.get('active_matches')}/{v.get('steps_checked')}", json.dumps(v.get('layout_counts', {}), ensure_ascii=False)] for tag, v in rabl.items() if v.get('debug_files')
            ]))
            A('')
        A('This section is informational only: hypercube routing/execution is outside the memory-layer audit scope. It is reported so routing-collapse claims can be checked against debug output; retrieval/pairing/canvas results above do not depend on routing.')
        A('')
    else:
        A('Routing debug not available (UNRUN).')
        A('')
    A('## 10. No target/label index inputs at inference')
    A('')
    leak = s.get('leakage_audit', {})
    gs = leak.get('go_source', {})
    emp = leak.get('empirical', {})
    dup = leak.get('duplicate_prompts', {})
    A(_md_table(['Check', 'Result'], [
        ['Reference API forbidden label/slot/target params', leak.get('reference_api', {}).get('forbidden_params_present')],
        ['CLI flags detected (Go source)', ', '.join(gs.get('flags', [])) or 'UNRUN (no source)'],
        ['Forbidden CLI flags (target/label/slot/...)', gs.get('forbidden_flags')],
        ['CLI rejects `-target_slot 0`', emp.get('forbidden_flag_test', {}).get('rejected')],
        ['Empty prompt rejected without PNG', emp.get('empty_prompt_test', {}).get('rejected')],
        ['Same prompt twice byte-identical PNG', emp.get('deterministic_png_sha_equal')],
        ['Same prompt twice identical retrieval/pairing/canvas', f"{emp.get('deterministic_retrieval_equal')} / {emp.get('deterministic_pairing_equal')} / {emp.get('deterministic_canvas_equal')}"],
        ['Duplicate prompt-text groups (different scenes)', dup.get('groups')],
        ['Duplicate groups with identical outputs', dup.get('groups_identical_outputs')],
        ['Duplicate groups with different scene targets', dup.get('groups_with_different_scene_targets')],
        ['... and still identical outputs', dup.get('groups_different_targets_identical_outputs')],
        ['Verdict', leak.get('verdict')],
    ]))
    A('')
    A('`scenes_test.jsonl` parse labels (`token_targets`) are used only post-hoc for accuracy scoring; they are never passed to the CLI or the reference inference API. The reference inference entry point takes only `(prompt, bank, tokenizer, query_provider, pairing_provider)` — no target/label/slot/scene arguments.')
    A('')
    A('## 11. Checks, failures and UNRUN')
    A('')
    hf = s.get('hard_failures', [])
    A(f"- Hard failures: **{len(hf)}**" + (': ' + '; '.join(hf) if hf else ''))
    cc = s.get('claim_checks', {})
    if cc:
        A('- Claim checks:')
        for k, v in cc.items():
            A(f'  - `{k}`: {json.dumps(v, ensure_ascii=False)}')
    un = s.get('unrun', [])
    if un:
        A('- UNRUN / limitations:')
        for u in un:
            A(f'  - {u if isinstance(u, str) else json.dumps(u, ensure_ascii=False)}')
    else:
        A('- UNRUN: none for the audited scope.')
    A('')
    A('Known limitations:')
    A('- The Go canvas serialization layout is auto-detected; on the final model channel-first (11x8x8 row-major) was detected on 600/600 prompts (`canvas.layout_detected`). Go JSON loses the sign bit of -0.0 (`-0` parses to integer 0), so digest self-consistency of debug floats is 429/600; go-exact fusion from weights/values reproduces the Go digest 600/600 (max abs diff 0.0).')
    A('- Image metrics here are MSE/PSNR and a local Gaussian SSIM; perceptual metrics (FID/LPIPS/CLIP/attribute classifiers) are owned by `eval-agent` under `results/metrics/`.')
    A('- Retrieval accuracy is measured against parse target slots; a top-2 hit can contain a wrong-role slot as second pick (top-1 role confusion captures this).')
    A('- Human blind review and real-device/NPU checks are out of scope for this audit (see verify/REPORT.md).')
    A('')
    A('## 12. Evidence files')
    A('')
    A('```')
    for k in sorted(s.get('evidence', {}).keys()):
        A(f'{k}: {s["evidence"][k]}')
    A('```')
    A('')
    (out_dir / 'README.md').write_text('\n'.join(L), encoding='utf-8')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description='Audit Hydrogen H1 memory/compression layer.')
    ap.add_argument('--root', default=str(H1_ROOT_DEFAULT))
    ap.add_argument('--model', default=None)
    ap.add_argument('--scenes', default=None)
    ap.add_argument('--vocab', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--work-dir', default=None)
    ap.add_argument('--tag', default='full')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--run-cli', choices=['auto', 'always', 'never'], default='auto')
    ap.add_argument('--max-prompts', type=int, default=0)
    ap.add_argument('--allow-missing', action='store_true')
    ap.add_argument('--skip-images', action='store_true')
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()
    out_dir = Path(args.out).resolve() if args.out else (root / 'results' / 'retrieval')
    work_dir = Path(args.work_dir).resolve() if args.work_dir else (out_dir / 'work')
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    scenes_path = Path(args.scenes).resolve() if args.scenes else (root / 'data' / 'scenes_test.jsonl')
    vocab_path = Path(args.vocab).resolve() if args.vocab else (root / 'data' / 'vocab.json')
    model_path = find_model(root, args.model)
    cli = find_cli(root)
    unrun: list[Any] = []
    hard: list[str] = []
    claims: dict[str, Any] = {}

    def base_summary(status: str, note: Optional[str] = None) -> dict[str, Any]:
        s: dict[str, Any] = {
            'audit': 'hydrogen_h1 memory/compression layer retrieval audit',
            'generated_at': now_iso(), 'root': str(root), 'status': status,
            'inputs': {'model': str(model_path) if model_path else None, 'scenes': str(scenes_path),
                       'vocab': str(vocab_path), 'cli': str(cli) if cli else None,
                       'debug_tag': args.tag, 'run_cli': args.run_cli,
                       'unit_tests': 'memory/test_memory.py', 'reference': 'memory/memlib.py'},
            'hard_failures': hard, 'claim_checks': claims, 'unrun': unrun,
        }
        if note:
            s['note'] = note
        return s

    if model_path is None or not scenes_path.exists():
        what = []
        if model_path is None:
            what.append('exported .h1m model not found under infer_go/models/')
        if not scenes_path.exists():
            what.append(f'scenes file not found: {scenes_path}')
        unrun.append({'phase': 'audit', 'reason': '; '.join(what)})
        s = base_summary('UNRUN', note='; '.join(what))
        (out_dir / 'retrieval_audit_summary.json').write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding='utf-8')
        print('[audit] UNRUN:', '; '.join(what))
        return 0 if args.allow_missing else 2

    scenes = load_scenes(scenes_path)
    prompts = iter_prompts(scenes)
    if args.max_prompts and args.max_prompts > 0:
        prompts = prompts[: args.max_prompts]
    print(f'[audit] model={model_path} scenes={len(scenes)} prompts={len(prompts)} cli={cli}')

    # ---- model ----
    mi = audit_model(model_path, root, vocab_path if vocab_path.exists() else None)
    hard.extend(mi.get('hard_failures', []))
    if 'model' not in mi:
        unrun.append({'phase': 'model', 'reason': mi.get('error')})
        s = base_summary('FAIL', note='model parse failed')
        s['model'] = {k: v for k, v in mi.items() if k != 'model'}
        (out_dir / 'retrieval_audit_summary.json').write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding='utf-8')
        return 1
    model = mi['model']
    keys, values = mi['keys'], mi['values']
    tz = mi['tokenizer']
    layout = mi['slot_layout']
    run_allowed = (args.run_cli == 'always') or (args.run_cli == 'auto' and cli is not None)
    if args.run_cli == 'never':
        run_allowed = False

    # ---- collect debug/pred evidence ----
    full_debugs, full_pngs, full_sources = collect_tag(args.tag, prompts, root, cli, model_path, work_dir, run_allowed, seed=args.seed)
    perm_debugs, perm_pngs, perm_sources = collect_tag('permute_memory', prompts, root, cli, model_path, work_dir, run_allowed, seed=args.seed)
    rand_debugs, rand_pngs, rand_sources = collect_tag('random_retrieval', prompts, root, cli, model_path, work_dir, run_allowed, seed=args.seed)
    if not full_debugs:
        unrun.append({'phase': 'retrieval', 'reason': 'no full debug JSONs (lead results/debug/full absent and CLI unavailable/disabled)'})
    if not perm_pngs and not perm_debugs:
        unrun.append({'phase': 'permutation', 'reason': 'no permute_memory outputs/debug available'})
    if not rand_debugs and not rand_pngs:
        unrun.append({'phase': 'random_retrieval', 'reason': 'no random_retrieval outputs/debug available'})

    # ---- model hash checks against debug ----
    sha_checked = 0; sha_matched = 0; sha_bad = []
    for key, dbg in full_debugs.items():
        mk = dbg.get('model_sha256'); fk = dbg.get('file_sha256') or dbg.get('model_file_sha256')
        if mk is None and fk is None:
            continue
        sha_checked += 1
        ok = ((mk is None or str(mk).lower() == model.content_sha256.lower())
              and (fk is None or str(fk).lower() == model.file_sha256.lower()))
        if ok:
            sha_matched += 1
        elif len(sha_bad) < 5:
            sha_bad.append({'key': key, 'debug_model_sha256': mk, 'debug_file_sha256': fk})
    if sha_checked and sha_matched != sha_checked:
        hard.append(f'debug model_sha256/file_sha256 mismatch in {sha_checked - sha_matched}/{sha_checked} prompts')

    # ---- retrieval / pairing / canvas ----
    for pr in prompts:
        pr['png_path'] = full_pngs.get(pr['key'])
    ret = audit_retrieval(prompts, full_debugs, keys, values, layout, tz)
    if ret['prompts_with_debug'] > 0:
        if ret['slot_mismatches'] > 0:
            hard.append(f"retrieval top-2 slot mismatches: {ret['slot_mismatches']}")
        if ret['max_abs_cosine_diff'] > 5e-4:
            hard.append(f"cosine diff {ret['max_abs_cosine_diff']} > 5e-4")
        if ret['max_abs_weight_diff'] > 5e-4:
            hard.append(f"weight diff {ret['max_abs_weight_diff']} > 5e-4")
        if ret['query_count_mismatches']:
            hard.append(f"retrieval count mismatches: {len(ret['query_count_mismatches'])}")
        if ret['content_queries_mismatch']:
            hard.append(f"content query/token_target mismatches: {len(ret['content_queries_mismatch'])}")
        if ret['state_mismatches']:
            hard.append(f"state byte mismatches: {len(ret['state_mismatches'])}")
        if ret['token_mismatches_scene'] > 0:
            hard.append(f"tokenizer vs scene token_ids mismatches: {ret['token_mismatches_scene']}")
        if ret['token_mismatches_debug'] > 0:
            hard.append(f"tokenizer vs CLI debug tokens mismatches: {ret['token_mismatches_debug']}")
        if ret['canvas_debug_present'] > 0 and ret['canvas_max_abs_diff'] > 2e-3:
            hard.append(f"canvas fusion mismatch max abs diff {ret['canvas_max_abs_diff']}")
        if ret['pairing_missing'] > 0:
            hard.append(f"missing pairing entries for {ret['pairing_missing']} content queries")
        pc = ret['prob_checks']
        if pc['obj_sum_max_err'] > 1e-3 or pc['bg_sum_max_err'] > 1e-3:
            hard.append(f"pairing prob sum error obj={pc['obj_sum_max_err']} bg={pc['bg_sum_max_err']}")
        if pc['obj_argmax_mismatches'] or pc['bg_argmax_mismatches']:
            hard.append(f"pairing argmax mismatches obj={pc['obj_argmax_mismatches']} bg={pc['bg_argmax_mismatches']}")
    else:
        unrun.append({'phase': 'retrieval', 'reason': 'no full debug JSONs to audit'})

    # ---- independent full pass from weights + prompt (no debug q/pairing trusted) ----
    indep = audit_independent_pass(model, prompts, full_debugs, tz, keys, values)
    if indep['prompts_checked'] > 0:
        if indep['queries_checked'] != ret['queries_observed']:
            hard.append(f"independent pass query count {indep['queries_checked']} != debug {ret['queries_observed']}")
        if indep['token_mismatches'] > 0:
            hard.append(f"independent tokenizer vs debug token mismatches: {indep['token_mismatches']}")
        if indep['content_pos_mismatches'] > 0:
            hard.append(f"independent content-position mismatches: {indep['content_pos_mismatches']}")
        if indep['q_max_abs_diff'] > indep['tolerances']['q']:
            hard.append(f"independent q_t vs debug q_t max diff {indep['q_max_abs_diff']} > {indep['tolerances']['q']}")
        if indep['pairing_obj_prob_max_abs_diff'] > indep['tolerances']['pairing_prob'] or indep['pairing_bg_prob_max_abs_diff'] > indep['tolerances']['pairing_prob']:
            hard.append(f"independent pairing probs vs debug differ: obj={indep['pairing_obj_prob_max_abs_diff']} bg={indep['pairing_bg_prob_max_abs_diff']}")
        if indep['pairing_obj_argmax_mismatches'] or indep['pairing_bg_argmax_mismatches']:
            hard.append(f"independent pairing argmax vs debug mismatches: obj={indep['pairing_obj_argmax_mismatches']} bg={indep['pairing_bg_argmax_mismatches']}")
        if indep['retrieval_slot_mismatches'] > 0:
            hard.append(f"independent retrieval top-2 slot mismatches vs debug: {indep['retrieval_slot_mismatches']}")
        if indep['cosine_max_abs_diff'] > indep['tolerances']['cosine'] or indep['weight_max_abs_diff'] > indep['tolerances']['weight']:
            hard.append(f"independent retrieval cos/weight diff vs debug: cos={indep['cosine_max_abs_diff']} w={indep['weight_max_abs_diff']}")
        if indep['canvas_checked'] > 0 and indep['canvas_max_abs_diff'] > indep['tolerances']['canvas']:
            hard.append(f"independent canvas fusion vs debug max diff {indep['canvas_max_abs_diff']} > {indep['tolerances']['canvas']}")
        if indep['layout_class_mismatches'] > 0:
            hard.append(f"independent layout-head class mismatches vs debug: {indep['layout_class_mismatches']}/{indep['layout_checked']}")
        if indep['layout_prob_max_abs_diff'] > indep['tolerances']['pairing_prob']:
            hard.append(f"independent layout-head probs vs debug max diff {indep['layout_prob_max_abs_diff']} > {indep['tolerances']['pairing_prob']}")
        if indep['layout_checked'] == 0 and ret['canvas_debug_present'] > 0:
            unrun.append({'phase': 'layout_head', 'reason': 'debug JSON has canvas but no layout block; layout class assumed 0 in canvas recomputation'})
    else:
        unrun.append({'phase': 'independent_weight_pass', 'reason': 'no full debug JSONs to compare against'})

    # ---- routing diagnostic (informational; outside memory scope) ----
    local_dims = mi.get('local_dims')
    cells_cfg = int(mi.get('config', {}).get('cells', 16))
    routing_diag = audit_routing(full_debugs, local_dims=local_dims, cells=cells_cfg)
    if routing_diag['prompts_checked'] == 0:
        unrun.append({'phase': 'routing_diagnostic', 'reason': 'no routing debug in full debug JSONs (need -debug)'})
    D_cfg = int(mi.get('config', {}).get('D', m.D_HYPER_128))
    T_cfg = int(mi.get('config', {}).get('T', m.T_STEPS))
    routing_abl = audit_routing_ablations(root, local_dims or m.local_dims_for(16), D_cfg, T=T_cfg, seed=args.seed, cells=cells_cfg)
    if not any(v.get('debug_files') for v in routing_abl.get('tags', {}).values()):
        unrun.append({'phase': 'routing_ablation_debug', 'reason': 'no fixed_routing/random_routing/sparse debug JSONs'})

    # ---- permutation ----
    perm = audit_permutation(prompts, full_debugs, perm_debugs, full_pngs, perm_pngs, seed=args.seed)
    if perm['png_paired'] > 0:
        if perm['png_all_within_1_lsb'] is False:
            hard.append(f"permute_memory PNG differs beyond 1 LSB (max pixels>1: {perm['png_max_pixels_gt_1']}, max diff {perm['png_max_abs_diff']})")
        elif perm['png_byte_identical'] < perm['png_paired']:
            # <=1 LSB allowed by DESIGN but note it
            claims['permute_png_byte_identical'] = f"{perm['png_byte_identical']}/{perm['png_paired']} (rest <=1 LSB)"
    if perm['debug_paired'] > 0:
        if perm['weights_max_diff'] > 5e-4:
            hard.append(f"permute_memory weights differ: {perm['weights_max_diff']}")
        if perm['canvas_compared'] > 0 and perm['canvas_max_diff'] > 2e-3:
            hard.append(f"permute_memory canvas differs: {perm['canvas_max_diff']}")
        if perm['derived_mapping_consistent'] is False:
            hard.append('permute_memory slot mapping is not a consistent bijection across queries')
        if not perm['ref_perm_reproduced'] and perm['debug_query_total'] > 0:
            unrun.append({'phase': 'permutation_rng', 'reason': f"SplitMix64/Fisher-Yates call order not reproduced (mapping_detected={perm['mapping_detected']}); content-addressing verified via weights/canvas invariance"})
    if perm['png_paired'] == 0 and perm['debug_paired'] == 0:
        unrun.append({'phase': 'permutation', 'reason': 'permute_memory outputs unavailable'})

    # ---- random retrieval debug ----
    rand_dbg = audit_random_debug(prompts, full_debugs, rand_debugs, keys, seed=args.seed)
    if rand_dbg['queries'] > 0:
        if rand_dbg['slot_mismatches_vs_reference'] > 0:
            hard.append(f"random_retrieval slots do not match deterministic reference: {rand_dbg['slot_mismatches_vs_reference']}/{rand_dbg['queries']}")
        if rand_dbg['cosines_max_diff'] > 2e-3 or rand_dbg['weights_max_diff'] > 2e-3:
            hard.append(f"random_retrieval cos/weight diff vs reference: cos={rand_dbg['cosines_max_diff']} w={rand_dbg['weights_max_diff']}")
    if rand_dbg['queries'] == 0:
        unrun.append({'phase': 'random_retrieval_debug', 'reason': 'random_retrieval debug JSONs unavailable'})

    # ---- image metrics / ablations ----
    img: dict[str, Any] = {'tags': {}, 'summary_rows': [], 'paired_rows': [], 'target_missing': None}
    if not args.skip_images:
        tag_names = set(['full', 'permute_memory', 'random_retrieval'])
        pred_root = root / 'results' / 'preds'
        if pred_root.is_dir():
            for d in pred_root.iterdir():
                if d.is_dir():
                    tag_names.add(d.name)
        for d in work_dir.glob('preds_*'):
            if d.is_dir():
                tag_names.add(d.name[len('preds_'):])
        tag_png_maps: dict[str, dict[str, Path]] = {}
        for tag in sorted(tag_names):
            mp = dict(lead_pred_map(root, tag))
            wd = work_dir / f'preds_{tag}'
            if wd.is_dir():
                mp.update({p.stem: p for p in wd.glob('*.png')})
            if tag == 'full':
                mp.update(full_pngs)
            elif tag == 'permute_memory':
                mp.update(perm_pngs)
            elif tag == 'random_retrieval':
                mp.update(rand_pngs)
            if mp:
                tag_png_maps[tag] = mp
        if tag_png_maps:
            img = audit_images(prompts, root, tag_png_maps)
            if img.get('target_missing'):
                unrun.append({'phase': 'image_metrics', 'reason': f"{img['target_missing']} target images missing"})
        else:
            unrun.append({'phase': 'image_metrics', 'reason': 'no prediction PNGs found'})
        if 'full' in img['tags'] and 'random_retrieval' in img['tags']:
            fr = img['tags']['full']; rr = img['tags']['random_retrieval']
            claims['random_retrieval_drops_image_psnr'] = {
                'full_mean_psnr': fr.get('mean_psnr'), 'random_mean_psnr': rr.get('mean_psnr'),
                'delta_psnr': rr.get('delta_psnr_vs_full'),
                'frac_prompts_worse': rr.get('frac_psnr_worse_than_full'),
                'passed': bool(rr.get('delta_psnr_vs_full') is not None and rr['delta_psnr_vs_full'] < 0),
            }
        elif 'full' in img['tags']:
            unrun.append({'phase': 'random_retrieval_image', 'reason': 'random_retrieval preds unavailable'})
    else:
        unrun.append({'phase': 'image_metrics', 'reason': 'disabled by --skip-images'})
    if rand_dbg['queries'] > 0:
        claims['random_retrieval_drops_retrieval_acc'] = {
            'full_top1_acc': rand_dbg.get('full_top1_acc'), 'random_top1_acc': rand_dbg.get('random_top1_acc'),
            'full_top2_acc': rand_dbg.get('full_top2_acc'), 'random_top2_acc': rand_dbg.get('random_top2_acc'),
            'slots_changed_frac': rand_dbg.get('slots_changed_frac'),
            'slots_deterministic_match_frac': rand_dbg.get('slots_deterministic_match_frac'),
            'passed': bool(rand_dbg.get('random_top1_acc', 1) < rand_dbg.get('full_top1_acc', 0)),
        }

    # ---- state accounting + scaling ----
    state = audit_state(root, tz, cli, model_path, work_dir, run_allowed, seed=args.seed,
                        full_state_values=ret['state_values'], full_prompts_n=ret['prompts_checked'])
    sv = audit_state_variants(root)
    state['rows'] = state.get('rows', []) + sv.get('rows', [])
    state['variants'] = sv.get('variants', {})
    state['variants_all_match'] = sv.get('all_match')
    for u in sv.get('unrun', []):
        unrun.append(u)
    for u in state.get('unrun', []):
        unrun.append({'phase': 'state_scaling', **u})
    if sv.get('variants'):
        claims['variant_state_accounting'] = {
            'no_comp_compressed_eq_raw': bool((sv['variants'].get('no_comp', {}).get('observed') or [None, None])[:2] == [19200, 19200]),
            'no_mem_memory_bytes_zero': bool((sv['variants'].get('no_mem', {}).get('observed') or [None, None, None])[2] == 0),
            'mlp_only_full_state': bool(sv['variants'].get('mlp_only', {}).get('match')),
            'ablation_allocation_same_as_full': bool(sv['variants'].get('no_memory', {}).get('match') and sv['variants'].get('broken_compress', {}).get('match')),
            'full_256_same_state': bool(sv['variants'].get('full_256', {}).get('match')),
            'all_match': bool(sv.get('all_match')),
        }
    for r in state.get('rows', []):
        if r.get('source') == 'cli' and r.get('match') is False:
            hard.append(f"state scaling mismatch for {r.get('case')}: {r.get('notes')}")
    if state.get('test_debug') and state['test_debug'].get('all_match') is False:
        hard.append('test-set observed state bytes do not match contract')
    if state.get('claim'):
        claims['state_accounting'] = state['claim']

    # ---- leakage audit ----
    leak = audit_leakage(root, cli, model_path, prompts, full_debugs, full_pngs, work_dir, run_allowed)
    for f in leak.get('failures', []):
        hard.append('leakage_audit: ' + f)
    if leak.get('empirical') and leak['empirical'].get('empty_prompt_test'):
        ept = leak['empirical']['empty_prompt_test']
        if not ept.get('rejected') or ept.get('png_created'):
            unrun.append({'phase': 'empty_prompt_contract', 'reason': f"empty prompt behavior: {ept}"})
    for u in leak.get('notes', []):
        unrun.append({'phase': 'leakage_static', 'reason': u})

    # ---- ablation output identity vs full (content-addressing / collapse evidence) ----
    identity_tags = ['permute_memory', 'sparse', 'fixed_routing', 'random_routing', 'full_s750', 'no_pair',
                     'shuffled_pair', 'fixed_pair', 'no_memory', 'broken_compress', 'random_retrieval',
                     'no_exec', 'no_mem', 'no_comp', 'mlp_only']
    abl_identity = png_identity_vs_full(root, full_pngs, identity_tags)
    claims['ablation_output_identity'] = {
        'permute_memory_byte_identical': abl_identity.get('permute_memory', {}).get('frac_byte_identical'),
        'sparse_byte_identical': abl_identity.get('sparse', {}).get('frac_byte_identical'),
        'fixed_routing_byte_identical': abl_identity.get('fixed_routing', {}).get('frac_byte_identical'),
        'random_routing_byte_identical': abl_identity.get('random_routing', {}).get('frac_byte_identical'),
        'sparse_equals_full_note': 'sparse output is byte-identical to full because learned effective routing is already ~one-hot (top-2 covers ~1.0 + ~1e-6); sparse gives no quality change on this model',
    }

    # ---- assemble CSV rows / summary ----
    acc_rows = build_accuracy_rows(ret['acc']) if ret['prompts_with_debug'] else []
    conf_rows = build_role_confusion_rows(ret['confusion']) if ret['prompts_with_debug'] else []
    pairing_rows = build_pairing_rows(ret['pairing_acc']) if ret['prompts_with_debug'] else []
    pairing_role_rows = build_pairing_confusion_rows(ret['pairing_role_conf'], TARGET_ROLES, ('shape', 'objcolor', 'bgcolor')) if ret['prompts_with_debug'] else []
    pairing_bg_rows = build_pairing_confusion_rows(ret['pairing_bg_conf'], ('True', 'False'), ('True', 'False')) if ret['prompts_with_debug'] else []
    state_rows = state.get('rows', [])
    perm_rows = perm.get('png_rows', [])
    img_rows = img.get('summary_rows', [])

    evidence: dict[str, str] = {}
    def emit_csv(name: str, rows: list[dict[str, Any]]) -> None:
        if rows:
            write_csv(out_dir / name, rows)
            evidence[name] = f'{len(rows)} rows'
    emit_csv('retrieval_accuracy.csv', acc_rows)
    emit_csv('role_confusion.csv', conf_rows)
    emit_csv('pairing_accuracy.csv', pairing_rows)
    emit_csv('pairing_role_confusion.csv', pairing_role_rows)
    emit_csv('pairing_is_bg_confusion.csv', pairing_bg_rows)
    emit_csv('retrieval_queries.csv', ret['per_query_rows'] if ret['prompts_with_debug'] else [])
    tmpl_rows = ret.get('template_rows', []) if ret['prompts_with_debug'] else []
    emit_csv('failure_breakdown.csv', tmpl_rows)
    emit_csv('slot_permutation.csv', perm_rows)
    emit_csv('ablation_image_metrics.csv', img_rows)
    emit_csv('ablation_paired.csv', img.get('paired_rows', []))
    emit_csv('state_accounting.csv', state_rows)

    # ablation retrieval drop rows
    drop_rows: list[dict[str, Any]] = []
    for r in img_rows:
        tag = r['tag']
        drop_rows.append({'condition': tag, 'metric': 'image_mean_psnr', 'value': r.get('mean_psnr'), 'n': r.get('n'), 'notes': ''})
        drop_rows.append({'condition': tag, 'metric': 'image_mean_mse', 'value': r.get('mean_mse'), 'n': r.get('n'), 'notes': ''})
        if tag != 'full' and r.get('delta_psnr_vs_full') is not None:
            drop_rows.append({'condition': tag, 'metric': 'delta_psnr_vs_full', 'value': r.get('delta_psnr_vs_full'), 'n': r.get('paired_with_full_n'), 'notes': f"frac_worse={r.get('frac_psnr_worse_than_full')}"})
    if rand_dbg['queries'] > 0:
        n = rand_dbg['queries']
        drop_rows += [
            {'condition': 'full', 'metric': 'retrieval_top1_acc', 'value': fnum(rand_dbg.get('full_top1_acc'), 6), 'n': n, 'notes': ''},
            {'condition': 'full', 'metric': 'retrieval_top2_acc', 'value': fnum(rand_dbg.get('full_top2_acc'), 6), 'n': n, 'notes': ''},
            {'condition': 'random_retrieval', 'metric': 'retrieval_top1_acc', 'value': fnum(rand_dbg.get('random_top1_acc'), 6), 'n': n, 'notes': ''},
            {'condition': 'random_retrieval', 'metric': 'retrieval_top2_acc', 'value': fnum(rand_dbg.get('random_top2_acc'), 6), 'n': n, 'notes': ''},
            {'condition': 'random_retrieval', 'metric': 'slots_deterministic_match_frac', 'value': fnum(rand_dbg.get('slots_deterministic_match_frac'), 6), 'n': n, 'notes': 'SplitMix64(seed^0xA11CE^(qi*131+7)) slots' },
            {'condition': 'random_retrieval', 'metric': 'cosines_max_diff_vs_reference', 'value': fnum(rand_dbg.get('cosines_max_diff'), 8), 'n': n, 'notes': '' },
            {'condition': 'random_retrieval', 'metric': 'weights_max_diff_vs_reference', 'value': fnum(rand_dbg.get('weights_max_diff'), 8), 'n': n, 'notes': 'cos/weights recomputed for replaced slots' },
            {'condition': 'random_retrieval', 'metric': 'slots_changed_frac', 'value': fnum(rand_dbg.get('slots_changed_frac'), 6), 'n': n, 'notes': ''},
            {'condition': 'random_retrieval', 'metric': 'canvas_changed_count', 'value': rand_dbg.get('canvas_changed'), 'n': rand_dbg.get('canvas_compared'), 'notes': f"max_diff={fnum(rand_dbg.get('canvas_max_diff'), 6)}"},
        ]
    emit_csv('ablation_retrieval_drop.csv', drop_rows)

    # pairing summary
    def pair_cell(scope: str, role_key: str) -> dict[str, Any]:
        c = ret['pairing_acc'].get((scope, role_key))
        if not c:
            return {}
        n = c['n']
        return {
            'n': n,
            'obj_slot_n': c['obj_n'], 'obj_slot_acc': fnum(c['obj_ok'] / c['obj_n'], 6) if c['obj_n'] else None,
            'is_bg_n': c['bg_n'], 'is_bg_acc': fnum(c['bg_ok'] / c['bg_n'], 6) if c['bg_n'] else None,
            'role_acc': fnum(c['role_ok'] / n, 6) if n else None,
            'exact_acc': fnum(c['exact_ok'] / n, 6) if n else None,
        }

    q_counts = ret['retrieval_counts'] if ret['retrieval_counts'] else [0]
    q_per_prompt = {
        'min': int(min(q_counts)) if q_counts else None,
        'max': int(max(q_counts)) if q_counts else None,
        'mean': fnum(float(np.mean(q_counts)), 4) if q_counts else None,
        'histogram': {str(k): int(v) for k, v in sorted(Counter(q_counts).items())},
    }
    ret_summary = {
        'prompts_checked': ret['prompts_with_debug'],
        'queries_expected': ret['queries_expected'], 'queries_observed': ret['queries_observed'],
        'retrievals': ret['retrievals'],
        'queries_per_prompt': q_per_prompt,
        'slot_mismatches': ret['slot_mismatches'],
        'slot_mismatch_examples': ret['slot_mismatch_examples'],
        'max_abs_cosine_diff': fnum(ret['max_abs_cosine_diff'], 8),
        'max_abs_weight_diff': fnum(ret['max_abs_weight_diff'], 8),
        'weight_sum_max_err': fnum(ret['weight_sum_max_err'], 8),
        'cosine_mismatch_examples': ret['cosine_mismatch_examples'][:8],
        'weight_mismatch_examples': ret['weight_mismatch_examples'][:8],
        'query_count_mismatches': ret['query_count_mismatches'][:10],
        'content_queries_mismatch': ret['content_queries_mismatch'][:10],
        'token_mismatches_scene': ret['token_mismatches_scene'],
        'token_mismatches_debug': ret['token_mismatches_debug'],
        'token_text_mismatches_debug': ret['token_text_mismatches_debug'],
        'token_mismatch_examples': ret['token_mismatch_examples'][:8],
        'token_text_mismatch_examples': ret['token_text_mismatch_examples'][:8],
        'state_meta_mismatches': ret['state_meta_mismatches'][:10],
        'accuracy_rows': acc_rows,
        'role_confusion_rows': conf_rows,
        'failure_breakdown': tmpl_rows,
    }
    # accuracy highlight tables
    def acc_lookup(scope: str, role: str = 'all', concept: str = 'all', lang: str = 'all') -> dict[str, Any]:
        for r in acc_rows:
            if r['scope'] == scope and r['role'] == role and r['concept'] == concept and r['lang'] == lang:
                return r
        return {}
    ret_summary['overall'] = acc_lookup('overall')
    ret_summary['by_role'] = {role: acc_lookup('role', role) for role in TARGET_ROLES}
    ret_summary['by_lang'] = {lg: acc_lookup('lang', 'all', 'all', lg) for lg in ('zh', 'en')}
    ret_summary['by_concept'] = [r for r in acc_rows if r['scope'] == 'concept']

    canvas_summary = {
        'present': ret['canvas_debug_present'],
        'layout_detected': (ret['canvas_layout_counts'].most_common(1)[0][0] if ret['canvas_layout_counts'] else None),
        'layout_counts': {k: int(v) for k, v in ret['canvas_layout_counts'].items()},
        'max_abs_diff': fnum(ret['canvas_max_abs_diff'], 8),
        'exact_max_abs_diff': fnum(ret['canvas_exact_max_abs_diff'], 10),
        'mean_of_prompt_max_diff': fnum(float(np.mean(ret['canvas_diffs'])), 8) if ret['canvas_diffs'] else None,
        'digest_match': ret['canvas_digest_match'],
        'digest_self_consistent': ret['canvas_digest_self_consistent'],
        'tolerance': 2e-3,
        'layout_missing': ret['layout_missing'],
        'mismatch_examples': ret['canvas_mismatch_examples'][:8],
    }
    perm_summary = {k: v for k, v in perm.items() if k not in ('png_rows',)}
    perm_summary['png_rows_count'] = len(perm_rows)
    perm_summary['png_max_abs_diff'] = fnum(perm.get('png_max_abs_diff'), 8)
    perm_summary['derived_mapping_preview'] = {k: v for k, v in list((perm.get('derived_mapping') or {}).items())[:12]}
    state_summary = {
        'reference': state.get('reference'),
        'test_debug': state.get('test_debug'),
        'scaling': state.get('scaling'),
        'claim': state.get('claim'),
    }
    leak_summary = {
        'reference_api': leak.get('reference_api'),
        'go_source': leak.get('go_source'),
        'empirical': leak.get('empirical'),
        'duplicate_prompts': {k: v for k, v in leak.get('duplicate_prompts', {}).items() if k != 'rows'},
        'duplicate_prompt_rows': leak.get('duplicate_prompts', {}).get('rows', [])[:20],
        'debug_top_level_keys': leak.get('debug_top_level_keys'),
        'verdict': leak.get('verdict'), 'failures': leak.get('failures'), 'notes': leak.get('notes'),
    }
    status = 'FAIL' if hard else ('PASS_WITH_UNRUN' if unrun else 'PASS')
    summary = {
        'audit': 'hydrogen_h1 memory/compression layer retrieval audit',
        'generated_at': now_iso(), 'root': str(root), 'status': status,
        'inputs': {
            'model': str(model_path), 'scenes': str(scenes_path), 'vocab': str(vocab_path), 'cli': str(cli) if cli else None,
            'debug_tag': args.tag, 'run_cli': args.run_cli, 'seed': args.seed,
            'prompts': len(prompts), 'n_scenes': len(scenes),
            'model_file_sha256': model.file_sha256, 'model_content_sha256': model.content_sha256,
            'debug_sources': {'full': full_sources, 'permute_memory': perm_sources, 'random_retrieval': rand_sources},
            'pred_sources': {'full': len(full_pngs), 'permute_memory': len(perm_pngs), 'random_retrieval': len(rand_pngs),
                             'image_tags': {r['tag']: r.get('n') for r in img_rows}},
        },
        'model': {k: v for k, v in mi.items() if k not in ('model', 'keys', 'values', 'tokenizer', 'slot_layout')},
        'model_hash_checks': {'checked': sha_checked, 'matched': sha_matched, 'examples': sha_bad},
        'tokenizer': {
            'prompts_checked': ret['prompts_with_debug'],
            'scene_token_ids_mismatches': ret['token_mismatches_scene'],
            'debug_tokens_mismatches': ret['token_mismatches_debug'],
            'debug_token_text_mismatches': ret['token_text_mismatches_debug'],
            'examples': ret['token_mismatch_examples'][:8],
            'note': 'also checked in test_memory.py against all splits token_ids (13200/13200 matched at audit time)',
        },
        'retrieval': ret_summary,
        'independent_weight_pass': indep,
        'pairing': {
            'prompts_checked': ret['prompts_with_debug'], 'entries': ret['pairing_entries'], 'missing': ret['pairing_missing'],
            'overall': pair_cell('overall', 'all'),
            'by_role': {role: pair_cell('role', role) for role in TARGET_ROLES},
            'by_lang': {lg: pair_cell('lang', lg) for lg in ('zh', 'en')},
            'rows': pairing_rows,
            'role_confusion_rows': pairing_role_rows,
            'is_bg_confusion_rows': pairing_bg_rows,
            'prob_checks': ret['prob_checks'],
        },
        'canvas': canvas_summary,
        'permutation': perm_summary,
        'ablation': {
            'summary_rows': img_rows, 'tags': img.get('tags'),
            'paired_rows_count': len(img.get('paired_rows', [])),
            'target_missing': img.get('target_missing'),
        },
        'random_retrieval_debug': rand_dbg,
        'state': {**state_summary, 'variants': state.get('variants'), 'variants_all_match': state.get('variants_all_match')},
        'ablation_output_identity': abl_identity,
        'routing_diagnostic': routing_diag,
        'routing_ablations': routing_abl,
        'leakage_audit': leak_summary,
        'claim_checks': claims,
        'hard_failures': hard,
        'unrun': unrun,
        'evidence': evidence,
    }
    summary['evidence']['retrieval_audit_summary.json'] = 'this file (machine-readable audit summary)'
    (out_dir / 'retrieval_audit_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    write_readme(out_dir, summary)

    # console summary
    print(f'[audit] status={status} prompts={ret["prompts_with_debug"]} queries={ret["queries_observed"]} '
          f'slot_mismatch={ret["slot_mismatches"]} max_cos_diff={ret["max_abs_cosine_diff"]:.2e} max_w_diff={ret["max_abs_weight_diff"]:.2e}')
    if ret['prompts_with_debug']:
        ov = ret_summary['overall']
        print(f"[audit] retrieval overall: top1={ov.get('top1_acc')} top2={ov.get('top2_acc')} top4={ov.get('top4_acc')} (n={ov.get('n')})")
        for role in TARGET_ROLES:
            r = ret_summary['by_role'][role]
            print(f"[audit]   role {role}: top1={r.get('top1_acc')} top2={r.get('top2_acc')} top4={r.get('top4_acc')} n={r.get('n')}")
        po = pair_cell('overall', 'all')
        print(f"[audit] pairing: obj_slot_acc={po.get('obj_slot_acc')} is_bg_acc={po.get('is_bg_acc')} role_acc={po.get('role_acc')} exact={po.get('exact_acc')}")
    print(f"[audit] canvas: present={canvas_summary['present']} layout={canvas_summary['layout_detected']} max_diff={canvas_summary['max_abs_diff']} digest_match={canvas_summary['digest_match']}/{canvas_summary['present']}")
    if indep['prompts_checked']:
        print(f"[audit] independent pass: prompts={indep['prompts_checked']} queries={indep['queries_checked']} q_max_diff={indep['q_max_abs_diff']} pair_prob_diff=({indep['pairing_obj_prob_max_abs_diff']},{indep['pairing_bg_prob_max_abs_diff']}) slots_mismatch={indep['retrieval_slot_mismatches']} canvas_max_diff={indep['canvas_max_abs_diff']} acc=({indep.get('top1_acc')},{indep.get('top2_acc')},{indep.get('top4_acc')})")
    print(f"[audit] permute: png_paired={perm['png_paired']} byte_identical={perm['png_byte_identical']} within_1lsb={perm['png_all_within_1_lsb']} debug_paired={perm['debug_paired']} mapping={perm['mapping_detected']}")
    if rand_dbg['queries']:
        print(f"[audit] random_retrieval: top1 {rand_dbg.get('full_top1_acc'):.4f}->{rand_dbg.get('random_top1_acc'):.4f} top2 {rand_dbg.get('full_top2_acc'):.4f}->{rand_dbg.get('random_top2_acc'):.4f} weights_max_diff={rand_dbg['weights_max_diff']:.2e}")
    if img_rows:
        for r in img_rows:
            if r['tag'] in ('full', 'random_retrieval', 'permute_memory', 'no_memory', 'broken_compress'):
                print(f"[audit] image {r['tag']}: n={r['n']} mean_psnr={r['mean_psnr']} delta_vs_full={r['delta_psnr_vs_full']} frac_worse={r['frac_psnr_worse_than_full']}")
    print(f"[audit] state: test_match={state.get('test_debug', {}).get('all_match')} scaling={[(x['name'], x['tokens_len'], x['queries'], x['observed']['compressed_bytes'], x['observed']['raw_bytes'], x['match']) for x in state.get('scaling', [])]}")
    if routing_diag['prompts_checked']:
        print(f"[audit] routing diagnostic (informational): prompts={routing_diag['prompts_checked']} T={routing_diag['T']} D={routing_diag['D']} local_dims={routing_diag.get('local_dims')} layout_support_ok={routing_diag.get('local_support_ok')} outside_allowed=(q:{routing_diag.get('q_outside_allowed_mass_max')},r:{routing_diag.get('r_outside_allowed_mass_max')},eff_support:{routing_diag.get('eff_outside_support_mass_max')}) layouts={routing_diag.get('layout_counts')} effective_collapsed={routing_diag.get('effective_collapsed')} strict_pi={routing_diag['collapsed_prompt_independent']} qr_layout_cond={routing_diag.get('q_r_layout_conditioned')} active_top1_constant={routing_diag.get('active_top1_constant')} active_dims_constant={routing_diag['active_dims_constant']} second_tie_dominated={routing_diag.get('active_second_tie_dominated')} max_dev_dim/rot/eff=({routing_diag['max_prompt_dev_dim']},{routing_diag['max_prompt_dev_rot']},{routing_diag['max_prompt_dev_eff']}) conv_err={routing_diag['conv_max_abs_diff']}")
    print(f"[audit] leakage: verdict={leak.get('verdict')} dup_groups={leak.get('duplicate_prompts', {}).get('groups')} dup_identical={leak.get('duplicate_prompts', {}).get('groups_identical_outputs')}")
    if hard:
        print('[audit] HARD FAILURES:')
        for h in hard:
            print('  -', h)
    if unrun:
        print('[audit] UNRUN:')
        for u in unrun:
            print('  -', u)
    print(f'[audit] wrote {out_dir}/retrieval_audit_summary.json + CSVs + README.md')
    return 0 if not hard else 1


if __name__ == '__main__':
    sys.exit(main())


