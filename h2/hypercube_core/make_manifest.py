#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build results/hypercube/preds_manifest.json from final artifacts (read-only over preds/tables)."""
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'results' / 'hypercube'

CKPTS = {
    'full': ROOT / 'models' / 'hypercube' / 'h2_128_full_r2_best.pt',
    'no_mem': ROOT / 'models' / 'hypercube' / 'h2_128_no_mem_r2_best.pt',
    'no_comp': ROOT / 'models' / 'hypercube' / 'h2_128_no_comp_r2_best.pt',
}
ABLATIONS = ['no_exec', 'no_memory', 'no_pair', 'shuffled_pair', 'fixed_pair', 'random_retrieval',
             'permute_memory', 'sparse', 'random_routing', 'fixed_routing', 'shuffled_routing',
             'cell_shuffled_routing', 'uniform_routing', 'route_no_ctx', 'route_no_cell', 'broken_compress']
VARIANTS = ['no_mem', 'no_comp']
NOTES = {
    'full': 'H2 full 128 model, 2500 steps from scratch (seed 20261219, GPU0). Main result.',
    'no_mem': 'Trained variant (2500 steps): no retrieval/canvas/evidence; text-conditioned execution+decoder only.',
    'no_comp': 'Trained variant (2500 steps): raw context (4096-d) instead of 256-d compressed z; no compress MLP.',
    'no_exec': 'Inference intervention on full: T=0, decode X0 directly (hypercube execution skipped).',
    'no_memory': 'Inference intervention on full: default canvas + zero retrieval evidence, ctx recomputed.',
    'no_pair': 'Inference intervention on full: pair heads ignored (all queries -> obj0, never bg).',
    'shuffled_pair': 'Inference intervention on full: pairing assignments cyclically shifted by 1 query.',
    'fixed_pair': 'Inference intervention on full: positional pairing rule (shapes/colors in order, never bg).',
    'random_retrieval': 'Inference intervention on full: retrieved slot indices replaced by seeded random slots, weights kept.',
    'permute_memory': 'Inference intervention on full: learned content payload permuted across fixed address rows (address rows NOT permuted). Expected to DROP (H2 fix of H1 flaw #1).',
    'sparse': 'Inference intervention on full: effective routing top-2 dims per cell/step renormalized (dense routing, so expected to differ/drop; H2 fix of H1 flaw #2).',
    'random_routing': 'Inference intervention on full: seeded random exponential q/r over allowed dims per cell/step + random cell-pairing permutation per step.',
    'fixed_routing': 'Inference intervention on full: content-independent staggered one-hot q/r schedule over allowed dims (varies by cell and step, not content).',
    'shuffled_routing': 'Inference intervention on full: per-cell q/r routing weights of each prompt replaced by those of another prompt (cyclic shift in batch of 150); prompt-level content-conditioning control.',
    'cell_shuffled_routing': 'Inference intervention on full: per-cell q/r routing weights permuted across cells within each prompt (same prompt, wrong cell); cell-conditioning control.',
    'uniform_routing': 'Inference intervention on full: q/r uniform over allowed dims (content-independent DENSE routing control; same density/support as full).',
    'route_no_ctx': 'Inference intervention on full: context input to router zeroed (routing from cell state + coord + layout only).',
    'route_no_cell': 'Inference intervention on full: current cell state X input to router zeroed (routing from ctx + coord + layout only).',
    'broken_compress': 'Inference intervention on full: compressed ctx set to zero.',
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def main():
    ck_info = {}
    for k, p in CKPTS.items():
        if p.exists():
            ck_info[k] = {'path': str(p.relative_to(ROOT)), 'sha256': sha256(p), 'bytes': p.stat().st_size}
        else:
            ck_info[k] = {'path': str(p.relative_to(ROOT)), 'sha256': None, 'bytes': None, 'status': 'UNRUN/missing'}
    variants = {}
    tags = ['full'] + [v for v in VARIANTS if (OUT / 'preds' / f'h2_image_{v}').exists()] + ABLATIONS
    for tag in tags:
        d = OUT / 'preds' / ('h2_image' if tag == 'full' else f'h2_image_{tag}')
        mirror = ROOT / 'results' / 'eval' / 'preds' / d.name
        n = len(list(d.glob('*_zh.png'))) if d.exists() else 0
        ck_key = tag if tag in VARIANTS else 'full'
        ck = ck_info[ck_key]
        cmd = ('HIP_VISIBLE_DEVICES=0 /ship-ai/rongqing/shared/pyenv-vllm/bin/python '
               '/ship-ai/Hydrogen/h2/hypercube_core/eval_h2.py --ckpt-full ' + str(CKPTS['full']) +
               ' --ckpt-no-mem ' + str(CKPTS['no_mem']) + ' --ckpt-no-comp ' + str(CKPTS['no_comp']))
        variants[tag] = {
            'dir': str(d.relative_to(ROOT)), 'eval_mirror': str(mirror.relative_to(ROOT)),
            'ckpt': ck['path'], 'ckpt_sha256': ck['sha256'], 'n_images': n, 'size': 128,
            'subset': '150 zh even scenes: t0000,t0002,...,t0298 (zh prompt from h1_ref/data/scenes_test.jsonl)',
            'cmd_to_regenerate': cmd, 'notes': NOTES.get(tag, ''),
        }
    manifest = {
        'model': 'H2-MemHyper 128 (hypercube-agent)',
        'code_dir': 'hypercube_core/',
        'license': 'AGPL-3.0-or-later (new code); H1 reference data read-only from h1_ref/',
        'end_side': 'No PyTorch/Python on end-side; these are research preds/checkpoints (dev host only).',
        'targets': 'h1_ref/data/images128/test/<scene>.png',
        'exports_extra': {
            'h2_full_300zh': 'results/hypercube/preds/h2_full_300zh (300 zh images)',
            'h2_full_600all': 'results/hypercube/preds/h2_full_600all (600 images zh+en)',
        },
        'checkpoints': ck_info,
        'variants': variants,
        'audit_tables': {
            'metrics_summary': 'results/hypercube/tables/metrics_summary.csv',
            'metrics_per_image': 'results/hypercube/tables/metrics_per_image.csv',
            'metrics_by_layout': 'results/hypercube/tables/metrics_by_layout.csv',
            'ablation_vs_full': 'results/hypercube/tables/ablation_vs_full.csv',
            'sparse_vs_full': 'results/hypercube/tables/sparse_vs_full.csv',
            'routing_summary': 'results/hypercube/tables/routing_summary.csv',
            'routing_top1': 'results/hypercube/tables/routing_top1.csv',
            'routing_per_sample': 'results/hypercube/tables/routing_per_sample.csv',
            'memory_retrieval': 'results/hypercube/tables/memory_retrieval.csv',
            'h2_vs_h1_150zh': 'results/hypercube/tables/h2_vs_h1_150zh.csv',
            'permutation_mapping': 'results/hypercube/tables/permutation_mapping.csv',
            'permutation_info': 'results/hypercube/permutation_info.json',
        },
        'audits': {
            'metrics_150zh': {r['tag']: {'psnr': r['psnr_mean'], 'ssim': r['ssim_mean'], 'n': r['n']}
                              for r in read_csv(OUT / 'tables' / 'metrics_summary.csv') if r['subset'] == '150_even_zh'},
            'metrics_300zh_600all_full': {r['subset'] + ':' + r['tag']: {'psnr': r['psnr_mean'], 'ssim': r['ssim_mean'], 'n': r['n']}
                                          for r in read_csv(OUT / 'tables' / 'metrics_summary.csv') if r['subset'] in ('300_zh', '600_all')},
            'routing_full_150zh': [r for r in read_csv(OUT / 'tables' / 'routing_summary.csv')
                                   if r['tag'] == 'full' and r['subset'] == '150_even_zh'],
            'memory_retrieval_150zh': [r for r in read_csv(OUT / 'tables' / 'memory_retrieval.csv')
                                       if r['subset'] == '150_even_zh'],
            'ablation_vs_full': read_csv(OUT / 'tables' / 'ablation_vs_full.csv'),
            'h2_vs_h1_summary': read_csv(OUT / 'tables' / 'h2_vs_h1_summary.csv'),
            'h1_baseline_note': 'H1-128 full preds copied read-only to results/hypercube/baseline_h1/even150_zh/ and all600/ for paired PSNR/SSIM; LPIPS/CLIP by eval-agent (UNRUN here).',
        },
        'archive_r1': 'r1 run (hard top-1 load-balance had zero gradient -> routing not cell-conditioned) is preserved in runs_contaminated/ and models/hypercube/h2_128_full_r1_*.pt; r1 preds were overwritten by r2 eval. r1 numbers are reported in README for comparison.',
        'honest_unrun': ['LPIPS/CLIP on H2 preds: done by eval-agent on eval host (UNRUN in hypercube results)',
                         'Tiny SR / 256 res for H2: UNRUN/optional', 'Human blind review: UNRUN'],
    }
    with open(OUT / 'preds_manifest.json', 'w') as f:
        json.dump(manifest, f, indent=2)
    print('[manifest] wrote', OUT / 'preds_manifest.json', 'tags:', len(variants))


if __name__ == '__main__':
    main()
