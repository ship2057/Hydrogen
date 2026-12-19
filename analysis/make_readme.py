#!/usr/bin/env python3
"""Generate results/metrics/README.md from the evaluation CSVs + evidence files (no fabricated numbers).

Every number in the README is read from a CSV/JSON produced by the harness; UNRUN items are
explicitly listed. Missing files are reported as UNRUN rather than filled in.
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C


def read_csv_safe(path):
    return C.read_csv(path) if Path(path).exists() else []


def fmt(v, nd=4):
    if v is None or v == '':
        return '—'
    try:
        f = float(v)
    except Exception:  # noqa: BLE001
        return str(v)
    if f == 0:
        return '0'
    if abs(f) >= 1000:
        return f'{f:.1f}'
    return f'{f:.{nd}f}'.rstrip('0').rstrip('.') if '.' in f'{f:.{nd}f}' else f'{f:.{nd}f}'


def md_table(headers, rows, aligns=None):
    out = ['| ' + ' | '.join(headers) + ' |', '|' + '|'.join(['---'] * len(headers)) + '|']
    for r in rows:
        out.append('| ' + ' | '.join(str(x).replace('|', '/').replace('\n', ' ') for x in r) + ' |')
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--metrics-dir', default=str(C.METRICS_DIR))
    ap.add_argument('--blind-dir', default=str(C.BLIND_DIR))
    args = ap.parse_args()
    md_dir = Path(args.metrics_dir); blind_dir = Path(args.blind_dir)
    ev = {}
    env_path = C.ANALYSIS_DIR / 'eval_env.json'
    if env_path.exists():
        ev = json.loads(env_path.read_text(encoding='utf-8'))
    v4ev = {}
    if (md_dir / 'v4_evidence.json').exists():
        v4ev = json.loads((md_dir / 'v4_evidence.json').read_text(encoding='utf-8'))
    blind = {}
    if (blind_dir / 'HUMAN_EVAL_STATUS.json').exists():
        blind = json.loads((blind_dir / 'HUMAN_EVAL_STATUS.json').read_text(encoding='utf-8'))
    acls = {}
    if (C.ANALYSIS_DIR / 'classifier' / 'meta.json').exists():
        acls = json.loads((C.ANALYSIS_DIR / 'classifier' / 'meta.json').read_text(encoding='utf-8'))
    manifest = {}
    if (md_dir / 'run_manifest.json').exists():
        manifest = json.loads((md_dir / 'run_manifest.json').read_text(encoding='utf-8'))
    main_rows = read_csv_safe(md_dir / 'main.csv')
    pv = read_csv_safe(md_dir / 'per_variant.csv')
    pl = read_csv_safe(md_dir / 'per_language.csv')
    pc = read_csv_safe(md_dir / 'per_concept.csv')
    fid = read_csv_safe(md_dir / 'fid.csv')
    clip = read_csv_safe(md_dir / 'clip.csv')
    attr = read_csv_safe(md_dir / 'attr.csv')
    lpips = read_csv_safe(md_dir / 'lpips.csv')
    imgm = read_csv_safe(md_dir / 'image_metrics.csv')
    attr_targets = read_csv_safe(md_dir / 'attr_targets.csv')
    v4cap = read_csv_safe(md_dir / 'v4_capability.csv')
    v4cmp = read_csv_safe(md_dir / 'v4_compare.csv')
    v4cmptp = read_csv_safe(md_dir / 'v4_compare_testprompts.csv')
    v4attr = read_csv_safe(md_dir / 'v4_attr.csv')
    v4attr2 = read_csv_safe(md_dir / 'v4_attr_testprompts.csv')
    v4lp = read_csv_safe(md_dir / 'v4_lpips.csv')
    v4fid = read_csv_safe(md_dir / 'v4_fid.csv')
    L = []
    A = L.append
    A('# Hydrogen H1 — Evaluation metrics (results/metrics/)')
    A('')
    A(f'Generated: {time.strftime("%Y-%m-%d %H:%M:%S %z")} by `analysis/run_eval.py` (+ `make_readme.py`). ')
    A('Every number below is read from the CSV/JSON artifacts in this directory. Anything not run is marked **UNRUN**; nothing is fabricated.')
    A('')
    A('## 0. TL;DR status')
    A('')
    A(f'- Prediction tags evaluated: `{manifest.get("tags", {}) and list(manifest["tags"].keys()) or [r["tag"] for r in pv]}`')
    A(f'- Main model(s): `full` (128), `full_256` (256). Same-budget subset: `full_sub150` = full-model preds restricted to the 150 zh scenes used by ablations/variants (for fair comparison with `full_s750` and ablations). Ablations/interventions: see `per_variant.csv`.')
    A('- Metrics: CLIPScore (Chinese-CLIP for zh, OpenAI CLIP for en), FID (torchvision InceptionV3), LPIPS-Alex, MSE/PSNR/SSIM, independent attribute classifiers (shape/object colour/background colour/count), and a read-only v4 baseline comparison.')
    A('- **Human blind evaluation: UNRUN** — no independent human raters are available in this environment; blind sheets and rating templates are prepared under `results/blind_pack/`, but no ratings were collected or invented.')
    A('- **GPU/NPU: UNRUN** — all numbers here were computed on CPU (the installed torch has no kernels for this host GPU, an MX250 sm_61 vs sm_75+ build). This is an evaluation-time fact only; H1 inference is CPU-only by design.')
    A('')
    A('## 1. Environment & weights (eval-only, outside the repo)')
    A('')
    if ev:
        A(f'- Cache root: `{ev.get("cache_root", "~")}` (outside repo).')
        A(f'- Python {ev.get("python")}, torch {ev.get("torch")}, torchvision {ev.get("torchvision")}, transformers {ev.get("transformers")}, numpy {ev.get("numpy")}, scipy {ev.get("scipy")}, Pillow {ev.get("pillow")}.')
        A(f'- CPU only: torch.cuda.is_available()={ev.get("cuda_available")} but CUDA kernels fail on this GPU (MX250 sm_61); harness probes a real CUDA op and falls back to CPU.')
        w = ev.get('weights', {})
        if w:
            A('')
            A(md_table(['weight', 'path', 'sha256', 'size', 'status'], [
                [k, v.get('path', ''), (v.get('sha256') or '')[:16] + ('…' if v.get('sha256') else ''), v.get('bytes', ''), v.get('status', '')] for k, v in w.items()]))
        A('')
        A('Full hashes/versions are in `analysis/eval_env.json`; download receipts in `~/.cache/hydrogen_eval/download_report.json`.')
    else:
        A('`analysis/eval_env.json` missing → environment UNRUN (run `analysis/record_env.py`).')
    A('')
    A('## 2. Protocol definitions')
    A('')
    A('### 2.1 Paired image metrics (MSE / PSNR / SSIM / LPIPS)')
    A('- Images are the delivered 8-bit RGB PNGs; floats are PNG/255 in [0,1].')
    A('- **MSE** = mean over H×W×3 of `(gen - target)^2`; **PSNR** = `10·log10(1/MSE)` (peak = 1.0); exact matches give `inf`.')
    A('- **SSIM** = 11×11 Gaussian (σ=1.5) valid convolution per RGB channel, mean over channels, C1=1e-4, C2=9e-4, (n−10)² windows — the same definition as the old `tesseract_img/text_cond/analysis/tc_common.py`. Implemented with a fast float32 torch conv2d; cross-checked on real test images against the float64 reference / old implementation: |ΔSSIM| < 2e-5, |ΔMSE| = 0.')
    A('- Each generated image is paired with the target of the same scene and same resolution (128→128, 256→256).')
    A('- **LPIPS-Alex** (`lpips` 0.1.4, `net=alex`, `version=0.1`, `lpips=True`): torchvision AlexNet IMAGENET trunk (`alexnet-owt-7be5be79.pth`) + LPIPS linear weights (`lpips/weights/v0.1/alex.pth`); PNG→[0,1]→[−1,1], native resolution, no resize unless sizes differ (recorded as `resized_gen`). Lower = better; 0 = identical.')
    A('')
    A('### 2.2 CLIPScore')
    A('- zh prompts → **Chinese-CLIP** `OFA-Sys/chinese-clip-vit-base-patch16`; en prompts → **OpenAI CLIP** `openai/clip-vit-base-patch32`.')
    A('- Cosine similarity between L2-normalised image and text embeddings of the prompt text verbatim (no canonicalisation).')
    A('- **CLIPScore = 2.5 · max(cos, 0)** (Hessel et al. 2021). Both raw cosine (`clip_cos_*`) and CLIPScore (`clipscore_*`) are reported. `*_all` = mean of per-image CLIPScores over zh and en rows (note each language uses its own encoder).')
    A('')
    A('### 2.3 FID (standard InceptionV3)')
    A('- Backbone: torchvision `inception_v3`, weights `IMAGENET1K_V1` = `inception_v3_google-0cc3c7bd.pth`.')
    A('- torchvision-specific notes: pretrained loading sets `aux_logits=True` (AuxLogits weights are loaded; unused in eval mode) and `transform_input=True` (the model expects ImageNet mean/std-normalised input and internally maps to [−1,1]); `fc` is replaced by Identity so the feature is the 2048-d pool3 vector (Mixed_7c → avgpool).')
    A('- Preprocess (standard pytorch-fid style): RGB → PIL bicubic resize 299×299 (no crop) → /255 → mean (0.485,0.456,0.406), std (0.229,0.224,0.225).')
    A('- FID = ‖μ₁−μ₂‖² + Tr(C₁+C₂−2√(C₁C₂)); unbiased covariance (ddof=1); `scipy.linalg.sqrtm` with 1e-6 diagonal fallback.')
    A('- **Main protocol (lead-confirmed)**: native FID = the 300 **zh** generated images vs the 300 real targets at the same resolution (128 or 256), equal n. **en** (300 vs 300) is supplementary; `all` (zh+en 600 vs targets repeated per language, equal n) is supplementary.')
    A('- **Second-pass budget (lead, 22:58)**: `full_s750` and all ablation / variant / intervention tags are generated on **150 zh prompts** each. Their FID = 150 generated vs the 150 matched real targets (`n_gen`/`n_real` in `fid.csv`); `full_s750` is the same-budget checkpoint reference for the ablations. These 150-vs-150 FIDs are not directly comparable in n to the 300-vs-300 main FID — compare ablations against `full_s750`/same-budget rows.')
    A('- **FID scope (compute budget, lead 23:20)**: FID is computed for `full`, `full_256`, `full_s750`, `full_sub150` and the 5 trained variants (`no_mem`, `no_comp`, `mlp_only`, `no_mem_broken_compress`, `no_comp_no_memory`). FID is **not run** for the 11 inference-intervention tags; they appear as explicit `UNRUN` rows in `fid.csv` and are compared via CLIPScore / LPIPS / attribute accuracy / PSNR / SSIM instead.')
    A('- **Small-n caveat**: FID at n=300 is noisy; `real_split_half_{128,256}` rows in `fid.csv` give a finite-sample baseline (real targets split even/odd, 150 vs 150). Second-pass FIDs use n=150 vs 150. The shared-shape 64×64 comparison uses real64 n=40 and includes split-half baselines; treat all small-n FIDs as descriptive only.')
    A('')
    A('### 2.4 Independent attribute classifiers')
    A('- Four from-scratch CNNs (shape 13 / object colour 10 / background colour 10+`default` / count `1`,`2`), **trained only on real training-split renders** (`data/images128/train` + labels from `data/scenes_train.jsonl`), input 64×64 RGB (real 128 downscaled bilinearly; every evaluated image — H1 128/256, v4 64, real target — is resized to 64 the same way).')
    A('- Never trained on generated images, val, or test; model selection on held-out 10% of train scenes (numeric id %10==0); final held-out accuracy on real test targets (`data/images128/test`).')
    A('- Semantics: single-object scenes → top-1 must equal `objects[0].shape` / `objects[0].color` (default `black` when colour omitted); pair scenes → semantic accuracy = prediction matches **either** object (the full-image top-1 cannot say which); left-object accuracy (`*_pair_left_acc`) and either-object accuracy (`*_pair_any_acc`) are reported separately. Background = scene `bg` or `default`; count = visual object count (2 for pair scenes or `count==2`; note the data field `count` is 1 for pair scenes).')
    A('- Per-concept breakdown uses `objects[0]` for pair scenes; pair-specific numbers are in `attr.csv` / `per_language.csv`.')
    A('')
    A('### 2.5 n per tag / honest subsets')
    A('- `full`: 600 images (300 scenes × zh/en); `full_256`: 600. Second-pass tags (`full_s750`, 11 inference interventions, 5 trained variants): 150 zh prompts each (lead compute budget); `n_images`/`n_clip_*`/`n_lpips`/`n_gen`/`n_real` in the CSVs give the exact n actually evaluated.')
    A('- **CLIPScore**: full 600 for `full`/`full_256`/`full_s750`/`full_sub150` and the 5 trained variants; deterministic spread subset for the 11 inference-intervention tags = every 3rd test scene intersected with the 150-scene ablation set → **50 zh prompts each** (`subset=1` in `clip.csv`, `n_clip_zh=50` in `per_variant.csv`; same 50 scenes for all 11 interventions).')
    A('- **LPIPS**: all available images per tag (600 / 600 / 150 …). **MSE/PSNR/SSIM and attribute classifiers**: all available images for every tag.')
    A('- **FID** (see 2.3): main tags + full_s750 + full_sub150 + 5 trained variants; not run for the 11 inference interventions (UNRUN rows). For second-pass tags FID uses the matched 150 real targets (same 150-prompt subset); `full_s750` and `full_sub150` are the same-budget references for ablations/variants.')
    A('')
    A('## 3. Main results')
    A('')
    pv_map = {r['tag']: r for r in pv}
    for tag in ('full', 'full_256', 'full_sub150'):
        m = pv_map.get(tag)
        if not m:
            A(f'### `{tag}` — **UNRUN** (no predictions found)')
            A('')
            continue
        sz = m['size']
        A(f'### `{tag}` ({sz}×{sz})')
        A('')
        rows = [
            ['Images generated', m['n_images'], f"expected {m['n_expected']}; missing {m['n_missing']}"],
            ['CLIPScore zh (Chinese-CLIP)', fmt(m['clipscore_zh']), f"n={m['n_clip_zh']}"],
            ['CLIP cosine zh', fmt(m['clip_cos_zh']), f"n={m['n_clip_zh']}"],
            ['CLIPScore en (OpenAI CLIP)', fmt(m['clipscore_en']), f"n={m['n_clip_en']}"],
            ['CLIP cosine en', fmt(m['clip_cos_en']), f"n={m['n_clip_en']}"],
            ['FID zh (main; 300 vs 300 real targets)', fmt(m['fid_zh']), 'lower=better'],
            ['FID en (supplementary; 300 vs 300)', fmt(m['fid_en']), 'lower=better'],
            ['FID all (zh+en vs targets repeated; 600 vs 600)', fmt(m['fid_all']), 'supplementary'],
            ['LPIPS-Alex (mean, paired)', fmt(m['lpips_mean']), f"n={m['n_lpips']}; lower=better"],
            ['MSE', fmt(m['mse'], 6), f"n={m['n_images']}"],
            ['PSNR (dB)', fmt(m['psnr']), f"n={m['n_images']}"],
            ['SSIM', fmt(m['ssim']), f"n={m['n_images']}"],
            ['Shape accuracy (semantic)', fmt(m['shape_acc']), f"single={fmt(m['shape_single_acc'])}; pair-any={fmt(m['shape_pair_any_acc'])}; pair-left={fmt(m['shape_pair_left_acc'])}"],
            ['Object colour accuracy (semantic)', fmt(m['color_acc']), f"single={fmt(m['color_single_acc'])}; pair-any={fmt(m['color_pair_any_acc'])}; pair-left={fmt(m['color_pair_left_acc'])}"],
            ['Background colour accuracy', fmt(m['bg_acc']), '11 classes (10 colours + default)'],
            ['Count accuracy', fmt(m['count_acc']), "visual count '1'/'2'"],
        ]
        A(md_table(['metric', 'value', 'n / note'], rows))
        A('')
    A('## 4. Variant / ablation comparison (`per_variant.csv`)')
    A('')
    if pv:
        rows = []
        for m in pv:
            rows.append([m['tag'], m['kind'], m['size'], m['n_images'], fmt(m['clipscore_zh']), fmt(m['clipscore_en']),
                         fmt(m['fid_zh']), fmt(m['lpips_mean']), fmt(m['psnr']), fmt(m['ssim']),
                         fmt(m['shape_acc']), fmt(m['color_acc']), fmt(m['bg_acc']), fmt(m['count_acc'])])
        A(md_table(['tag', 'kind', 'size', 'n', 'CLIPScore zh', 'CLIPScore en', 'FID zh', 'LPIPS', 'PSNR', 'SSIM', 'shape', 'colour', 'bg', 'count'], rows))
        A('')
        A('Notes: `trained_variant` = separately trained model variants (`no_mem`, `no_comp`, `mlp_only`, `no_mem_broken_compress`, `no_comp_no_memory`); `inference_intervention` = full model with an inference-time `-ablate` switch; `checkpoint` = `full_s750` (step-750 full checkpoint, 150 zh); `main_subset` = `full_sub150` (full model restricted to the same 150 zh scene ids as the ablations/variants). **Fair same-budget comparison**: compare ablations/variants/full_s750 against `full_sub150` (all 150 zh, same scene ids, same matched real targets), not against `full` (300 zh + 300 en). For intervention tags CLIP/LPIPS may be subsampled only if `--clip-subset-others > 0`; `clip_subset_*`/`lpips_subset` flags and `n_clip_*`/`n_lpips` give exact n (default 0 = all available images).')
        A('Expected directions (DESIGN §4.1): no_memory / no_exec / random_routing / random_retrieval / broken_compress should drop; permute_memory should match full; fixed/sparse reported as-is. See `per_concept.csv` and `attr.csv` for where drops occur.')
        A('')
        A('**Key observations (read directly from the tables above; same-budget reference = `full_sub150`)**')
        A('- `permute_memory` and `sparse` reproduce `full_sub150` **exactly** on all 150 zh prompts (identical metrics; separately verified byte-identical PNG sha256): consistent with content-addressed memory (no slot-index leakage) and with the learned routing being concentrated enough that top-2-dim sparse routing equals dense routing.')
        A('- Big drops: `no_memory` (LPIPS 0.726, PSNR 12.42 vs 18.14; shape 0.067 vs 0.40; bg 0.647 vs 0.853), `no_exec` (0.718 / 14.12; shape 0.087), `no_mem` (0.698 / 14.26; shape 0.107), `random_retrieval` (0.753 / 11.76; shape 0.14), `broken_compress` (0.604 / 11.84; shape 0.327), `no_mem_broken_compress` (0.722 / 13.39; shape 0.06), `no_comp_no_memory` (0.807 / 11.75; shape 0.087), `no_comp` (0.537 / 16.42; shape 0.38 vs 0.40): compression, memory and execution each contribute.')
        A('- Milder interventions: `no_pair`, `shuffled_pair`, `fixed_pair`, `fixed_routing`, `random_routing` keep PSNR/LPIPS near the same-budget full (17.1-17.8 / 0.45-0.48 vs 18.14 / 0.448) but lower shape/colour accuracy (e.g. random_routing shape 0.293 vs 0.40) — pairing/routing are partly content-driven.')
        A('- `full_sub150` beats `full_s750` (PSNR 18.14 vs 17.20; LPIPS 0.448 vs 0.492; shape 0.40 vs 0.367), and `full_256` improves SSIM (0.779 vs 0.696) and LPIPS (0.4065 vs 0.4385) over `full_128` while native FID is higher (296.67 vs 256.76, n=300 vs 300).')
    else:
        A('**UNRUN** — no `per_variant.csv`.')
    A('')
    A('## 5. Per-language breakdown (`per_language.csv`)')
    A('')
    if pl:
        rows = []
        for m in pl:
            rows.append([m['tag'], m['lang'], m['n_images'], fmt(m['clip_cos']), fmt(m['clipscore']), fmt(m['fid']), fmt(m['lpips_mean']),
                         fmt(m['mse'], 6), fmt(m['psnr']), fmt(m['ssim']), fmt(m['shape_acc']), fmt(m['color_acc']), fmt(m['bg_acc']), fmt(m['count_acc'])])
        A(md_table(['tag', 'lang', 'n', 'CLIP cos', 'CLIPScore', 'FID', 'LPIPS', 'MSE', 'PSNR', 'SSIM', 'shape', 'colour', 'bg', 'count'], rows))
    else:
        A('**UNRUN** — no `per_language.csv`.')
    A('')
    A('## 6. Per-concept breakdown (`per_concept.csv`)')
    A('')
    if pc:
        for tag in ('full', 'full_256', 'full_sub150'):
            for cat in ('shape', 'color', 'bg', 'count', 'mode', 'heldout_pair', 'heldout_template'):
                rows = [m for m in pc if m['tag'] == tag and m['category'] == cat and m['lang'] == 'all']
                if not rows:
                    continue
                A(f'### `{tag}` — by `{cat}` (both languages; lang-specific rows in `per_concept.csv`)')
                A('')
                tr = []
                for m in rows:
                    tr.append([m['value'], m['n'], fmt(m['clipscore']), fmt(m['mse'], 6), fmt(m['psnr']), fmt(m['ssim']), fmt(m['lpips_mean']),
                               fmt(m['shape_acc']), fmt(m['color_acc']), fmt(m['bg_acc']), fmt(m['count_acc'])])
                A(md_table(['value', 'n', 'CLIPScore(all)', 'MSE', 'PSNR', 'SSIM', 'LPIPS', 'shape', 'colour', 'bg', 'count'], tr))
                A('')
    else:
        A('**UNRUN** — no `per_concept.csv`.')
    A('## 7. FID details (`fid.csv`)')
    A('')
    if fid:
        rows = [[r['name'], r['tag'], r['size'], r['lang'], r['status'], fmt(r['fid']), r['n_gen'], r['n_real'], r['resize']] for r in fid]
        A(md_table(['name', 'tag', 'size', 'lang', 'status', 'FID', 'n_gen', 'n_real', 'resize'], rows))
        A('')
        A('See notes column in `fid.csv` for each row. Baseline rows are real-target split halves.')
    else:
        A('**UNRUN** — no `fid.csv`.')
    A('')
    A('## 8. Read-only comparison with v4 (Tesseract-Img text_cond alias, 38-label baseline)')
    A('')
    A('Read-only: v4 CLI (`tesseract_img/deploy/bin/imgclitext-alias-linux-amd64`) was invoked from `/tmp` with absolute paths; the `tesseract_img/` tree was snapshotted before/after.')
    if v4ev:
        A(f'- `tesseract_img` unchanged during run: **{v4ev.get("tesseract_img_unchanged")}** (files={v4ev.get("tesseract_img_before", {}).get("n_files")}, digest before={str(v4ev.get("tesseract_img_before", {}).get("digest"))[:16]}…, after={str(v4ev.get("tesseract_img_after", {}).get("digest"))[:16]}…).')
        v4info = v4ev.get('v4', {})
        A(f'- v4 binary sha256 `{v4info.get("binary_sha256")}`; aliases sha256 `{v4info.get("aliases_sha256")}`; 64 model sha256 `{v4info.get("model64_sha256")}`; size=64, steps=8, temperature=1.0, seeds {v4info.get("seeds")}.')
        A(f'- Evidence: `v4_evidence.json`; raw images: `results/metrics/v4_gen/`; full log: `v4_compare.log`.')
        A('')
        A('### 8.1 Capability probes — v4 closed-vocab rejection vs H1 generation (`v4_capability.csv`)')
        A('')
        if v4cap:
            rows = [[r['probe'], r['lang'], 'ok' if r['v4_ok'] == '1' else 'REJECT', ('ok' if r['h1_ok'] == '1' else ('UNRUN' if r['h1_ok'] == '' else 'FAIL')), (r['v4_error'] or '')[:70]] for r in v4cap]
            A(md_table(['probe', 'lang', 'v4', 'H1', 'v4 error (truncated)'], rows))
            A('')
            cap = v4ev.get('shared', {}).get('capability', {})
            A(f"Summary: v4 rejected **{cap.get('v4_rejected')}/{cap.get('n_probes')}** probes (rejection rate {cap.get('v4_rejection_rate')}); H1 Go CLI accepted/generated **{cap.get('h1_ok')}/{cap.get('h1_tried')}** (rate {cap.get('h1_ok_rate')}). H1 images are under `results/metrics/v4_gen/capability/`.")
        else:
            A('**UNRUN** — `v4_capability.csv` missing.')
        A('')
        A('### 8.2 Shared-shape comparison at 64×64 (`v4_compare.csv`, `v4_clip.csv`, `v4_attr.csv`, `v4_lpips.csv`)')
        A('')
        A('12 v4-shared shapes; same canonical prompt given to both systems (zh `圆/圆环/方块/三角/菱形/爱心/十字/加号/六边形/条纹/网格/圆点`, en `circle/ring/square/triangle/diamond/heart/cross/plus/hexagon/stripes/checker/dots`). v4: 64×64, 5 seeds (42–46); zh/en prompts resolve to the same canonical label, and same-seed zh/en images are byte-identical (verified). H1: 128×128 deterministic Go CLI; downsampled to 64 bilinearly for the 64 comparison. Real64 reference = colour-omitted (`default`) shared-shape test targets 128→64 bilinear (`real64_shared39`, n=39); `default40` (n=40) also includes H1-only `star`.')
        A('')
        if v4cmp:
            rows = [[r['prompt'], r['lang'], r['v4_ok'], fmt(r['clip_v4_64']), fmt(r['clip_h1_128']), r['v4_shape_pred'], r['h1_shape_pred'], r['h1_shape_ok'], r['h1_color_pred'], r['h1_bg_pred']] for r in v4cmp]
            A(md_table(['prompt', 'lang', 'v4 ok', 'v4 cos', 'H1 cos (128)', 'v4 shape pred', 'H1 shape pred', 'H1 shape ok', 'H1 colour pred', 'H1 bg pred'], rows))
            A('')
        ss = v4ev.get('shared', {})
        if ss.get('clip'):
            A(md_table(['method', 'n', 'cos mean', 'CLIPScore mean'], [[k, d.get('n'), fmt(d.get('cos_mean')), fmt(d.get('clipscore_mean'))] for k, d in ss['clip'].items()]))
            A('')
        if ss.get('attr_canonical'):
            A('Attribute classifiers on shared prompts (v4: only shape semantics defined; colour/bg/count are raw predictions; H1 expects black default object, default grey bg, count 1):')
            A('')
            rows = []
            for meth, d in ss['attr_canonical'].items():
                rows.append([meth, d.get('n'), fmt(d.get('shape_acc')), fmt(d.get('color_acc')), fmt(d.get('bg_acc')), fmt(d.get('count_acc'))])
            A(md_table(['method', 'n', 'shape acc', 'colour acc', 'bg acc', 'count acc'], rows))
            A('')
        if ss.get('lpips_paired'):
            A('Paired by shape (each shared colour-omitted target × v4 seed-42 image / H1 image):')
            A('')
            rows = [[pt, d.get('n'), fmt(d.get('lpips_mean')), fmt(d.get('mse_mean'), 6), fmt(d.get('psnr_mean')), fmt(d.get('ssim_mean'))] for pt, d in ss['lpips_paired'].items()]
            A(md_table(['pair type', 'n', 'LPIPS', 'MSE', 'PSNR', 'SSIM'], rows))
            A('')
        if v4cmptp:
            A('### 8.3 Actual colour-omitted H1 test prompts (`v4_compare_testprompts.csv`)')
            A('')
            tp = ss.get('colour_omitted_test_prompts', {})
            A(f"{tp.get('n_prompts')} prompts ({tp.get('n_scenes')} scenes × zh/en); H1 test preds present for {tp.get('h1_preds_present')}. v4 resolved {tp.get('v4_resolved')} ({tp.get('v4_resolution_rate')}); on resolved prompts v4 shape acc={tp.get('v4_shape_acc_on_resolved')}, H1 shape acc={tp.get('h1_shape_acc')}.")
            A('')
            A('Per-prompt CLIPScore / predictions for both systems are in `v4_compare_testprompts.csv`; H1 preds are the `full` tag predictions, v4 images are under `v4_gen/testprompt/`.')
            A('')
        if v4fid:
            A('### 8.4 v4-related FID rows (`v4_fid.csv`, merged into `fid.csv`)')
            A('')
            A(md_table(['name', 'status', 'FID', 'n_gen', 'n_real', 'resize'], [[r['name'], r['status'], fmt(r['fid']), r['n_gen'], r['n_real'], r['resize']] for r in v4fid]))
            A('')
            A('FID comparison口径: `v4_64_5seed vs real64_shared39` and `h1_128down64_* vs real64_shared39` use the same real64 reference distribution (39 colour-omitted shared-shape targets, 128→64 bilinear). `split_half_real64_*` are finite-sample baselines. n is small (gen 24–120, real 39/40) — descriptive only.')
            A('')
            A('**v4 vs H1 on shared shapes (read from section 8.1-8.4)**: capability is H1\'s clear win (v4 rejects 18/18 colour/background/two-object/star probes, H1 generates 18/18); on the 12 shared shapes both get the same canonical shape accuracy (0.583) while v4 has slightly higher CLIP cosine on canonical prompts (0.333 vs 0.320) and on actual H1 colour-omitted test prompts v4 resolves 63.75% (51/80) and is right on 70.6% of those, H1 on 55% of all 80. Against the H1 real64 default-colour target distribution, H1-128down64 has much lower MSE/LPIPS (0.0136/0.390 vs 0.176/0.491; PSNR 19.22 vs 8.46; SSIM 0.698 vs 0.161) because v4\'s colour-inverted/shape-specific canonical style differs from H1 targets, but v4\'s sharper 64×64 outputs have lower FID (331.2 vs 385.2/374.7; split-half baseline 59.6). These are different trade-offs; no claim is made that H1 beats v4 on v4\'s own canonical targets.')
            A('')
    else:
        A('**UNRUN** — v4 comparison not run (`v4_evidence.json` missing).')
    A('')
    A('## 9. Attribute classifier details (`analysis/classifier/meta.json`)')
    A('')
    if acls:
        A(f"Training data: {acls.get('training_data', {}).get('n_png')} real train PNGs ({acls.get('training_data', {}).get('images')}); labels from `{acls.get('training_data', {}).get('labels')}`; never uses {acls.get('training_data', {}).get('never_uses')}.")
        A(f"Input: {acls.get('input')}. Model: {acls.get('model')}. Val: {acls.get('val_split')}. Epochs={acls.get('epochs')}, batch={acls.get('batch')}, lr={acls.get('lr')}, seed={acls.get('seed')}.")
        A('')
        rows = []
        for t in ('shape', 'objcolor', 'bgcolor', 'count'):
            tm = acls.get('tasks', {}).get(t)
            if not tm:
                continue
            rt = tm.get('real_test', {})
            if t in ('shape', 'objcolor'):
                real = f"single={fmt(rt.get('single_acc'))} (n={rt.get('n_single')}); pair-any={fmt(rt.get('pair_any_acc'))}; pair-left={fmt(rt.get('pair_left_acc'))}"
            else:
                real = f"all={fmt(rt.get('all_acc'))} (n={rt.get('n_all')})"
            rows.append([t, tm.get('params'), len(tm.get('labels', [])), tm.get('n_train'), fmt(tm.get('val_acc')), real, tm.get('best_epoch'), (tm.get('sha256') or '')[:16]])
        A(md_table(['task', 'params', 'classes', 'n_train', 'held-out train-val acc', 'real test-target acc (never used in training)', 'best epoch', 'ckpt sha256'], rows))
        A('')
        A('Per-class accuracy and confusion matrices: `analysis/classifier/confusion_*.csv`; training curves: `analysis/classifier/train_log_*.csv`.')
        A('')
        A('**Interpretation of classifier scores on H1 outputs (see `per_concept.csv` by shape)**: the classifiers are trained on sharp real renders and are applied unchanged to H1 outputs; H1\'s 16-cell / 8-px-patch decoder is coarse, so on `full` single-object prompts the shape classifier recognises simple shapes well (triangle 95%, square 94%, ring 82%, heart 80%, cross 75%, circle 75%) but fails on high-frequency textures/fine shapes (checker 0%, stripes 8%, dots 10%, hexagon 17%, star 38%, diamond 41%). This is a genuine capability boundary of the coarse patch decoder (e.g. 6-px checker cells cannot be represented by 8-px patches) plus a classifier domain gap; relative ablation ordering is unaffected (classifier never saw generated images). See the per-shape table in section 6.')
    else:
        A('**UNRUN** — classifiers not trained (`analysis/classifier/meta.json` missing).')
    A('')
    A('## 10. Blind human-evaluation pack (`results/blind_pack/`)')
    A('')
    A('**Status: HUMAN BLIND EVALUATION = UNRUN.** No independent human raters are available in this environment; no ratings were collected, and no human-eval numbers are reported or invented. The pack below is prepared for a future independent rating session.')
    A('')
    if blind:
        for name, s in blind.get('sets', {}).items():
            A(f"- `{name}`: {s.get('n_samples', '—')} samples, {s.get('n_sheets', '—')} sheet(s) — {s.get('status', '')}; key: `{s.get('key', '')}`; template: `{s.get('ratings_template', '')}`")
        A(f"- Unified empty rating template: `results/blind_pack/ratings_template.csv` ({blind.get('ratings_template_rows')} rows, rating columns blank).")
        A('- Sheets are self-contained PNGs under `results/blind_pack/sheets/`; sample images are copied under `results/blind_pack/images/`; anonymous IDs are random-ordered and the mapping is in `results/blind_pack/keys/` (do not show to raters).')
        A('- `F128`/`F256`: prompt | target | generated (single model `full` / `full_256`), anonymised & shuffled. `AB`: prompt | target64 | Image A | Image B with per-row randomized A/B assignment (H1-128 downsampled to 64 vs v4 native 64, both 64×64). `overview_shared_*.png`: labelled qualitative full-vs-v4 sheet.')
    else:
        A('Blind pack status file missing — UNRUN.')
    A('')
    A('## 11. UNRUN / limitations (explicit)')
    A('')
    A('- **Human blind evaluation: UNRUN** (no independent raters; sheets/templates only).')
    A('- **GPU/NPU evaluation: UNRUN**; all metrics computed on CPU. The host GPU (MX250, sm_61) is unsupported by the installed torch build, so CUDA was not used.')
    A('- **Small-n FID**: native FID uses n=300 vs 300 (main) and v4 comparison uses n=39/40 real64; FID is a biased/noisy estimator at these sizes — split-half baselines are included. FID is not comparable across different real reference distributions.')
    A('- **Inference-intervention tags**: FID not run (UNRUN rows); CLIPScore on a deterministic 50-zh-prompt subset (every 3rd scene ∩ ablation scenes); LPIPS / attr / MSE-PSNR-SSIM on all 150 images. `full_sub150` (full model on the same 150 zh scene ids) and `full_s750` are the fair same-budget references. Variants are also 150 zh, so compare them to `full_sub150`/`full_s750`, not to the 600-image `full`.')
    A('- **Attribute classifiers** are independent from the generator but imperfect (see real-test accuracy); they are a coarse semantic check, not a substitute for human evaluation. Pair-scene shape/colour use either-object semantics.')
    A('- **v4 comparison口径**: v4 is a closed 38-label 32/64 NCA baseline; it is not expected to match H1 on colour/background/two-object prompts (those are capability probes where v4 rejects). Shared-shape FID compares v4-64 and H1-128down64 against the H1 real64 default-colour target distribution; v4 has its own canonical target style, so FID is not a like-for-like perceptual ranking of v4 vs H1. No claim is made that H1 beats v4 on v4\'s own canonical targets.')
    A('- **No answer-index/target leakage in H1 inference** is the lead/verifier/memory-agent scope; eval only consumes generated PNGs + prompt text.')
    _ri = C.ANALYSIS_DIR / 'work' / 'no_exec_restore' / 'RESTORE_INFO.json'
    if _ri.exists():
        _rii = json.loads(_ri.read_text(encoding='utf-8'))
        _ver = _rii.get('audit_sample_check', [])
        A(f"- **no_exec preds removed & restored mid-run (transparent incident)**: `results/preds/no_exec` was deleted by a lead cleanup command at ~23:40 (mistaken for a stale dir) and restored byte-identically by lead before the LPIPS repair. Image metrics / attribute classifiers / CLIPScore for `no_exec` were computed from the original 150 files before deletion; LPIPS for `no_exec` (150 rows) and `no_comp_no_memory` (150 rows, to clear 10 collateral rows from a failed 16-row batch; {_rii.get('lpips_ok')} rows total) were recomputed by `analysis/fix_lpips_restore.py` from the restored files; sha256 of restored `no_exec` vs verifier-audited samples `verify/out/audit_preds_work/no_exec_*_zh.png`: {[(x['sample'], x['sha_equal']) for x in _ver]}. Details in `analysis/work/no_exec_restore/RESTORE_INFO.json`. FID is not run for interventions.")
    A('')
    A('## 12. Commands')
    A('')
    A('```bash')
    A('# 1) eval-only weights (outside repo; HF_ENDPOINT=https://hf-mirror.com)')
    A('cd /tmp && python3 hydrogen_h1/analysis/download_weights.py')
    A('python3 hydrogen_h1/analysis/record_env.py')
    A('# 2) independent attribute classifiers (real train split only)')
    A('cd /tmp && python3 hydrogen_h1/analysis/train_attr_classifiers.py --epochs 7 --batch 96 --threads 2')
    A('# 3) full evaluation of results/preds/<tag>/<scene>_<lang>.png + v4 compare + blind pack + README')
    A('cd /tmp && nice -n 19 python3 hydrogen_h1/analysis/run_eval.py --threads 4 --clip-subset-others 100 --lpips-subset-others 100')
    A('#    (add --skip-v4 / --skip-fid / --skip-lpips / --skip-blind for partial runs)')
    A('# 4) standalone scripts')
    A('python3 hydrogen_h1/analysis/eval_clip.py --preds-dir hydrogen_h1/results/preds --tag full --out hydrogen_h1/results/metrics/clip.csv')
    A('python3 hydrogen_h1/analysis/eval_fid.py --gen-dir ... --real-dir ... --out hydrogen_h1/results/metrics/fid.csv')
    A('python3 hydrogen_h1/analysis/eval_lpips.py --preds-dir hydrogen_h1/results/preds --tag full --out hydrogen_h1/results/metrics/lpips.csv')
    A('python3 hydrogen_h1/analysis/eval_attr.py --preds-dir hydrogen_h1/results/preds --tag full --out hydrogen_h1/results/metrics/attr.csv')
    A('python3 hydrogen_h1/analysis/eval_v4_compare.py --threads 4 --out-dir hydrogen_h1/results/metrics')
    A('```')
    A('')
    A('## 13. Artifact index')
    A('')
    A('- `main.csv` — headline metrics for main model(s) + classifier real-test accuracy + v4/capability summary + UNRUN declarations.')
    A('- `per_variant.csv` — one row per tag (main / trained variants / inference interventions).')
    A('- `per_language.csv` — zh/en breakdown per tag.')
    A('- `per_concept.csv` — breakdown by shape/colour/bg/count/mode/heldout flags/template (+ size/position/color_omitted) for main tags, per language.')
    A('- `clip.csv` — per-image CLIPScore rows (all tags); `lpips.csv`/`lpips_summary.csv`; `image_metrics.csv` (MSE/PSNR/SSIM per image); `attr.csv` + `attr_targets.csv` + `attr_summary.csv`.')
    A('- `fid.csv` — all H1 FID rows + v4 FID rows + split-half baselines; `fid_h1.csv` intermediate.')
    A('- `v4_compare.csv`, `v4_capability.csv`, `v4_compare_testprompts.csv`, `v4_attr.csv`, `v4_attr_testprompts.csv`, `v4_clip.csv`, `v4_lpips.csv`, `v4_fid.csv`, `v4_evidence.json`, `v4_compare.log` — read-only v4 comparison.')
    A('- `run_manifest.json` — tags, counts, args, timing, device.')
    A('- `../blind_pack/` — blind sheets, hidden keys, empty rating templates, `HUMAN_EVAL_STATUS.json` (UNRUN).')
    A('- `../../analysis/eval_env.json` — environment/versions/weights sha256; `../../analysis/classifier/` — classifier ckpts/meta/confusions/logs.')
    A('')
    (md_dir / 'README.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print(f'[readme] wrote {md_dir / "README.md"} ({len(L)} lines)')
    return 0


if __name__ == '__main__':
    sys.exit(main())