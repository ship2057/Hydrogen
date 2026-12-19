# Hydrogen H2 — Hypercube core (H2-MemHyper 128)

Owner: hypercube-agent. Code: `hypercube_core/` (AGPL-3.0-or-later, new code). Results: `results/hypercube/`. Checkpoints: `models/hypercube/`.
Scope respected: only `hypercube_core/**`, `results/hypercube/**`, `models/hypercube*` were written; `h1_ref/**` and H1 were only read. H1 256 untouched. No end-side artifact here (PyTorch dev reference only); tiny SR = UNRUN.

**Canonical run: `h2_128_full_r2`** (single clean run, 2500 steps from scratch, seed 20261219, GPU0). r1 (`h2_128_full_r1`) is archived (see §7) and reported for comparison only. r1 used hard top-1 load-balance terms that have zero gradient through `argmax`, so its routing was prompt/layout-level only; r2 replaced them with differentiable soft load-balance on softmax mass (plus the same entropy band), which made routing cell-conditioned. Data + targets are H1's 128 train/val/test (`h1_ref/data`); test-eval set is the same 150 zh even scenes (t0000,t0002,...,t0298) used for the H1 baseline.

## 1. Files

```
hypercube_core/
  model_h2.py        H2-MemHyper model (fixed-address memory, per-cell routing, ablations)
  train_h2.py        trainer (GPU0; checkpoints -> models/hypercube, logs -> results/hypercube/runs)
  data_h2.py         dataset helpers (read-only H1 data; 150-even-zh subset)
  eval_h2.py         PSNR/SSIM, all ablations/controls, routing+memory audits, PNG/debug export
  make_manifest.py   builds results/hypercube/preds_manifest.json
  README.md          this file
models/hypercube/
  h2_128_full_r2_best.pt / _last.pt      canonical full model (val-selected best = step 2500)
  h2_128_no_mem_r2_best.pt / _last.pt    trained no-memory variant (best=step 1750, same 2500-step budget)
  h2_128_no_comp_r2_best.pt / _last.pt   trained no-compress variant (best=step 2500, same budget)
  h2_128_full_r1_best.pt / _last.pt      r1 archive
  h2_128_no_mem_best.pt, h2_128_no_comp_best.pt   r1-code variants (not used in report)
results/hypercube/
  preds/h2_image/<scene>_zh.png          150 zh even, full (r2)       [mirrored to results/eval/preds/]
  preds/h2_image_<tag>/<scene>_zh.png    150 zh even, ablation/variant [mirrored to results/eval/preds/]
  preds/h2_full_300zh/, h2_full_600all/  full-model extras (300 zh / 600 zh+en)
  debug/<dir>/<scene>_zh.json            per-image routing/retrieval JSON (150 zh all tags; 300 zh full)
  tables/*.csv                           metrics, ablations, sparse-vs-full, routing, memory, H1 paired
  tables/permutation_mapping.csv         permutation mapping (48 slots)
  permutation_info.json                  seed/construction/new->old & old->new mappings
  preds_manifest.json                    per-variant dir/ckpt/sha256/n/cmd/notes + audit summary
  r1_archive/                            regenerated r1 preds/debug/tables (same script, r1 ckpt)
  baseline_h1/even150_zh/, all600/       read-only copy of H1-128 full preds for paired PSNR/SSIM
  runs/                                  training/eval logs+CSVs (r1, r2, variants, eval logs)
```

## 2. Design: the three H1 hard flaws and H2 fixes

**(a) Fixed-address content memory (fixes H1 flaw 1: consistent permutation was byte-identical).**
- `keys = content_keys + addr_key`, `values = content_values + addr_val`. `content_*` are learned; `addr_key` (48x64, std 0.08) and `addr_val` (48x4x8x8, std 0.25) are deterministic fixed buffers (seed 20261219), never learned, never permuted.
- Address-compensated init: `content_values = canonical_cards - addr_val`, so the effective bank at init equals the canonical shape/colour cards; training then keeps content = desired card - address.
- `permute_memory` permutes only the learned payload across fixed addresses: new slot i gets content payload of old slot `perm[i]` (SplitMix64 Fisher-Yates, seed 0x5EED1234 = 1592594996; mapping in `permutation_info.json` / `tables/permutation_mapping.csv`). Address rows stay. Because the payload is no longer paired with its address, bindings break. **`permute_memory` is intentionally no longer invariant** (this is the fix; H1's invariance was the flaw). Normal content retrieval (cosine top-2 over keys, same as H1) and `random_retrieval` are kept.

**(b) Content/cell-conditioned routing (fixes H1 flaw 2/3: one-hot prompt-independent routing, sparse==full).**
- Per-cell, per-step logits: `[ctx_proj(32), X(cell state 48), coord(8), layout_emb(8)] -> Linear(96,64) -> GELU -> Linear(64,2D)`; masked softmax over allowed dims; layout mask as H1: non-pair (layouts 0,1,2) `q,r in local_dims=[0,1,4,5]`; pair/count-two (layouts 3,4) `q in vertical=[4,5]`, `r in {0}` (keeps vertical locality / avoids horizontal object blending). Effective weights = circular convolution `eff[e]=sum_{d+s=e mod D} q_d r_s`, applied per destination cell: `agg[c]=sum_e eff[c,e]*X[c^2^e]`.
- Regularizers: entropy band `[0.55, 0.85]*ln(n_allowed)` on q, r and eff (hinge both sides; eff support is the circular sumset of allowed dims), λ_ent=0.5; differentiable soft load balance (λ=0.5 each): per-sample cell diversity (mean softmax mass over cells/steps vs uniform over allowed dims) and batch balance (mean over batch vs layout-averaged uniform target). r2 uses the soft variants; r1's hard top-1 histogram terms are kept only as diagnostics (zero gradient).
- `sparse` = top-2 effective dims per cell/step renormalized. `random_routing` = seeded random exponential q/r over allowed dims per cell/step + random cell-pairing permutation per step. `fixed_routing` = content-independent staggered one-hot schedule over allowed dims. Extra controls added for audit: `uniform_routing` (content-independent dense uniform q/r over allowed dims), `shuffled_routing` (prompt's q/r replaced by another prompt's), `cell_shuffled_routing` (q/r permuted across cells within a prompt), `route_no_ctx` / `route_no_cell` (zero ctx / zero current cell state X in router input).

**(c) Ablations retained:** no_exec, no_mem (trained), no_comp (trained; raw 4096-d ctx; may differ from H1), no_pair, shuffled_pair, fixed_pair, random_retrieval, no_memory, broken_compress, permute_memory, sparse, random_routing, fixed_routing.

## 3. Training (r2, from scratch on H1 128 train)

- Data: `h1_ref/data/scenes_train.jsonl` (6000 scenes x 2 prompts = 12000; images128), batch 32, 2500 steps (~6.7 epochs).
- AdamW lr 1e-3, wd 0.01, betas (0.9,0.999); warmup 150 + cosine to 5e-5; grad clip 1.0; float32; seed 20261219; GPU0 (Radeon AI PRO R9700, `HIP_VISIBLE_DEVICES=0`); ~235 s wall (shared host).
- Loss: MSE + 0.2·L1 + 0.2·retrieval CE + 0.2·(pair obj CE + pair bg CE) + 0.2·layout CE + route regularizers (§2b).
- Model: 1,896,546 params (text encoder, fixed-address memory, compression, routing, hypercube, decoder). Validation: 320 held-out val prompts (val MSE+0.2·L1), best = step 2500 (val_loss 0.01636, val_mse 0.00890; ret top1 1.000, pair 1.000, layout 1.000). r1: 1,896,546 params, best step 2500 (val_loss 0.01607, val_mse 0.00878).
- Variants: `no_mem` (no retrieval/canvas/evidence), `no_comp` (raw ctx, no compress MLP), both 2500 steps from scratch with the same r2 code/seed. Val-selected checkpoints: no_mem best = step 1750 (val_loss 0.03640), no_comp best = step 2500 (val_loss 0.01623). r1-code variants are archived and not used. `no_comp` is much closer to full in H2 (−0.22 dB) than in H1 (−1.73 dB); raw context is 4096-d vs 256-d compressed (16x state), and `broken_compress` on the full model still drops 5.82 dB, so compression remains essential to the full model's context pathway.

## 4. Results (PSNR/SSIM vs paired 128 targets, from saved PNGs; metric code identical to H1 eval_common: 11x11 Gaussian σ=1.5 valid-conv SSIM)

### 4.1 Main model (r2 canonical; r1 in parentheses for comparison)

| subset | n | H2 r2 PSNR / SSIM | H1-128 PSNR / SSIM | ΔPSNR (H2−H1) | H2 wins / losses |
|---|---:|---|---|---|---|
| 150 zh even | 150 | **18.211 / 0.6858** | 18.144 / 0.6811 | +0.067 | 111 / 39 |
| 300 zh | 300 | **18.134 / 0.6893** | 18.087 / 0.6860 | +0.047 | 215 / 85 |
| 600 all (zh+en) | 600 | **18.713 / 0.6999** | 18.650 / 0.6964 | +0.063 | 432 / 168 |

r1 full: 150 zh 18.286 / 0.6883; 300 zh 18.242 / 0.6920; 600 all 18.806 / 0.7040 (H1 Δ +0.142/+0.156). r2 trades ~0.08 dB of PSNR for genuine cell-conditioned routing. Both beat H1-128 modestly; neither is a large quality jump.
LPIPS-Alex / Chinese-CLIP are computed by **eval-agent** on the exported PNGs (not run here; UNRUN in these tables). H1 reference for the same 150 zh r1 snapshot: LPIPS 0.4482 vs r1 full 0.4366 (eval-agent).

### 4.2 Ablations / controls, 150 zh even scenes, r2 full = 18.211 / 0.6858

ΔPSNR vs full; "byte-id" = PNGs byte-identical to full (n/150); mean|Δu8| = mean absolute uint8 pixel diff vs full; PSNR vs full = image PSNR between ablation and full outputs (∞ = identical).

| tag | type | PSNR | SSIM | ΔPSNR | byte-id | mean|Δu8| | changed px | PSNR vs full | expected / reading |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| full | main | 18.211 | 0.6858 | — | 150 | 0 | 0 | ∞ | reference |
| no_exec | inference | 14.985 | 0.5491 | −3.225 | 0 | 18.55 | 1.000 | 19.44 | execution layer necessary |
| no_pair | inference | 17.214 | 0.6787 | −0.997 | 55 | 7.74 | 0.553 | ∞ | pairing mainly for pair/bg (pair 17.79→14.97) |
| shuffled_pair | inference | 17.490 | 0.6829 | −0.721 | 46 | 6.99 | 0.608 | ∞ | pairing content matters on pair layouts |
| fixed_pair | inference | 17.852 | 0.6828 | −0.358 | 77 | 5.16 | 0.470 | ∞ | fixed pairing weaker than learned |
| random_retrieval | inference | 11.738 | 0.5016 | −6.473 | 0 | 44.50 | 1.000 | 13.68 | memory content essential; top1 slot acc 91.0%→2.0% |
| permute_memory | inference | 14.938 | 0.5789 | −3.273 | **0** | 19.68 | 0.992 | 19.05 | **address bindings break (H2 fix #1)** |
| sparse | inference | 18.054 | 0.6828 | −0.157 | 46 | 1.31 | 0.424 | non-id mean 37.39 | top-2 eff differs on 104/150 (H2 fix #2); identical on pair/count2 where eff support is 2 dims |
| random_routing | inference | 17.035 | 0.6583 | −1.176 | 0 | 6.23 | 0.917 | 26.07 | random q/r + random cell pairing hurts (H1 −0.65) |
| fixed_routing | inference | 14.808 | 0.6106 | −3.402 | 0 | 15.18 | 0.975 | 19.43 | content-independent one-hot schedule fails (OOD vs dense training) |
| shuffled_routing | control | 18.147 | 0.6840 | −0.063 | 0 | 0.80 | 0.328 | 45.12 | prompt-level route swap: small drop |
| cell_shuffled_routing | control | 17.857 | 0.6751 | −0.354 | 0 | 2.61 | 0.693 | 31.80 | **cell-level route swap hurts → cell-conditioned routing** |
| uniform_routing | control | 18.070 | 0.6835 | −0.141 | 0 | 1.70 | 0.652 | 35.48 | dense content-independent routing slightly worse → learned route shape matters |
| route_no_ctx | control | 18.170 | 0.6849 | −0.041 | 0 | 1.06 | 0.565 | 40.69 | ctx contribution to router weak |
| route_no_cell | control | 18.120 | 0.6842 | −0.091 | 0 | 1.25 | 0.523 | 37.96 | zeroing cell state X hurts modestly |
| no_memory | inference | 12.085 | 0.5566 | −6.125 | 0 | 47.15 | 1.000 | 13.50 | memory cut on full model catastrophic |
| broken_compress | inference | 12.396 | 0.5003 | −5.815 | 0 | 44.97 | 1.000 | 14.57 | compressed ctx essential |
| no_mem | trained variant | 14.713 | 0.6105 | −3.498 | 0 | 20.79 | 0.989 | 18.27 | no memory from scratch (2500-step run; val-best step 1750) |
| no_comp | trained variant | 17.991 | 0.6754 | −0.219 | 0 | 10.82 | 0.969 | 26.72 | raw 4096-d ctx from scratch (H2 differs from H1: −0.22 dB vs H1 −1.73 dB; 1,764,962 params) |

Per-layout (r2 full): center 88 scenes 18.221/0.6967; left 3: 19.065/0.7328; right 2: 23.861/0.8497; pair 50: 17.786/0.6585; count2 7: 19.132/0.6767. Full table in `tables/metrics_by_layout.csv`.

### 4.3 Routing diagnostics (full model; 150 zh even; 300 zh in `tables/routing_summary.csv`)

| run | ent_q | ent_r | ent_e | maxp_q | maxp_r | maxp_e | cell_nonmajority q/r/e | top-1 dims/sample q/r/e | top1 dims used (e) | prompt top1 std |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|
| r1 | 0.794 | 0.987 | 1.140 | 0.718 | 0.571 | 0.530 | 0.000 / 0.000 / 0.022 | 1.00 / 1.00 / 1.51 | 3 | 0.120 |
| **r2** | **0.767** | **1.025** | **1.086** | **0.608** | **0.521** | **0.494** | **0.617 / 0.529 / 0.627** | **3.32 / 3.00 / 3.98** | **6** | **0.092** |

Entropies are in nats (max ln4=1.386 for non-pair q/r; eff support up to 6 dims, max ln6=1.792). r2 top-1 frequency across dims (150 zh): q = [0.206, 0.158, 0, 0, 0.321, 0.316, 0, 0]; r = [0.471, 0.354, 0, 0, 0.175, 0, 0, 0]; eff = [0.195, 0.042, 0.157, 0, 0.330, 0.164, 0.112, 0]. 300 zh r2 is nearly identical (ent 0.766/1.025/1.086; cell_nonmajority 0.615/0.527/0.625). r1 had top-1 constant across cells within every prompt (q top-1 only dims 1/4 driven by layout) — r2 fixes the cell collapse; prompt-level top-1 still varies across the 6 allowed effective dims and across prompts.

### 4.4 Memory / permutation audit (150 zh, 445 content queries; r2)

| tag | top1 slot acc | top2 slot acc | payload top1 | payload top2 |
|---|---:|---:|---:|---:|
| full | 0.9101 | 0.9955 | 0.9101 | 0.9955 |
| permute_memory | 0.3326 | 0.8629 | 0.5843 | 0.9191 |
| random_retrieval | 0.0202 | 0.0315 | 0.0202 | 0.0315 |

- Normal content retrieval works (top1 91.0%, top2 99.55%; 300 zh 91.4%/99.1%; 600 all 95.6%/99.6%).
- Under `permute_memory`, "payload match" = perm[top1]==target: 58.4% (the router still finds many permuted payloads) but the fixed address component is wrong, so values/PSNR break: 0/150 PNG identical, −3.27 dB, payload/address binding is what fails.
- `random_retrieval` still catastrophic (−6.47 dB; top1 2.0%).
- Permutation: `new_slot i <- old payload perm[i]`, perm = [31,21,33,19,29,38,46,11,40,6,42,28,16,4,10,12,22,18,39,9,44,5,37,26,35,3,36,47,24,17,15,8,14,43,45,2,41,23,30,32,25,1,7,34,0,20,27,13] (seed 0x5EED1234; inverse list in `permutation_info.json`). Address rows are not permuted.

### 4.5 Sparse vs full (r2, 150 zh)

- Byte-identical: **46/150** (40 pair-layout + 6 count-two scenes, where allowed effective support is exactly 2 dims so top-2 keeps all mass); **104/150 differ** (all 88 center + 2 right + 3 left + 6 pair with layout-head error + 4 pair + 1 count2 where near-zero weights change).
- Non-identical scenes: mean |Δu8| 1.31, mean changed-pixel fraction 0.424, mean PSNR(sparse vs full) 37.39 dB. Full-set PSNR: full 18.211 → sparse 18.054 (−0.157 dB); SSIM 0.6858 → 0.6828. Per-scene CSV: `tables/sparse_vs_full.csv`.
- r1: 42/150 identical, full 18.286 → sparse 18.054 (−0.233 dB). Sparse is no longer byte-identical to full overall (H1 flaw 2 fixed); pair/count-two layouts remain identical by construction of the 2-dim vertical support (reported honestly, not hidden).

### 4.6 r1 vs r2 control summary (ΔPSNR vs own full, 150 zh)

| control | r1 | r2 | reading |
|---|---:|---:|---|
| permute_memory | −3.461 | −3.273 | both fix flaw 1 (0/150 byte-identical) |
| sparse | −0.233 | −0.157 | both differ (42 / 46 identical pair/count2) |
| random_routing | −1.447 | −1.176 | meaningful in both |
| fixed_routing | −3.626 | −3.402 | meaningful in both (one-hot OOD) |
| uniform_routing | −0.228 | −0.141 | learned route shape matters modestly |
| shuffled_routing | −0.112 | −0.063 | prompt-level route swap: weak |
| cell_shuffled_routing | **−0.001** | **−0.354** | r1 no cell conditioning; r2 cell-conditioned |
| route_no_cell | **+0.000** | **−0.091** | r1 ignored cell state; r2 uses it modestly |
| route_no_ctx | −0.221 | −0.041 | r1 prompt-ctx routing stronger, r2 weaker |
| cell_nonmajority q/r/e | 0/0/0.022 | 0.617/0.529/0.627 | r2 top-1 varies across cells |

## 5. Verdict on the three H1 hard flaws (r2 canonical; r1 in parentheses)

1. **Consistent memory-slot permutation byte-identical → FIXED.** `permute_memory` now permutes only the learned payload across fixed address rows: 0/150 byte-identical (r1 0/150), 99.2% pixels changed, −3.273 dB (r1 −3.461); payload top1 58.4% vs full 91.0%; `random_retrieval` still −6.473 dB. Normal content retrieval works (top1 91.0%, top2 99.55%).
2. **Sparse byte-identical to full → FIXED overall, with an honest layout caveat.** 104/150 scenes differ (r1 108/150), −0.157 dB, mean |Δu8| 1.31 on differing scenes; 46/150 remain byte-identical because pair/count-two routing is restricted to 2 vertical effective dims, where top-2 renormalization is the identity. Effective weights are not one-hot: entropy q/r/e 0.767/1.025/1.086 nats, max prob 0.608/0.521/0.494.
3. **Routing collapsed to prompt-independent one-hot → FIXED for density + cell variation; prompt-content conditioning remains weak (honest).**
   - Not one-hot: see entropies/maxp above (r1 already non-one-hot after entropy band; r1 maxp was 0.718/0.571/0.530).
   - Top-1 varies across cells (r2): cell_nonmajority 0.617/0.529/0.627 (r1 0/0/0.022), 3.3–4.0 top-1 dims per sample; top-1 distribution uses all 6 allowed effective dims for q and eff (see §4.3).
   - Routing is functional and content/cell-dependent: random_routing −1.176 dB (r1 −1.447), fixed_routing −3.402 dB (r1 −3.626), uniform_routing −0.141 dB, cell_shuffled_routing −0.354 dB, route_no_cell −0.091 dB. So cell-level conditioning and learned (non-uniform) routing are established.
   - **Limit:** prompt-level context contribution to the router is weak in r2: route_no_ctx −0.041 dB, shuffled_routing −0.063 dB (r1 route_no_ctx −0.221 dB). Routing is better described as *cell/state/coordinate-conditioned, layout-masked routing with a weak prompt-context term*, not strong prompt-content routing. `fixed_routing` is a one-hot schedule far outside the dense training distribution, so its −3.40 dB should not be read as a clean measure of content dependence on its own; the fairer content-independent controls are uniform_routing (−0.14) and cell_shuffled_routing (−0.35).
   - Pairing/layout heads work as in H1 (val accuracy 1.000; test layout head has 6/150 pair→center errors inherited from H1-style layout head). `no_pair` −0.997 dB (pair layout 17.79→14.97), `shuffled_pair` −0.721 dB.

## 6. Honest limitations / UNRUN

- **UNRUN:** LPIPS-Alex and Chinese-CLIP on these r2 PNGs (eval-agent runs them on the eval host); human blind review; H2-256 / tiny SR; end-side Go/APK export for H2 (no end-side artifact produced; dev reference only, so "no PyTorch/Python end-side" holds trivially; H1 end-side untouched).
- H2 improves PSNR/SSIM over H1-128 only modestly (+0.07 dB on 150 zh, +0.06 dB on 600 all; r1 +0.14/+0.16 dB) and SSIM +0.005/+0.003. It is a minimal closed-loop fix of the three hard flaws, not a quality breakthrough.
- Prompt-context contribution to routing is weak (see flaw 3 limit); do not overclaim "content routing" at prompt level.
- Sparse identity on pair/count-two layouts (46/150) is structural; fixing it would require widening pair-layout effective support, which risks horizontal mixing of paired objects.
- r2's routing uses `X` from the current execution step, so routes change across the T=4 steps; debug JSON stores per-step tensors only via per-sample summaries (top-1 freq, entropy, mean distribution) to keep artifacts small.
- r1 artifacts: `results/hypercube/r1_archive/` (preds/debug/tables regenerated with the same eval script) and `models/hypercube/h2_128_full_r1_*.pt`. `runs_contaminated/` holds the earlier duplicate-process artifacts and is not used.

## 7. Reproduce

```bash
cd /ship-ai/Hydrogen/h2
# full model r2 (single run, ~4 min on shared R9700)
HIP_VISIBLE_DEVICES=0 /ship-ai/rongqing/shared/pyenv-vllm/bin/python hypercube_core/train_h2.py   --size 128 --variant full --tag h2_128_full_r2 --steps 2500 --batch 32 --lr 1e-3 --min-lr 5e-5   --warmup 150 --val-every 250 --val-n 320 --val-batches 10 --log-every 25 --save-every 500   --seed 20261219 --threads 8
# trained variants (same code/budget/seed)
HIP_VISIBLE_DEVICES=0 /ship-ai/rongqing/shared/pyenv-vllm/bin/python hypercube_core/train_h2.py   --size 128 --variant no_mem --tag h2_128_no_mem_r2 --steps 2500 --batch 32 --lr 1e-3 --min-lr 5e-5   --warmup 150 --val-every 250 --val-n 320 --val-batches 10 --log-every 25 --save-every 500   --seed 20261219 --threads 8
HIP_VISIBLE_DEVICES=0 /ship-ai/rongqing/shared/pyenv-vllm/bin/python hypercube_core/train_h2.py   --size 128 --variant no_comp --tag h2_128_no_comp_r2 --steps 2500 --batch 32 --lr 1e-3 --min-lr 5e-5   --warmup 150 --val-every 250 --val-n 320 --val-batches 10 --log-every 25 --save-every 500   --seed 20261219 --threads 8
# eval + ablations + preds/debug/tables (all defaults point at r2 ckpts)
HIP_VISIBLE_DEVICES=0 /ship-ai/rongqing/shared/pyenv-vllm/bin/python hypercube_core/eval_h2.py
# manifest
/ship-ai/rongqing/shared/pyenv-vllm/bin/python hypercube_core/make_manifest.py
# r1 archive regeneration
HIP_VISIBLE_DEVICES=0 /ship-ai/rongqing/shared/pyenv-vllm/bin/python hypercube_core/eval_h2.py   --ckpt-full models/hypercube/h2_128_full_r1_best.pt --skip-variants   --out-root /ship-ai/Hydrogen/h2/results/hypercube/r1_archive
```

Preds manifest for eval-agent: `results/hypercube/preds_manifest.json`. Generation command for PNGs: `eval_h2.py` (same command as above; deterministic; no random sampling except seeded ablations). License: AGPL-3.0-or-later for new code; H1 reference data/weights read-only under `h1_ref/`. Contact: hypercube-agent via lead/verifier.
