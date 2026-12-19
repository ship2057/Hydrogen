# Hydrogen H1 — Memory / Compression Layer Retrieval Audit

Generated: 2026-12-18T23:18:28+08:00  ·  Status: **PASS**  ·  Scope: `hydrogen_h1/memory/**`, `hydrogen_h1/results/retrieval/**`

This directory contains the independent reference, unit tests, and audit of the Hydrogen H1
memory / compression layer (DESIGN_H1.md v1.0): 48-slot content-addressed bank, cosine top-k=2
retrieval (tau=0.1, <=8 queries / <=16 retrievals), consistent slot-permutation invariance,
pairing-driven 8x8x11 canvas fusion and compressed-vs-raw state accounting.

All numbers below are produced by `memory/audit_memory.py` from the exported `.h1m` model,
the Go CLI `-debug` JSON outputs and `data/scenes_test.jsonl`; nothing is hand-entered.
Items that could not be run are listed under **UNRUN / limitations**.

## 1. Deliverables

| File | Purpose |
|---|---|
| `memory/memlib.py` | Independent Python reference (no lead-code import): tokenizer, content-token selection, cosine top-k, 48-slot buckets, SplitMix64 permutation, pairing-driven canvas fusion, state accounting, `.h1m` reader, prompt-only reference inference API |
| `memory/test_memory.py` | 54 unit tests on synthetic banks/vocab/container + independent brute-force, PyTorch-formula, Go-exact-fusion/layout and Go-frozen-RNG cross-checks; optional integration tests against exported vocab/scenes/model |
| `memory/audit_memory.py` | Audit script: model hashes/bank/config, tokenizer vs scene labels, independent weight-only encoder+q/pairing pass, per-query cosine top-k vs CLI debug, pairing accuracy, go-exact canvas fusion, permutation, ablations, state scaling, no-label audit, informational routing-collapse diagnostic |
| `results/retrieval/retrieval_accuracy.csv` | Top-1/top-2/top-4 retrieval accuracy: overall, per role, per concept, per language |
| `results/retrieval/role_confusion.csv` | Top-1 retrieved-slot bucket role vs parse role confusion (shape / obj color / bg color) |
| `results/retrieval/slot_permutation.csv` | Per-prompt `full` vs `permute_memory` PNG and debug comparison |
| `results/retrieval/state_accounting.csv` | Compressed / raw / memory bytes, allocated vs logical, L=8/16/32 scaling |
| `results/retrieval/retrieval_audit_summary.json` | Machine-readable audit summary: checks, metrics, evidence, UNRUN |
| `results/retrieval/retrieval_queries.csv` | Per content-query detail (q, top-4 slots, target, pairing, hits) |
| `results/retrieval/pairing_accuracy.csv`, `pairing_role_confusion.csv`, `pairing_is_bg_confusion.csv` | Pairing head accuracy and confusion |
| `results/retrieval/ablation_image_metrics.csv`, `ablation_paired.csv`, `ablation_retrieval_drop.csv` | Image MSE/PSNR/SSIM drops and retrieval-level checks for ablations |

## 2. Inputs and how to reproduce

| Input | Value |
|---|---|
| Model | ../infer_go/models/h1_128.h1m |
| Model file SHA256 | fb015840405b33088bb174477654e8e968b2413348ffed0a01cad2e277f4f6f3 |
| Model content SHA256 (trailer) | b65ba57dabbaf7148424af50dd7fea9fdb88c787abaea1106e9d485185ec8bb8 |
| Scenes | /home/ship-2057/dsh-space/tai/hydrogen_h1/data/scenes_test.jsonl (300 scenes, 600 prompts audited) |
| Vocab | /home/ship-2057/dsh-space/tai/hydrogen_h1/data/vocab.json |
| CLI | /home/ship-2057/dsh-space/tai/hydrogen_h1/infer_go/bin/h1cli-linux-amd64 |
| Debug tag | full |
| Debug sources | {"full": {"lead_pred": 600, "lead_debug": 600}, "permute_memory": {"lead_pred": 150, "lead_debug": 150}, "random_retrieval": {"lead_pred": 150, "lead_debug": 150}} |
| Pred thresholds/sources | {"full": 600, "permute_memory": 150, "random_retrieval": 150, "image_tags": {"broken_compress": 150, "fixed_pair": 150, "fixed_routing": 150, "full": 600, "full_256": 600, "full_s750": 150, "mlp_only": 150, "no_comp": 150, "no_comp_no_memory": 150, "no_exec": 150, "no_mem": 150, "no_mem_broken_compress": 150, "no_memory": 150, "no_pair": 150, "permute_memory": 150, "random_retrieval": 150, "random_routing": 150, "shuffled_pair": 150, "sparse": 150}} |

```bash
cd hydrogen_h1/memory
python3 -m unittest -v test_memory.py
python3 audit_memory.py --root .. --model ../infer_go/models/h1_128.h1m \
    --tag full --run-cli auto --out ../results/retrieval
```

`--run-cli auto` uses lead-produced `results/debug/<tag>/` and `results/preds/<tag>/` when present
and runs the Go CLI only for missing tags, writing temporary outputs under `work/` inside this directory.
`--run-cli never` forbids local CLI runs; `--max-prompts N` limits the test subset.

## 3. Model container, vocab and tokenizer

| Check | Result |
|---|---|
| Container parse + header/trailer | see JSON |
| Header magic/version | H1M1 v1 |
| Trailer == SHA256(header||manifest||vocab||weights) | True |
| All weights finite | True |
| Tensor overlaps | [] |
| Tensors / numel | 101 / 1922186 (manifest num_params=1922186) |
| Bank shapes (keys, values) | [48, 64], [48, 4, 8, 8] |
| Bank bytes (expected 61,440) | 61440 |
| Spare slots max |v| (init 0; learnable, may drift) | 0.028749948367476463 (strictly-zero: False) |
| Config (d_model,T,D,raw_dim,n_slots,max_tokens) | {"res": 128, "cells": 16, "patch": 8, "d_model": 128, "T": 4, "D": 8, "raw_dim": 4096, "n_slots": 48, "d_key": 64, "max_tokens": 16, "z_dim": 256, "local_dims": [0, 1, 4, 5]} |
| Embedded vocab == data/vocab.json | True |
| Debug model_sha256/file_sha256 matches model | 600/600 |

Tokenizer check: **600** test prompts tokenized; mismatches vs scene `token_ids`: **0**; vs Go debug token ids/kinds: **0** (surface-text-only diffs: 0).  
The tokenizer was independently re-implemented from DESIGN (Chinese longest match, English lowercase/punctuation/plural, max L=16); it reproduces all splits' `token_ids` (train 12,000 / val 600 / test 600) in `test_memory.py`.

## 4. Retrieval audit (per content query, independent cosine top-k)

| Metric | Value |
|---|---|
| Prompts with debug JSON | 600 |
| Content queries (expected / observed) | 1790 / 1790 |
| Total retrievals (k=2 each; cap 16) | 3580 |
| Queries per prompt (min/mean/max) | 2/5.9667/10 |
| Count mismatches (queries or >16) | 0 |
| Slot mismatches vs independent top-2 | 0 |
| max |cosine diff| | 8e-08 |
| max |weight diff| | 7e-08 |
| max |sum(weights)-1| | 6e-08 |
| Content coverage mismatches | 0 |

Independent recomputation: for every debug query vector `q` (64-d) the audit computes cosine against all 48 `mem.keys`, selects top-2 with deterministic low-slot tie-break, and computes `softmax(cos/0.1)` over the top-2. Slots must match exactly; cos/weights match within tolerance.

### Top-1 / top-2 / top-4 accuracy

| Scope | Role | Lang | N | Top-1 | Top-2 | Top-4 |
|---|---|---|---|---|---|---|
| overall | all | all | 1790 | 0.971508 | 0.996648 | 1.0 |
| role | bgcolor | all | 270 | 0.851852 | 0.977778 | 1.0 |
| role | objcolor | all | 720 | 0.984722 | 1.0 | 1.0 |
| role | shape | all | 800 | 1.0 | 1.0 | 1.0 |
| lang | all | en | 895 | 1.0 | 1.0 | 1.0 |
| lang | all | zh | 895 | 0.943017 | 0.993296 | 1.0 |

Per-concept accuracy (role, concept: N, top-1 / top-2 / top-4):

| Role | Concept | N | Top-1 | Top-2 | Top-4 |
|---|---|---|---|---|---|
| bgcolor | black | 44 | 0.909091 | 1.0 | 1.0 |
| bgcolor | blue | 28 | 0.857143 | 1.0 | 1.0 |
| bgcolor | cyan | 30 | 0.9 | 1.0 | 1.0 |
| bgcolor | green | 24 | 0.875 | 1.0 | 1.0 |
| bgcolor | orange | 26 | 0.769231 | 1.0 | 1.0 |
| bgcolor | pink | 24 | 0.833333 | 1.0 | 1.0 |
| bgcolor | purple | 30 | 0.8 | 0.866667 | 1.0 |
| bgcolor | red | 28 | 0.821429 | 1.0 | 1.0 |
| bgcolor | white | 18 | 0.888889 | 1.0 | 1.0 |
| bgcolor | yellow | 18 | 0.833333 | 0.888889 | 1.0 |
| objcolor | black | 44 | 0.931818 | 1.0 | 1.0 |
| objcolor | blue | 82 | 1.0 | 1.0 | 1.0 |
| objcolor | cyan | 100 | 1.0 | 1.0 | 1.0 |
| objcolor | green | 92 | 1.0 | 1.0 | 1.0 |
| objcolor | orange | 70 | 0.971429 | 1.0 | 1.0 |
| objcolor | pink | 90 | 0.988889 | 1.0 | 1.0 |
| objcolor | purple | 70 | 1.0 | 1.0 | 1.0 |
| objcolor | red | 48 | 0.979167 | 1.0 | 1.0 |
| objcolor | white | 68 | 1.0 | 1.0 | 1.0 |
| objcolor | yellow | 56 | 0.928571 | 1.0 | 1.0 |
| shape | checker | 68 | 1.0 | 1.0 | 1.0 |
| shape | circle | 40 | 1.0 | 1.0 | 1.0 |
| shape | cross | 72 | 1.0 | 1.0 | 1.0 |
| shape | diamond | 66 | 1.0 | 1.0 | 1.0 |
| shape | dots | 70 | 1.0 | 1.0 | 1.0 |
| shape | heart | 66 | 1.0 | 1.0 | 1.0 |
| shape | hexagon | 60 | 1.0 | 1.0 | 1.0 |
| shape | plus | 72 | 1.0 | 1.0 | 1.0 |
| shape | ring | 64 | 1.0 | 1.0 | 1.0 |
| shape | square | 58 | 1.0 | 1.0 | 1.0 |
| shape | star | 46 | 1.0 | 1.0 | 1.0 |
| shape | stripes | 50 | 1.0 | 1.0 | 1.0 |
| shape | triangle | 68 | 1.0 | 1.0 | 1.0 |

### Retrieval role confusion (top-1 slot bucket vs parse role)

| true \ pred | shape | objcolor | bgcolor | spare | _total |
|---|---|---|---|---|---|
| shape | 800 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 800 |
| objcolor | 0 (0.0%) | 709 (98.5%) | 11 (1.5%) | 0 (0.0%) | 720 |
| bgcolor | 0 (0.0%) | 40 (14.8%) | 230 (85.2%) | 0 (0.0%) | 270 |

### Failure breakdown by template / language / role (only rows with any error)

| Lang | Template | True role | N | Top-1 | Top-2 | Top-4 | obj_slot acc (misses) | is_bg acc (misses) |
|---|---|---|---|---|---|---|---|---|
| en | pair_wordorder | objcolor | 40 | 1.0 | 1.0 | 1.0 | 0.4 (24) | 1.0 (0) |
| en | pair_wordorder | shape | 40 | 1.0 | 1.0 | 1.0 | 0.275 (29) | n/a |
| zh | pair_wordorder | objcolor | 40 | 1.0 | 1.0 | 1.0 | 0.9 (4) | 1.0 (0) |
| zh | pair_wordorder | shape | 40 | 1.0 | 1.0 | 1.0 | 0.5 (20) | n/a |
| zh | single_bg_wordorder | bgcolor | 40 | 0.0 | 0.85 | 1.0 | n/a | 0.0 (40) |
| zh | single_bg_wordorder | objcolor | 40 | 0.725 | 1.0 | 1.0 | 0.0 (40) | 0.775 (9) |
| zh | single_bg_wordorder | shape | 40 | 1.0 | 1.0 | 1.0 | 0.025 (39) | n/a |

Interpretation: retrieval top-1 errors are confined to the word-order templates; shape/object-color/bg-color slots are otherwise retrieved at 100% top-1 and 100% top-4. On the Chinese held-out word-order template the bg-color token is systematically treated as an object color (both retrieval bucket and is_bg pairing), and object-slot ordering errors concentrate in the pair word-order template. This is the announced held-out-template generalization boundary, reported honestly.

## 5. Pairing head (obj_slot / is_bg / role)

| Metric | Value |
|---|---|
| Prompts / pairing entries | 600 / 1790 |
| Missing pairing entries | 0 |
| obj_slot accuracy (shape + objcolor tokens) | 0.897368 |
| is_bg accuracy (color tokens) | 0.950505 |
| role accuracy (shape / objcolor / bgcolor) | 0.972626 |
| exact pairing (obj_slot & is_bg as applicable) | 0.890503 |
| obj_prob sums / argmax mismatches | max err 6.000000007944095e-08; 0 mismatches |
| bg_prob sums / argmax mismatches | max err 5.999999996841865e-08; 0 mismatches |

Pairing accuracy by role (obj_slot applies to shape/objcolor; is_bg to colors):

| Scope | Group | N | obj_slot acc (n) | is_bg acc (n) | role acc | exact acc |
|---|---|---|---|---|---|---|
| overall | all | 1790 | 0.897368 (1520) | 0.950505 (990) | 0.972626 | 0.890503 |
| role | bgcolor | 270 | n/a | 0.851852 (270) | 0.851852 | 0.851852 |
| role | objcolor | 720 | 0.905556 (720) | 0.9875 (720) | 0.9875 | 0.905556 |
| role | shape | 800 | 0.89 (800) | n/a | 1.0 | 0.89 |

## 5b. Independent weight-only memory pass (NumPy text encoder + pairing + top-k + canvas)

| Metric | Value |
|---|---|
| Prompts / queries re-run from weights | 600 / 1790 |
| q_t max |diff| vs Go debug (tol) | 1.9e-07 (0.005) |
| pairing obj/bg prob max |diff| (tol) | 4.1e-07 / 2.4e-07 (0.005) |
| pairing argmax mismatches (obj/bg) | 0 / 0 |
| retrieval top-2 slot mismatches | 0 |
| cosine / weight max |diff| (tol) | 9e-08 / 2.3e-07 (0.002) |
| canvas max |diff| (tol) | 1.8e-07 (0.005) |
| layout-head class mismatches / prob max |diff| | 0/600 / 3.3e-07 |
| canvas go-exact max |diff| / digest matches | 1.192e-07 / 308/600 |
| independent accuracy top-1 / top-2 / top-4 | 0.9715083798882681 / 0.9966480446927374 / 1.0 |

This pass runs tokenizer -> NumPy 4-layer Pre-LN transformer encoder -> q_proj/pairing heads -> cosine top-k -> pairing-driven canvas fusion using only the prompt text and exported weights; the CLI debug q_t/pairing values are not trusted. The NumPy encoder is cross-checked against a PyTorch-formula reference in test_memory.py (max diff < 1e-9 on random weights).

## 6. Canvas fusion (8x8x11) independent recomputation

| Metric | Value |
|---|---|
| Prompts with debug canvas | 600 |
| Detected Go canvas layout | channel_first |
| max |ref canvas - debug canvas| (float64 ref) | 2.4e-07 |
| max |go-exact ref canvas - debug canvas| (float32 accum) | 0.0 |
| Tolerance | 0.002 |
| Canvas digest matches (go-exact fusion vs debug canvas_sha256) | 600/600 |
| Debug JSON floats -> digest self-consistent (JSON loses -0.0 sign; informational) | 429/600 |

Note on digest self-consistency: Go serialises negative zeros as `-0` in JSON, which Python parses as integer 0, losing the sign bit; 171/600 debug canvases contain at least one such -0.0. The authoritative check is the go-exact fusion from model values + debug weights/slots/pairing/layout, which reproduces the Go canvas bytes and canvas_sha256 on 600/600 prompts with 0.0 absolute difference.

FINAL canvas spec (verified bit-faithfully by `compose_canvas_go`): shape tokens accumulate weighted masks into `obj_slot`; color tokens accumulate weighted RGB into `obj_slot` or bg (if `is_bg`); masks are shifted by the layout-head class (0 center, 1 left, 2 right, 3 pair obj0-left/obj1-right, 4 count-two dup obj0) and clipped to [0,1]; object RGB is the mean over colors (default 0.08) premultiplied by its mask; bg RGB is the mean over bg colors (default 0.90, never premultiplied). Layout class is read from debug `layout` (and independently recomputed by the weight pass in 5b).

## 7. Consistent slot permutation (`permute_memory`)

| Metric | Value |
|---|---|
| Seed (XOR mask 0x5EED1234 for SplitMix64) | 0 |
| PNG pairs compared | 150 |
| PNG byte-identical | 150 |
| PNG all within <=1 LSB | True |
| PNG max abs diff | 0.0 |
| PNG max pixels > 1 LSB | 0 |
| Debug pairs | 150 |
| Queries with permuted slots changed | 445/445 |
| max |weight diff| (full vs perm) | 0.0 |
| max |cosine diff| (full vs perm) | 0.0 |
| Canvas identical (tol 2e-3) | 150/150 |
| Canvas max abs diff | 0.0 |
| Slot mapping detected | ref_splitmix_new_to_old_seed^0x5EED1234 |
| Reference SplitMix64 permutation reproduced | True |

Requirement (DESIGN): consistent permutation of all 48 slots (keys+values together) must leave the content-addressed result unchanged. The audit checks both byte/pixel PNG equality for `full` vs `permute_memory` and that retrieval slot IDs are remapped while weights/canvas stay invariant. The Go ablation uses SplitMix64(seed ^ 0x5EED1234) + Fisher-Yates (new[i]=old[perm[i]]); the audit independently reproduces this mapping (`mapping_detected`), falling back to a derived-bijection check if the RNG convention ever changes.

## 8. Ablations: random/wrong retrieval and other drops

Image metrics vs targets on the test set (MSE/PSNR/SSIM; SSIM is reference Gaussian grayscale sigma=1.5). 128 predictions are compared to 128 targets; 256 predictions (e.g. tag full_256) to 256 targets, so 256 PSNR is not directly comparable to 128 PSNR:

| Tag | N | Mean MSE | Mean PSNR | Median PSNR | Mean SSIM | delta PSNR vs full | frac PSNR worse |
|---|---|---|---|---|---|---|---|
| broken_compress | 150 | 0.082592 | 11.8362 | 11.3731 | 0.61101 | -6.3079 | 0.9667 |
| fixed_pair | 150 | 0.029326 | 17.7199 | 18.3976 | 0.73332 | -0.4242 | 0.34 |
| fixed_routing | 150 | 0.030014 | 17.809 | 18.3027 | 0.73104 | -0.3351 | 0.8933 |
| full | 600 | 0.024453 | 18.6498 | 19.1513 | 0.75195 | 0.0 | 0.0 |
| full_256 | 600 | 0.025624 | 18.3317 | 18.9744 | 0.8148 | -0.318 | 0.6633 |
| full_s750 | 150 | 0.031323 | 17.1989 | 17.7596 | 0.72316 | -0.9451 | 0.84 |
| mlp_only | 150 | 0.034084 | 16.727 | 17.3972 | 0.7119 | -1.417 | 0.9 |
| no_comp | 150 | 0.040963 | 16.4179 | 17.0952 | 0.70228 | -1.7262 | 0.9067 |
| no_comp_no_memory | 150 | 0.075872 | 11.7525 | 11.8426 | 0.66685 | -6.3915 | 0.9267 |
| no_exec | 150 | 0.047632 | 14.1236 | 14.2142 | 0.6814 | -4.0205 | 0.9 |
| no_mem | 150 | 0.049636 | 14.2587 | 14.2464 | 0.70198 | -3.8854 | 0.9133 |
| no_mem_broken_compress | 150 | 0.055898 | 13.3869 | 13.6495 | 0.69057 | -4.7571 | 0.92 |
| no_memory | 150 | 0.072931 | 12.4167 | 12.0563 | 0.6931 | -5.7273 | 0.94 |
| no_pair | 150 | 0.032549 | 17.1026 | 17.0749 | 0.72878 | -1.0415 | 0.4667 |
| permute_memory | 150 | 0.029064 | 18.144 | 18.7856 | 0.7371 | 0.0 | 0.0 |
| random_retrieval | 150 | 0.081427 | 11.763 | 11.9927 | 0.60913 | -6.381 | 0.94 |
| random_routing | 150 | 0.030946 | 17.4888 | 17.726 | 0.71178 | -0.6552 | 0.8533 |
| shuffled_pair | 150 | 0.030996 | 17.3577 | 17.5111 | 0.72909 | -0.7864 | 0.4667 |
| sparse | 150 | 0.029064 | 18.144 | 18.7856 | 0.7371 | 0.0 | 0.0 |

Output identity vs full (same prompt, byte-identical PNG):

| Tag | Compared | Byte-identical to full | Fraction |
|---|---|---|---|
| permute_memory | 150 | 150 | 1.0 |
| sparse | 150 | 150 | 1.0 |
| fixed_routing | 150 | 0 | 0.0 |
| random_routing | 150 | 0 | 0.0 |
| full_s750 | 150 | 0 | 0.0 |
| no_pair | 150 | 57 | 0.38 |
| shuffled_pair | 150 | 57 | 0.38 |
| fixed_pair | 150 | 75 | 0.5 |
| no_memory | 150 | 0 | 0.0 |
| broken_compress | 150 | 0 | 0.0 |
| random_retrieval | 150 | 0 | 0.0 |
| no_exec | 150 | 0 | 0.0 |
| no_mem | 150 | 0 | 0.0 |
| no_comp | 150 | 0 | 0.0 |
| mlp_only | 150 | 0 | 0.0 |

Note: sparse PNGs are byte-identical to full on this model because learned effective routing is already ~one-hot (top-1 ~ 1.0, second dim ~ 1e-6), so keeping the top-2 dims and renormalising changes nothing numerically. This is reported honestly: sparse routing gives no quality drop but also no quality change versus full on this collapsed-routing model (latency benefit only); it is not evidence that sparse routing is generally equivalent.

`random_retrieval` debug check (fixed-seed slot replacement; cosines/weights recomputed for replaced slots per Go RNG):

| Metric | Value |
|---|---|
| Prompts / queries paired | 150 / 445 |
| Slots matching deterministic reference (SplitMix64(seed^0xA11CE^(qi*131+7))) | 445/445 (mismatches 0) |
| Cosine / weight max |diff| vs reference | 2.183209241168882e-08 / 6.792018736323513e-08 |
| Queries with slots changed vs full | 445/445 |
| Queries with weights changed vs full | 445/445 |
| Retrieval top-1 acc full -> random | 0.9393258426966292 -> 0.006741573033707865 |
| Retrieval top-2 acc full -> random | 0.9932584269662922 -> 0.017977528089887642 |
| Canvas changed | 150/150 |
| Canvas max abs diff | 1.1522880999999998 |

## 9. State accounting and long-prompt scaling

Reference accounting (FINAL architecture: d_model=128, T=4, D=8 for 128 / D=10 for 256; raw_dim=4096): `compressed = z(256 f32=1024 B) + canvas(704 f32=2816 B) = 3840 B`; `raw_allocated = H(16x128 f32=8192 B) + evidence(8x256 f32=8192 B) + canvas(2816 B) = 19200 B`; `memory_bank = 48*(64+256)*4 = 61440 B`.

## 9c. Routing diagnostic (informational; routing/FiLM/execution are outside this memory audit)

| Metric | Value |
|---|---|
| Prompts / T / D / local_dims | 600 / 4 / 8 / [0, 1, 4, 5] |
| Wiring rule | layout-conditioned: pair/two -> q vertical dims, r={0}; else local_dims |
| Layout class distribution | {"0": 330, "1": 14, "2": 12, "4": 26, "3": 218} |
| Outside-allowed mass (q / r) / outside-support eff mass | 0.0 / 0.0 / 0.0 |
| Layout-conditioned support OK | True |
| Effective routing collapsed (max prompt dev < 1e-3) | True |
| Strict q/r/effective prompt-independent (<1e-4) | False |
| q/r layout-conditioned (vary by layout class) | True |
| Active top-1 dim constant | True |
| Active top-2 dims constant (raw top2Idx) / tie-dominated | False / True |
| max prompt-to-prompt deviation (dim / rot / effective) | 0.59333585 / 0.59333313 / 0.0009221 |
| effective == circular_conv(dim, rot) max |diff| | 6e-08 |
| sum(weights)-1 max |err| | 7.34e-08 |
| active set == top-2(effective) | 2400/2400 |
| Note | q/r weights are layout-conditioned (they vary across layout classes as designed), but effective weights are near-prompt-independent (max dev < 1e-3) and nearly one-hot (eff_max_mean ~ 1, eff_second_mean ~ 1e-6). The raw top-2 active set can still flip among tie-level near-zero dims; top-1 is constant. |

| Step t | unique active sets | active modal frac | unique top1 dims | eff max mean | eff second mean | dim entropy | eff entropy | eff top dims | max dev dim | max dev eff |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2 | 0.5933 | 1 | 0.999995 | 4.66e-06 | 4.3e-05 | 4.9e-05 | [5, 4, 1, 6] | 0.59333585 | 0.0009221 |
| 1 | 4 | 0.5633 | 1 | 0.999999 | 6.6e-07 | 1e-05 | 1.7e-05 | [5, 4, 1, 6] | 0.00010207 | 0.00021445 |
| 2 | 2 | 0.5933 | 1 | 0.999996 | 3.39e-06 | 3.4e-05 | 4e-05 | [5, 4, 2, 0] | 0.59333457 | 0.00043163 |
| 3 | 4 | 0.4067 | 1 | 0.999999 | 7e-07 | 1e-05 | 1.7e-05 | [5, 1, 0, 4] | 0.00011443 | 0.00020762 |

Ablation routing debug check (FINAL: fixed_routing = global cyclic q one-hot t%D, r one-hot 0; random_routing = q/r softmax(-log(u)) over all D dims + random cell pairing; sparse = top-2 effective renormalised; default = layout-conditioned local wiring):

| Tag | debug files / prompts / steps | q max diff | r max diff | eff max diff | support outside mass | active top2 matches | layout counts |
|---|---|---|---|---|---|---|---|
| fixed_routing | 150 / 150 / 600 | 0.0 | 0.0 | 0.0 | 0.0 | 600/600 | {"0": 78, "4": 7, "1": 3, "2": 2, "3": 60} |
| random_routing | 150 / 150 / 600 | 1.25e-08 | 1.48e-08 | 5.98e-08 | 0.0 | 600/600 | {"0": 78, "4": 7, "1": 3, "2": 2, "3": 60} |
| sparse | 150 / 150 / 600 | 0.0 | 0.0 | 5e-08 | 0.0 | 600/600 | {"0": 78, "4": 7, "1": 3, "2": 2, "3": 60} |

This section is informational only: hypercube routing/execution is outside the memory-layer audit scope. It is reported so routing-collapse claims can be checked against debug output; retrieval/pairing/canvas results above do not depend on routing.

## 10. No target/label index inputs at inference

| Check | Result |
|---|---|
| Reference API forbidden label/slot/target params | [] |
| CLI flags detected (Go source) | ablate, bench, debug, json, list-vocab, model, out, prompt, reps, seed, selfcheck, warmup |
| Forbidden CLI flags (target/label/slot/...) | [] |
| CLI rejects `-target_slot 0` | True |
| Empty prompt rejected without PNG | True |
| Same prompt twice byte-identical PNG | True |
| Same prompt twice identical retrieval/pairing/canvas | True / True / True |
| Duplicate prompt-text groups (different scenes) | 42 |
| Duplicate groups with identical outputs | 42 |
| Duplicate groups with different scene targets | 1 |
| ... and still identical outputs | 1 |
| Verdict | PASS |

`scenes_test.jsonl` parse labels (`token_targets`) are used only post-hoc for accuracy scoring; they are never passed to the CLI or the reference inference API. The reference inference entry point takes only `(prompt, bank, tokenizer, query_provider, pairing_provider)` — no target/label/slot/scene arguments.

## 11. Checks, failures and UNRUN

- Hard failures: **0**
- Claim checks:
  - `random_retrieval_drops_image_psnr`: {"full_mean_psnr": 18.6498, "random_mean_psnr": 11.763, "delta_psnr": -6.381, "frac_prompts_worse": 0.94, "passed": true}
  - `random_retrieval_drops_retrieval_acc`: {"full_top1_acc": 0.9393258426966292, "random_top1_acc": 0.006741573033707865, "full_top2_acc": 0.9932584269662922, "random_top2_acc": 0.017977528089887642, "slots_changed_frac": 1.0, "slots_deterministic_match_frac": 1.0, "passed": true}
  - `variant_state_accounting`: {"no_comp_compressed_eq_raw": true, "no_mem_memory_bytes_zero": true, "mlp_only_full_state": true, "ablation_allocation_same_as_full": true, "full_256_same_state": true, "all_match": true}
  - `state_accounting`: {"compressed_constant": true, "raw_constant_allocated": true, "L32_truncated_to_16": true}
  - `ablation_output_identity`: {"permute_memory_byte_identical": 1.0, "sparse_byte_identical": 1.0, "fixed_routing_byte_identical": 0.0, "random_routing_byte_identical": 0.0, "sparse_equals_full_note": "sparse output is byte-identical to full because learned effective routing is already ~one-hot (top-2 covers ~1.0 + ~1e-6); sparse gives no quality change on this model"}
- UNRUN: none for the audited scope.

Known limitations:
- The Go canvas serialization layout is auto-detected; on the final model channel-first (11x8x8 row-major) was detected on 600/600 prompts (`canvas.layout_detected`). Go JSON loses the sign bit of -0.0 (`-0` parses to integer 0), so digest self-consistency of debug floats is 429/600; go-exact fusion from weights/values reproduces the Go digest 600/600 (max abs diff 0.0).
- Image metrics here are MSE/PSNR and a local Gaussian SSIM; perceptual metrics (FID/LPIPS/CLIP/attribute classifiers) are owned by `eval-agent` under `results/metrics/`.
- Retrieval accuracy is measured against parse target slots; a top-2 hit can contain a wrong-role slot as second pick (top-1 role confusion captures this).
- Human blind review and real-device/NPU checks are out of scope for this audit (see verify/REPORT.md).

## 12. Evidence files

```
ablation_image_metrics.csv: 19 rows
ablation_paired.csv: 1050 rows
ablation_retrieval_drop.csv: 65 rows
failure_breakdown.csv: 44 rows
pairing_accuracy.csv: 12 rows
pairing_is_bg_confusion.csv: 6 rows
pairing_role_confusion.csv: 12 rows
retrieval_accuracy.csv: 111 rows
retrieval_audit_summary.json: this file (machine-readable audit summary)
retrieval_queries.csv: 1790 rows
role_confusion.csv: 15 rows
slot_permutation.csv: 600 rows
state_accounting.csv: 15 rows
```
