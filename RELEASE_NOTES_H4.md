# Hydrogen H4 — Neural Hypercube + Generated Signpost + Dataset-as-Context + No KV Cache (pilot)

- New dir: `h4/` (H1/H2/h2-hotfixed*/H3 untouched; H3 was not git-pushed, this is the first H4 push).
- Task: N=64 Q6 cells; M=8/16/32 dataset rows (key -> parameter/value) stored as context cells; random destination; T=6 local steps; no self-attention / no KV cache; 97,286 params; state 16 KB.
- Generated signpost: per-cell neighbor pointer MLP over Q6; external fixed shortest-path signpost is diagnostic only.
- Results (M=16, K=V=64, seed 20261219 for ablations; learned 3 seeds):
  - learned signpost 16k: **89.10% ± 0.11pp** (88.99/89.11/89.21)
  - fixed external oracle signpost 16k: **88.87%** (diagnostic; generated ≈ oracle)
  - random signpost 12k: **38.16%**; no routing: **3.11%**; context-off: **1.55%** (chance 1.56%)
  - M scaling: 8 -> 94.58%, 16 -> 88.83%, 32 -> 77.62%
- Verdict: **pilot PASS** on this synthetic dataset-as-context task; **not** R1 copy/language/code/IR/APK.
- Relation: W1/N1 fixed_pair high scores were external signposts; N1 candidate_hit 0.81-0.84 vs top1 0.03 showed address/signpost was the bottleneck. H4 learns the signpost; CA route not used (CA cannot do site interaction per paper).
- Data: synthetic only; no teacher data/RAG/LLM. Prior data audit: exact `无权访问设备文件` absent; `设备文件` only one identity boundary row; 12 IR file-access rows are correct `intent=boundary`; H4 unaffected.
- Git: tag `v0.4.0-h4`. GitHub Release NOT created (no PAT); no APK.

## v0.4.1-h4 — H4-v2（学习型内容寻址 + R1-style pair-map-in-context + 规模/多 seed）

- Learned key matching (no hard `keys==q`): 3 seeds **89.23% ± 0.11pp** (12k); hard-match 88.49%; random-match 3.96%; context-off 1.37%; M=8/16/32 = 94.80/89.48/79.24%.
- R1-style pair-map-in-context (map = dataset context; no fixed pair; no hidden map; no KV): 3 seeds **99.96% ± 0.06pp**; context-off 1.54%; match-random 8.69%; route-random 37.81%; route-none 1.31%; chance 1.56%.
- Scale N=128/M=32/T=7: **78.70%** (105,863 params; 32KB state); probe M=16/32/64 = 89.21/79.46/62.85% → M=64 degrades; scaling is not free.
- Interpretation: W1/N1 fixed_pair high was an external fixed signpost; with the pair map stored as context, a generated signpost reaches ~100% and all route/match/context ablations collapse. The pair-map is explicit context (R1-style), NOT the original hidden-pair masked R1; M=64/language/code remain open.
- v2 artifacts: H4_V2.md, h4_match.py, h4_pairmap.py, h4_probe2.py, h4_pairmap_probe.py, verify_h4_v2.json, results/match_*, pairmap_*, probe2_*.
- Tag: `v0.4.1-h4`; Release NOT created (no PAT).

## v0.4.2-h4 — Transformer 对比 + 稳定性 + 实际性能 + APK

- Added Transformer-R baseline (2-layer row cross-attention, 80,320 params, 6k steps, 3 seeds): pair-map 100.00%, KV duplicate 89.22±0.58, unique 100.00%.
- H4: pair-map 99.96±0.06, KV duplicate 89.23±0.11, unique 99.5%; M=32 79.2%, M=64 62.9%.
- Verdict: H4 does NOT beat Transformer-R; equal at ceiling, slightly worse unique, same duplicate mean; Transformer smaller (80,320 vs 97,286 params), ~4.2x faster host (0.93 vs 3.94-4.40 ms batch=1); H4 no-KV state = 16 KB = Transformer KV at M=16; H4 state advantage only M>=32, where accuracy falls.
- Stability: H4 std 0.06/0.11pp; Transformer 0.00/0.58pp; both key-uniqueness sensitive (H4 89.2 dup -> 99.5 unique; Transformer 89.2 -> 100).
- APK: h4/android/dist/hydrogen-h4-debug.apk (817 KB, sha256 94333e14759dd60c23b7c50665cc6ffc29ac848ba545185b7479d5ef76eea37c, org.hydrogen.h4, 1.0-h4, zero permissions/no INTERNET, pure Java, no KV); emulator 50/50 pair-map at 62.3 ms, 50/50 unique KV at 70.5 ms; screenshots included.
- NMI caution: do not submit as superiority over Transformers; current tests do not support it.
- Tag: v0.4.2-h4; Release NOT created (no PAT).
