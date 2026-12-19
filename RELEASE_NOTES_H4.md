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
