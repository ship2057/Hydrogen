# Hydrogen H5-R v0.1 — clean-room seq2seq router for H5-S

> **H5 from zero.** H5-R is a **new 718,355-parameter Transformer seq2seq router** trained from random initialization. **No H3/H4 weights are loaded.** It maps natural-language register prompts to the structured K=4 program `(op,target,arg)` executed by the unchanged H5-S state core (81,936 params, checkpoint `/ship-ai/Hydrogen/h5/results/h5_s_seed20261219.pt`). H5-S remains the answer executor; **no LLM answers the prompt**.

## 1. Architecture / pipeline
```
natural-language prompt
  -> deterministic front-end init parser (regex; 100% on all splits; not learned, no answer access)
  -> H5-R seq2seq (new weights): encoder 2 layers, decoder 2 layers, d=128, 4 heads, FFN=256, dropout 0.1, 718,355 params
       decoder emits 12 constrained tokens = 4 x (op,target,arg) + EOS
       (op in 0..3, target in 0..3, arg in 0..15; invalid tokens masked at every step)
  -> H5-S state core (unchanged): forward(init, predicted_program) -> final 4 register logits
  -> argmax -> predicted final registers (exact all-4-register verifier)
```
- H5-R has source vocab 108 (word/punctuation tokens), output vocab 19 (values 0..15 + PAD/BOS/EOS).
- Model checkpoint size ~2.9 MB (<=20 MB router gate).
- A same-architecture **direct-answer seq2seq baseline** (decoder emits 4 final register values + EOS; bypasses H5-R and H5-S) is included as the no-H5-R/no-H5-S reference only.
- H5-M memory was announced ready by h5-memory but is **not used** here: this task is prompt -> IR routing for a synthetic register machine, with no retrieval/candidate context.

## 2. Data (new synthetic templates; no eval leakage)
- Task: 4 registers (values mod 16), K=4 instructions, ops 0=set, 1=add, 2=xor, 3=sub; uniform random init/program.
- **Training**: 128 outer templates = 8 init formats x 8 connectors x 8 prefixes x 8 suffixes (all 64 init/connector pairs covered), with each instruction's clause style drawn independently from 24 training clause phrasings (6 per op). Online fresh random batches: 6000 steps x batch 256 = 1.536M training examples per seed. No evaluation prompt is loaded for training.
- **Eval splits** (fixed seed 20261220, n=4096 per split, never used in training):
  | split | description | templates |
  |---|---|---|
  | seen | training outer templates, fresh instances | 128 |
  | test_templates | held-out outer templates (new init/connector/prefix/suffix combinations using seen components; training clause-style pool) | 12 |
  | test_paraphrase | held-out paraphrase frames (in_order / steps_labeled connectors; compact / is_list init formats; new combinations; training clause-style pool) | 8 |
  | test_novel_phrasing | held-out frames with **unseen clause word orders** built from words seen in training (e.g. "write V into RT", "set register T to V", "increase register T by V", "xor V into RT", "subtract V from the current RT") | 8 |
- Leakage checks (data_gen.py self-check + generated eval): held-out template IDs disjoint from training; **0 prompt collisions** with train prompts; **0 tokens unseen in training prompts** on all held-out splits (closed vocabulary documented as a limit); template configs disjoint.
- Front-end init parser exact match = 1.000 on every split (all seeds); this parses initial register values only, not program/answer.

## 3. Training
- Host: ship@192.168.2.201 (AMD Radeon AI PRO R9700, ROCm torch 2.14.1), Python `/ship-ai/comfyui/venv/bin/python`.
- H5-R: 3 seeds (20261219/20261220/20261221), 6000 steps, batch 256, AdamW lr 1e-3 cosine with 200-step warmup, weight decay 0.01, grad clip 1.0, dropout 0.1.
- H5-S: existing seed-20261219 checkpoint, not retrained or modified.
- Direct baseline (diagnostic only): one seed 20261219, same architecture/data, 4000 steps, batch 256, lr 1e-3 (still improving when stopped per time budget; treat as an under-trained reference, not a converged baseline).

## 4. Results (n=4096 per split, eval seed 20261220; mean +/- population std over 3 H5-R seeds)
Metrics: **Program exact** = all 12 `(op,target,arg)` tokens exact. **E2E exact** = H5-R -> H5-S final 4 registers exactly match the exact simulator (all 4 registers); H5-S argmax executor.

| split | H5-R program exact | H5-R -> H5-S e2e exact | H5-R -> Python sim exact | H5-S oracle (gt prog) | route off (zero prog) | route random |
|---|---|---|---|---|---|---|
| seen | **0.99984 +/- 0.00023** | **0.99422 +/- 0.00023** | 0.99984 +/- 0.00023 | 0.99438 | 0.00146 | 0.00049 |
| test_templates (held-out templates) | **1.00000 +/- 0** | **0.99365 +/- 0** | 1.00000 +/- 0 | 0.99365 | 0.00073 | 0.00000 |
| test_paraphrase (held-out paraphrase frames) | **1.00000 +/- 0** | **0.99438 +/- 0** | 1.00000 +/- 0 | 0.99438 | 0.00146 | 0.00049 |
| test_novel_phrasing (unseen clause word orders) | **0.87801 +/- 0.08566** | **0.88916 +/- 0.07547** | 0.89372 +/- 0.07588 | 0.99463 | 0.00073 | 0.00000 |

Per-seed detail:
| seed | program seen | program templates | program paraphrase | program novel | e2e seen | e2e templates | e2e paraphrase | e2e novel |
|---|---|---|---|---|---|---|---|---|
| 20261219 | 1.00000 | 1.00000 | 1.00000 | 0.99634 | 0.99438 | 0.99365 | 0.99438 | 0.99170 |
| 20261220 | 1.00000 | 1.00000 | 1.00000 | 0.79639 | 0.99438 | 0.99365 | 0.99438 | 0.81226 |
| 20261221 | 0.99951 | 1.00000 | 1.00000 | 0.84131 | 0.99390 | 0.99365 | 0.99438 | 0.86353 |

Token-level (all splits): target accuracy 1.000 on seen/templates/paraphrase and 0.9992 on novel; arg accuracy 0.99996 / 1.000 / 1.000 / 0.9825; op accuracy 0.99998 / 1.000 / 1.000 / 0.9781; EOS output rate 1.000 everywhere. Novel-phrasing errors are almost entirely **op-token confusions** on the unseen phrase frames; as a result its E2E exact (0.889) is slightly *higher* than its program exact (0.878) because a wrong program can still reach the correct final state by coincidence. Executor agreement on routed programs is 0.9944-0.9949 (H5-S ~99.4-99.5% exact on these 4-step programs).

### Ablations / controls (same eval sets, n=4096)
- **Route-off** (H5-S given zero program `op=0,target=0,arg=0` x4): 0.00-0.15% exact final-register accuracy (chance-level); H5-R is required.
- **Route-random** (H5-S given uniform random program): 0.00-0.05% exact.
- **Oracle program -> H5-S**: 99.37-99.46% exact; this is the H5-S executor ceiling and the dominant error source in the full pipeline.
- **H5-R -> exact Python simulator**: equals program exact on seen/templates/paraphrase; isolates routing quality from H5-S errors.
- **No-H5-R baseline**:
  1. Disabling the router (route-off / route-random above): ~0%.
  2. Direct-answer seq2seq (prompt -> 4 final registers, same architecture, bypasses H5-R and H5-S; 1 seed, 4000 steps, under-trained): exact final-register **0.3752** seen / **0.3784** templates / **0.3784** paraphrase / **0.2288** novel (per-register 0.806 / 0.808 / 0.806 / 0.705). Even this reference does not beat the routed H5-S pipeline; it also degrades much more on unseen phrasing. A longer direct run was still improving when stopped per time budget, so do not treat this as a converged direct baseline.

## 5. Commands
```bash
ssh ship@192.168.2.201
cd /ship-ai/Hydrogen/h5/r
PY=/ship-ai/comfyui/venv/bin/python
$PY data_gen.py                                # data/parser/OOV/leakage self-check
$PY train_h5_r.py --mode program --seed 20261219 --steps 6000 --batch 256 --lr 1e-3 --warmup 200 --eval_every 2000 --eval_n 512 --log_every 1000 --out results/h5_r_seed20261219.pt
$PY train_h5_r.py --mode program --seed 20261220 --steps 6000 --batch 256 --lr 1e-3 --warmup 200 --eval_every 2000 --eval_n 512 --log_every 1000 --out results/h5_r_seed20261220.pt
$PY train_h5_r.py --mode program --seed 20261221 --steps 6000 --batch 256 --lr 1e-3 --warmup 200 --eval_every 2000 --eval_n 512 --log_every 1000 --out results/h5_r_seed20261221.pt
# direct baseline diagnostic (seed 20261219, 4000 steps):
$PY train_h5_r.py --mode direct --seed 20261219 --steps 4000 --batch 256 --lr 1e-3 --warmup 200 --eval_every 1000 --eval_n 512 --log_every 500 --out results/dev3_direct_seed20261219.pt
# final end-to-end evaluation (n=4096 per split):
$PY eval_h5_r.py --program_glob 'results/h5_r_seed*.pt' --direct_ckpts results/dev3_direct_seed20261219.pt --n 4096 --data_seed 20261220 --out results/h5_r_eval.json
```
`run_all.sh` records the reproduction commands (note: its direct-baseline loop uses 12000 steps for a future converged run; the reported diagnostic checkpoint is the 4000-step `dev3_direct_seed20261219.pt`).

## 6. Files
Remote `/ship-ai/Hydrogen/h5/r/` and local `/home/ship-2057/dsh-space/tai/H5/r/`:
- `data_gen.py` — template bank, 4 splits, simulator, init parser, tokenizer, leakage self-check.
- `h5_r_core.py` — H5RSeq2Seq (d=128, 2 enc + 2 dec), constrained decoding.
- `train_h5_r.py` — training for program router and direct-answer baseline.
- `eval_h5_r.py` — H5-R -> H5-S e2e, program/token acc, route off/random/oracle, direct baseline, per-template metrics.
- `run_all.sh` — reproduction script.
- `results/h5_r_seed20261219.pt/.json`, `h5_r_seed20261220.pt/.json`, `h5_r_seed20261221.pt/.json` — final router checkpoints/results.
- `results/h5_r_eval.json`, `logs/h5_r_eval.log` — full final evaluation (all splits/seeds/controls/per-template).
- `results/dev3_direct_seed20261219.pt/.json` — 4000-step direct-answer baseline diagnostic.
- `logs/h5_r_seed*.log` — training logs; `logs/h5_r_eval.log` — eval log.
- `H5_R_RESULTS.md` — this report.

## 7. Limits / what is NOT built
- **Synthetic closed-vocabulary English grammar only**: fixed 4 registers (0..15), K=4, 4 ops, 8 init/connector frames and clause phrasings. Held-out splits are compositional/paraphrase OOD within this grammar; not open-domain natural language, not free chat, no real user prompts. All held-out tokens were seen in training (0 OOV); truly unseen words/lexical items are untested.
- **Novel clause word orders are not fully solved**: seed variance on `test_novel_phrasing` is large (program exact 79.6-99.6%, mean 87.8%); errors are op-token confusions on unseen phrase frames. Held-out full templates and paraphrase frames are effectively solved (100% program exact across all 3 seeds).
- **Init parsing is a deterministic regex front-end**, not learned by H5-R; it covers the generated init formats and would fail on arbitrary natural-language init phrasing. The router itself only emits the program. No direct LLM/answer path is used.
- **H5-S executor ceiling**: ~99.4% exact all-register on these K=4 programs (H5-S itself fails at long K=16 per H5-S report). Full-pipeline E2E is therefore capped near 99.4% even with a perfect router.
- **Direct baseline is under-trained** (1 seed, 4000 steps; still improving when stopped); no 3-seed direct baseline or converged comparison was completed.
- **H5-M memory not integrated** (not needed for this closed register-routing task; no RAG/retrieval claims).
- No poweroff, no git push, no H3/H4 weights loaded or modified.
