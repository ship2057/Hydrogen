# H2-hotfixed3 — Balanced/Complex RAG + execution-layer contract (v5)

Owner: llm-agent. Scope: @@BT@@h2-hotfixed3/llm_train/**@@BT@@, @@BT@@models/tinyllm_hotfix3_*@@BT@@, @@BT@@results/llm/**@@BT@@. AGPL-3.0-or-later.
hotfixed2 artifacts untouched. Identity model retained separately: v4 hc_rand 0cfd5fe1 (frozen hotfixed2).

## 1. RAG contract (unchanged from hotfixed2)
- Canonical train-only index: @@BT@@memory/index/h2_hotfixed3_rag_raw.h2mi@@BT@@ (aliases h2_hotfixed3_rag_raw_llm.h2mi / h2_rag_raw_llm.h2mi /
  h2_rag_raw.h2mi); summary @@BT@@h2_hotfixed3_rag_summary.h2mi@@BT@@; broken @@BT@@h2_hotfixed3_rag_broken_compress.h2mi@@BT@@; map
  @@BT@@memory/corpus/hotfixed3/doc_source_map.csv@@BT@@ (source_id=row id); binary @@BT@@memory/bin/h2mem-linux-amd64@@BT@@ sha df675162…
  (fill final shas/counts in §7).
- Template unchanged: @@BT@@Context:\n[1] <path> — <snippet>\n[2] ...\n\nQuestion: <prompt>\nAnswer:@@BT@@; query = prompt verbatim
  (IR = W(u)-wrapped); mode auto; K=3, C=600 for ALL tasks (identity, dialogue, IR, code, memory, long context); self-drop + hit
  sanitize via doc_source_map source_id; guards exclude eval/val/test prompts (incl. renamed code eval sets in eval/data).

## 2. Balanced/Complex training mix (pre-registered)
- No identity specialization: identity_oversample=1.0, refusal_oversample=1.0 (no 3.0); identity_short_only=true; trainer balanced
  sampler target fractions (epoch_size 14,000): identity 0.14 (1,960; SUBsampled, no oversampling), dialogue 0.11 (1,540),
  IR 0.27 (3,780), code 0.275 (3,850), memory 0.125 (1,750), long_context 0.08 (1,120). Raw teacher identity share 33% is
  only in data_raw pools; loaded identity share 14% (audited from logs/configs). No name-adaptation augmentation; code = teacher +
  code_fd_train + code_synth; synth IR 3,000 train-only; canonical short-refusal variants 2 per train refusal row retained.
- Curriculum (init_from): stage1 IR+code only (task_include ['ir','code'], target {ir:0.5, code:0.5}, epoch 8,000, 1,200 steps,
  lr 1e-3→2e-4, warmup 150) -> stage2 full balanced mix (1,600 steps, lr 8e-4→5e-5, warmup 100, init_from
  runs/h3_<name>_s1/last.pt, fresh optimizer/steps); total 2,800 optimizer steps, bs16×grad_accum2, max_seq 1024, early_stop=0
  (best.pt = final cosine checkpoint), seed 20261225. Variants: base (T0), hc (hypercube T=4 content), hc_rand (random routing
  break), nomem (retrieval_k=0).
- Model files: @@BT@@models/tinyllm_hotfix3_{base,hc,hc_rand,nomem}.h2m@@BT@@; chosen Balanced release copy
  @@BT@@models/tinyllm_hotfix3_balanced.h2m@@BT@@ (same sha256 as chosen variant). v4 hc_rand 0cfd5fe1 remains separate identity model.

## 3. Selection rule (AUTHORITATIVE = pre-registered weighted formula; identity excluded)
> **CORRECTION 09:08Z (official):** PH pass_all bug fixed -> pre-reg composite_raw **hc 0.610136 > base 0.596998 > hc_rand 0.590104**;
> +exec hc 0.617939 > base 0.602398 > hc_rand 0.597907; lead-bucket sensitivity hc .70412 > base .69296 > hc_rand .68268;
> **Balanced = hc 08c9401a** (rules_agree=true); preliminary 09:04Z draft (pass_all=0 -> IR tie-break base) superseded;
> no rule change, only bug fix; candidates RAG-on {base,hc,hc_rand}, nomem ablation-only (excluded 08:50Z); memory RAG-on=0 (FAIL disclosed).
> Balanced copy = models/tinyllm_hotfix3_balanced.h2m sha 08c9401a (byte-identical hc); final artifacts updated below.

- @@BT@@composite_raw@@BT@@ = 0.30*IR_score + 0.30*Code_score + 0.20*Memory_score + 0.20*Dialogue_score;
  IR_score = 0.4*IR_valid + 0.4*IR_intent + 0.2*IR_field;
  Code_score = 0.4*PH_compile + 0.3*PH_pass_all + 0.3*FD_pass_all (pass_all = tests_passed_total/200, /150);
  Memory_score = 0.5*retrieval_answer_all + 0.5*compression_required_all; Dialogue_score = dialogue 112 accuracy.
  Tie-break: composite, IR, Code, Dialogue, order base,hc,hc_rand,nomem. Chosen Balanced = argmax among the 4 v5 variants.
  +exec composite reported separately and never used for selection; if +exec would change ranking, flagged.
- Lead 07:43 bucket rule is SENSITIVITY ONLY: buckets {IR valid>=0.92 AND intent>=0.65; PH compile>0.50 AND pass-all>10%
  (= tests_passed_total>20/200); FD tests_passed_total>0; memory_any>0; dialogue>=0.75}; complex_composite = mean(IR_valid,
  IR_intent, PH_pass_all, dialogue_acc, memory_any); memory_any = max(json_valid_rate, selection_hit_rate, answer_all_rate,
  required_all_rate) over 110 memory_eval rows. Scorecard reports both and rules_agree; selection uses pre-reg only.

## 4. Execution layer (separate from raw model metrics)
- Code function-name rename/repair (postprocess.py; deterministic; prompt-derived entrypoint ONLY; no eval ids/answers): strip
  markdown fences; if no top-level def and prompt signature exists prepend signature + indent body; if top-level def(s) exist
  but requested entrypoint is absent, rename ONLY the first top-level def name to entrypoint (word-boundary); compile-validate;
  if compile fails trim trailing non-code lines (max 8). Go @@BT@@-code-rename@@BT@@ subset = first-def rename only (8/8 match
  go_rename_text on rename_vectors_hotfixed3.json sha 1abe9ba5…); Python full repair adds fence/prepend/trim/compile. Runtime
  default off. Reported separately: raw vs +repair for PH, FD, renamed PH/FD.
- IR fallback: if Balanced raw IR valid<0.92 or intent<0.65, route ALL IR rows to H2 hc (h2_base/models/tinyllm_hc.h2m) in the
  execution layer; report Balanced raw IR, H2 fallback IR on the same h3 index/data_raw, and routed IR separately; Balanced
  headline stays raw.
- RAG/random/summary/broken ablations reported both raw and postprocessed where applicable.
- Outputs: @@BT@@results/llm/exec/<tag>_code_repaired_preds.jsonl@@BT@@ ({id,file,response,response_raw,repair{changed,kind,entrypoint,
  compiled}}), @@BT@@<tag>_code_eval_{promptheldout,funcdisjoint}[_renamed]_repair_metrics.json@@BT@@ ({raw, repaired, kinds, rows},
  schema of eval_hotfix.eval_code), @@BT@@<tag>_ir_fallback_metrics.json@@BT@@ ({balanced, fallback, routed, trigger}),
  @@BT@@<tag>_exec_summary.json@@BT@@, @@BT@@exec_summary.csv@@BT@@.

## 5. Evaluation / official rows
- Official = eval-agent P1 rows (@@BT@@results/eval/{identity,ir,code_by_set,memory,main}.csv@@BT@@ + README + manifest); my
  @@BT@@eval_hotfix.py@@BT@@ harness (strict detector mirror) is supplementary; never mixed. Identity reported separately: Balanced own
  identity strict (no 87 claim); v4 hc_rand 0cfd5fe1 retained (frozen 87.69 strict+Go); v4/v3 re-evaluated under h3 index for
  self-contained evidence. Official generation: greedy, r=1.0, no_repeat_ngram=0, stop=[]; max_new identity 96, dialogue 160,
  IR 256, code 320, memory 256. Renamed eval sets: eval/data/code_eval_{promptheldout,funcdisjoint}_renamed.jsonl
  (sha 713304aa…/3f61c289…, eval-agent; oracle-verified).

## 6. Trials (separate)
R3 trials (hypercube-agent) use proxy_task_composite (equal-weight buckets incl identity) for trial selection; anchor g0_000 =
pre-reg Balanced stage2 hyperparams adapted to trial budget (base T0, mix 14/11/27/27.5/12.5/8, identity_short_only, bs8/g4,
single-stage 600 micro); g0_001 = leadmix refiner sensitivity. Trial-best-vs-pre-reg comparison uses the pre-reg weighted formula
mapped to proxies + official eval if Balanced-TrialBest is trained. Trial proxy numbers are never used for Balanced selection.

## 7. Final artifacts / hashes
- Data snapshot (08:00:38Z): teacher_train 6,647 sha 9716e75492ca6f51020aeb2db0353474208e92b5543d4f2738701668348266e0; teacher_val 552 sha 4f9a868e…; teacher_test 509 sha cd77d8ab…; lead_identity 47 sha 5924546e…; code_fd_train 850 sha 8175b5d24748a667e1fb6faba48cc3e11256e59aaf354168d9bdc5a08bc46c85; code_train_synth 1,587 sha 3b7061ca…. Raw composition: identity 2,661, dialogue 443, IR 1,773, code 1,604, memory 957, long_context 270; eval sets unchanged (+ renamed code probes 713304aa…/3f61c289… in eval/data).
- Canonical index: memory/index/h2_hotfixed3_rag_raw.h2mi 7,814,388 B sha fe6ab3c113624f0deaa2d8d73001450a378f85ada2cc0bbacc9df5ec6e399418 (8,648 docs); summary f7840f8c9d43d6bfc4bc52b0db31995078c7346ec3c56f429f2120172d498d3d; broken 0a8e864ca42935baddbfa07025147584717fa78c153dedeab35fe26b9759da9e; map corpus/hotfixed3/doc_source_map.csv ea3453cab376b475296905857d05eeb5c89bb57c3416fe081642d12daec9b9c4; binary df675162…; guard 0 raw-all-short/norm/compact/token3/qline/ids/answers/val-test; 483 drops.
- data_raw v5: train 12,990 sha 641bd7430f2b428c503a5ac96f82c46fdb876a16231e4978cc0cbfe2c6249592 = identity 3,281 (teacher 3,210 incl 934 canonical short-refusal variants + lead 71) + IR 4,533 + code 3,735 (teacher 1,366 + code_fd 782 + code_synth 1,587) + memory 828 + long_context 231 + dialogue 382; val 552 sha cafbd54e…; test 509 sha c73cefac…; tokenizer_hotfix3.json sha 3be2e6ef2c2c99297e334fa776fc4adbcbf61f060acc22b2bc7d2daef13c5a19; guards: synth cap 1035/filter 123, guard_prompt 7, FD entrypoint overlap 0, verification 0/0/0/0/0 (eval_fd_entrypoints=30 informational); hits_guard_dropped 0. NOTE: prepare guard condition fixed (eval_fd_entrypoints count excluded from FAIL check; recheck RC=0, data_raw hashes unchanged, runs/h3_prepare_recheck.log).
- Training (curriculum): stage1 h3_<name>_s1 (IR+code 50/50, 1200 steps) -> stage2 h3_<name>_s2 (balanced 14/11/27/27.5/12.5/8, 1600 steps, init_from s1 last.pt). Loaded stage2: identity 1,960 (14.0%), dialogue 1,540 (11.0%), IR 3,780 (27.0%), code 3,850 (27.5%), memory 1,750 (12.5%), long 1,120 (8.0%) = 14,000. Stage1 epoch 8,000 = IR 4,000 + code 4,000.
- Model files: base 85,537,594 B sha 34ba51898b5f6987a86371cd8ec0e0160711d18298901ed62909a934f0957d0e (weights d4bd5f2e…); hc 85,918,238 B sha 08c9401a629e8dd6cafb1feeef6c74214bf3ae96a6d8b5b9681e5677edb9fb5c (weights f878bb12…); hc_rand 85,918,247 B sha 33eff960ef52e20eee434c8488db9b702c399832659b1fd377f09185c1b152ec (weights 95ecd659…); nomem 85,537,595 B sha 7a1061b23e308ef23a6a4f3227b43cebf464ba1d01abe7c022c1e3001800abe3 (weights 0d9f16ee…); checkpoints runs/h3_<name>_s2/best.pt (h3_checkpoints_sha256.txt); Balanced copy models/tinyllm_hotfix3_balanced.h2m = byte-identical copy of hc (sha 08c9401a…, 85,918,238 B); chosen by corrected pre-reg composite hc 0.610136 > base 0.596998 > hc_rand 0.590104 (rules_agree=true; PH pass_all bug fixed; preliminary base draft superseded).
- Selection/scorecard + official eval rows + execution-layer outputs: results/llm/balanced_scorecard.{json,csv}, results/llm/exec/*, results/eval/* (eval-agent P1); README_v5.md final numbers.

## 8. Compliance
- From-scratch weights only (seed 20261225); no vendor weights; teacher text only; no eval prompt/answer hardcoding.
- Guards: 0 eval/val/test prompt-form overlap incl. raw-all-incl-short (verifier scan), 0 eval-FD entrypoint overlap, index/corpus
  0 leaks, self-drop/hit-sanitize via source_id; execution-layer module deterministic from prompt only; train-only augmentations
  (canonical short refusals) never reference eval rows.
