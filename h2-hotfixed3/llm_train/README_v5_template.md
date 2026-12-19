# H2-hotfixed3 — Balanced/Complex main model + execution layer (v5)

Owner: llm-agent. Scope: @@BT@@h2-hotfixed3/llm_train/**@@BT@@, @@BT@@models/tinyllm_hotfix3_*@@BT@@, @@BT@@results/llm/**@@BT@@. AGPL-3.0-or-later;
end side Go-only. hotfixed2 artifacts untouched. Identity model retained separately: v4 hc_rand 0cfd5fe1 (hotfixed2).

## 0. TL;DR

{{V5_TLDR}}

## 1. What changed vs hotfixed2/v4

- STOP identity specialization: balanced sampler targets identity 14%, dialogue 11%, IR 27%, code 27.5%, memory 12.5%,
  long_context 8% (epoch 14,000); identity_oversample=1.0/refusal_oversample=1.0 (no 3.0); identity_short_only=true;
  identity rows subsampled (no identity oversampling). Raw teacher identity share 33% only in data_raw; trainer target 14%.
- No name-adaptation augmentation; code = teacher + FD train + code_synth; synth IR 3,000 train-only; canonical short-refusal
  variants (2 per refusal row) retained; memory/long/dialogue rows included in SFT.
- Curriculum via @@BT@@init_from@@BT@@: stage1 IR+code only (50/50, epoch 8,000, 1,200 steps) -> stage2 balanced full mix
  (1,600 steps, fresh optimizer, init_from runs/h3_<name>_s1/last.pt); total 2,800 optimizer steps, bs16×ga2, early_stop=0,
  best.pt=final. Variants base/hc/hc_rand/nomem (hypercube ablations).
- Execution layer (separate from raw metrics): deterministic code function-name rename/repair (postprocess.py; prompt-derived
  entrypoint only, fence strip, first-def rename, body-only signature prepend, compile trim) and IR fallback to H2 hc
  (h2_base/models/tinyllm_hc.h2m) when Balanced raw IR valid<0.92 or intent<0.65; RAG/random/summary/broken ablations.
- Selection rule (pre-registered, authoritative): balanced_scorecard composite (identity excluded):
  0.30*IR_score+0.30*Code_score+0.20*Memory_score+0.20*Dialogue_score; detailed formula in results/llm/balanced_scorecard.json;
  lead bucket rule reported as sensitivity only.

## 2. Data / index

{{V5_DATA}}

## 3. Training mix / curriculum

{{V5_TRAIN}}

## 4. Models / hashes

{{V5_MODELS}}

## 5. Evaluation (official eval-agent rows authoritative; llm-agent harness supplementary)

{{V5_EVAL}}

## 6. Execution layer

{{V5_EXEC}}

## 7. Ablations / runtime / trials

{{V5_ABL}}

## 8. Honest verdict and limitations

{{V5_VERDICT}}

## 9. Reproduce

```bash
cd /ship-ai/Hydrogen/h2-hotfixed3/llm_train
PY=/ship-ai/rongqing/shared/pyenv-vllm/bin/python
bash final_pipeline_h3.sh
bash train_h3.sh base,hc hc_rand,nomem
bash export_h3.sh
bash eval_h3.sh
$PY make_scorecard.py
# per-model execution layer:
$PY eval_exec.py --tag hotfix3_hc_rand_rag --ir-tag hotfix3_hc_rand_rag --ir-fallback-tag h2_hc_plain \
   --extra-sets 'code_eval_promptheldout_renamed.jsonl:../eval/data:hotfix3_hc_rand_renamed,code_eval_funcdisjoint_renamed.jsonl:../eval/data:hotfix3_hc_rand_renamed'
```

## 10. Compliance
{{V5_COMPLIANCE}}
