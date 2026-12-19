# Root README correction snippets (for lead/verifier; root README is outside llm-agent write scope)

Frozen authoritative strict numbers (eval-agent, rows 05:20:50-05:21:38Z, max_new=96, in results/eval/*.csv):
- identity_eval 268: base 73.51% (refusal 50.00 / non-refusal 89.38), hc 76.87% (53.70 / 92.50), hc_rand 82.46% (82.41 / 82.50), nomem 61.19% (19.44 / 89.38); H2 base/hc/hc_rand 25.37 / 29.10 / 20.90%.
- Target >80% STRICT: FAIL for base and hc; PASS only hc_rand. Loose gold-keyword-assisted variant (earlier max_new~160): 84.70 / 84.70 / 82.84 / 63.43% (refusal 76.85 / 73.15 / 83.33 / 25.00) — sensitivity only, NOT official.
- llm-agent harness (lenient keyword-OR rubric, max_new 96/256/320): 86.57 / 85.45 / 82.84 / 63.81% (PASS all three); runtime Go h2cli (max_new=64, strict): hc 79.85% (refusal 61.11, non-refusal 92.5) FAIL-marginal.
- Sensitivity: max_new 96 vs 160 (strict hc refusal 53.70 -> 73.15) and refusal rubric; non-refusal stable (89.4 / 92.5 / 82.5).
- Paraphrase 106: base 79.25 / hc 80.19 / hc_rand 79.25 / nomem 59.43; perturb 38: 86.84 / 94.74 / 89.47 / 65.79.
- IR 179 strict: base valid 94.4 / intent 57.0 / field 55.8; hc 95.5 / 57.5 / 57.0; hc_rand 84.9 / 46.9 / 48.7; nomem 92.2 / 53.1 / 51.2; H2 93.3 / 65.4 / 68.6, 92.2 / 65.9 / 67.6, 88.3 / 72.6 / 69.7. IR below H2 both harnesses (robust negative).
- Code strict: PH 200 pass-all base 17.0% (34/200; tested 34 of 143), hc 18.5% (37/200; 37 of 100), hc_rand 21.0% (42/200; 42 of 170), nomem 9.0% (18/200; 18 of 146); unit micro 25.03 / 39.40 / 26.12 / 14.52%; compile 71.5 / 50.0 / 85.0 / 73.0%; FD 0% all (compile 56.7 / 33.3 / 79.3 / 32.0); paraphrase 16 pass 0; H2 0%.

Suggested root README edits (apply in root README):
1) §8 line 8: replace the identity bullet with:
   '- **Identity target >80% (frozen official strict, eval-agent max_new=96):** v3 held-out identity (268) base **73.51%** (refusal 50.00 / non-refusal 89.38), hc **76.87%** (53.70 / 92.50), hc_rand **82.46%** (82.41 / 82.50), nomem **61.19%** (19.44 / 89.38); H2 same-harness base/hc/hc_rand 25.37/29.10/20.90%. **Strict target >80%: PASS only hc_rand; base/hc FAIL.** Sensitivity: loose gold-keyword-assisted variant (earlier max_new~160) 84.70/84.70/82.84/63.43; llm-agent harness 86.57/85.45/82.84/63.81 (PASS all three); runtime Go h2cli (max_new=64 strict) hc 79.85% (FAIL-marginal). Strict refusal recall is max_new/rubric-sensitive (96 vs 160: hc 53.7 vs 73.2); non-refusal stable (89.4/92.5/82.5). Dialogue 84.82/73.21/75.00/75.00% (H2 58.04-60.71). Paraphrase 79.25/80.19/79.25/59.43; perturb 86.84/94.74/89.47/65.79.'
2) §13 v3 line: change 'v3 oversample 1.5 + 1500 步 → 85.07/85.45' to 'v3 oversample 1.5 + 1500 步 → (base step-1500 re-export 711c3139) llm harness 86.57/85.45/82.84; frozen strict 73.51/76.87/82.46; only hc_rand strict PASS'. Note base model was re-exported at step 1500 (sha 711c3139…; old 824dbe8b step-1400 archived).
3) §47/48/77 identity blocks: remove 84.70/84.70/82.84/63.43 as 'official'; use frozen strict 73.51/76.87/82.46/61.19 and label loose 84.70... as sensitivity; llm harness 86.57/85.45/82.84/63.81 as supplementary; target PASS only hc_rand strict.
4) §69 runtime bullet: runtime 79.85% is below 80 marginally (max_new=64, strict); keep boundary disclosure, align wording with strict target FAIL for hc.
5) §76/§87: verdict should state strict target >80% PASS only hc_rand; base/hc below strict target (with sensitivity/alternate harnesses); IR negative; code PH >0; FD 0; hypercube no stable gain; no blockers otherwise.

Exact frozen rows/hashes: results/eval/{identity,ir,code,code_by_set,main}.csv + manifest.json; llm_train/README.md §0/§7.1/§8; RAG_SPEC.md 'Evaluation authority'. Root README is lead/verifier-owned; llm-agent did not edit it.