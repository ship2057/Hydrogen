# Hydrogen H2-hotfixed3 v0.2.3 (Experimental, PARTIAL PASS)

> **Verifier: PARTIAL PASS**（0 undisclosed blockers）. Balanced/Complex 主模型 = `tinyllm_hotfix3_hc` (`08c9401a…`, copy `tinyllm_hotfix3_balanced.h2m`); 身份模型 v4 `0cfd5fe1…` 独立保留，不内嵌。

## Architecture (plain truth)

- **Balanced / code PH 98.5 链路 = 端侧小自回归 Transformer LLM，不是超立方体直接生成。** H2M1 权重 21,457,921 参数：6 层 causal Transformer、d_model 512、8 heads、vocab 4096、RoPE/RMSNorm/SwiGLU；从零训练；Go `h2cli`/`internal/llm` 实现 causal MHA/RoPE/SwiGLU；Python 仅训练/评测。
- **超立方执行层 = 可选 token-level Q3 refiner**（8 nodes、T=4、content/random routing；`hc` 变体）。code PH 98.5% 在 base/T0、no_exec=base 上同样为 98.5% → **高分来自 LLM+RAG，不是超立方**；hypercube 的作用见消融（composite 0.6101 vs no_exec 0.5970 / random 0.5901）。
- **图像 H1** 才是独立超立方图像引擎（H2 r2 18.2107 保留）；LLM 侧不是“三态超立方体”直接生成。
- `MANIFEST.json`/`REPORT.md` 的推理依赖明确包含 Transformer/自回归模块：`llm_train/model.py`、`infer/internal/llm/engine.go`（causal MHA/RoPE/SwiGLU）、H2M1 解析；无端侧 PyTorch/Python/在线 API。

## Official results (eval-agent frozen 09:09Z; verify 20eb3dee)

- **IR**: valid **97.21%** / intent **93.85%** / field 81.69%（base 99.44/94.97；hc_rand 96.65/91.62；H2 hc 92.18/65.92）→ **PASS，超过 H2；无需回退**。
- **Code PH**: compile **98.5%** / pass-all **98.5%**（base 100/98.5；hc_rand 100/99.5）→ **PASS**。
- **Code FD**: raw all-pass 0；**execution-layer rename 8.67%（13/150）**（base 6.0%；hc_rand 8.67%）→ **PASS via execution layer；raw FAIL 披露**。
- **Dialogue**: raw **62.50%**（base 53.57/hc_rand 53.57/nomem 65.18）→ **FAIL**；v3 hc_rand fallback h3-index 72.32 / old-index 75.0（mixed policy 单列）。
- **memory_eval**: RAG-on **0/0/0/0** → **FAIL**；nomem（RAG-off）JSON 1.0 / selection_hit 50.9% / answer 9.1%；**RAG 伤 JSON 格式，RAG-off 反升**（RAG-off 掉点不成立，披露）。
- **Identity (separate)**: Balanced hc 86.94%（base 87.31；hc_rand 87.69；nomem 81.34）；v4 hc_rand `0cfd5fe1` frozen 87.69 strict/Go 87.69 保留独立；不作 Balanced 87.69 宣称。

## Selection / bug history

- Pre-registered formula (identity excluded; candidates base/hc/hc_rand RAG-on; nomem ablation only): hc 0.610136 > base 0.596998 > hc_rand 0.590104; +exec hc 0.617939; lead-bucket hc 0.70412; **rules_agree=true** → Balanced = hc `08c9401a`.  
- Disclosed: PH `pass_all_rate` bug=0 + Memory=None caused 09:04 draft selecting base; fixed 09:07 (PH pass_all=test_pass_rate 98.5; memory=0) → hc; copy hc→base→hc; formula unchanged. nomem excluded at 08:50 (RAG/memory architecture; history disclosed).

## Data / training / ablations / trials

- Data **7,708** (train 6,647/val 552/test 509): identity 2,661 **not topped up**, dialogue 443, IR 1,773, code 1,604, memory 957, long 270 (timebox; below +400 aspiration; total below 8k); lead 47, code_fd 850, synth 1,587; containment **0**; baseline 5,199 preserved.
- Curriculum: stage1 8,000 = IR 4,000 + code 4,000 (1200 steps) → stage2 14,000 = identity 14.0% / dialogue 11% / IR 27% / code 27.5% / memory 12.5% / long 8% (1600 steps); **identity_oversample=1.0 (no 3.0)**; no nameaug; early_stop=0; 2800 steps.
- Hypercube: LLM hc 0.6101 > no_exec=base 0.5970 > random_routing=hc_rand 0.5901 (drop); image H2 r2 cell_shuffled/permute_memory/sparse (image-only); RAG off/random/summary/broken/permute/sparse in eval README §0f.
- Trials **222** = carried 122 (108 LLM hotfixed1 + 14 image) + new 100 LLM gen0 on v5_balanced; evolution skipped (0); task_composite primary (not val loss); best g0_056 0.2850 / pre-reg proxy g0_001 0.2130; trial-best not retrained/used for release; held-out eval UNRUN; data versions recorded.  
- Trial ablations (n=100): no_refiner −0.0115, random_routing −0.0095, **no_rag +0.1013** (RAG matters).

## Runtime / APK / Orange Pi

- APK `hydrogen-h2-hotfix3-debug.apk` **106,886,570 B sha `9238366f3bfec1619db6a7e1c891402249ce470fdade4a551e83a27ea1799397`**；org.hydrogen.h2.hotfix3；零权限/无 INTERNET；内嵌 hc `08c9401a` + index `fe6ab3c1` + h1_128；`-code-rename` 可选。
- Go strict identity 268@96: hc 86.94 / base 87.31 (= Python); RAG prompt 9/9, golden 9/9, rp/stop 30/30, rename 8/8; emulator offline 7/7; Orange Pi PASS (28.20 ms/tok t4, 43.41 t1, RSS 179,960KB, image 14ecbf8d…); **NPU UNRUN** (no sudo/CANN/torch); real Android/arm64/API26-33/thermal UNRUN.

## Memory RAG-on 0 — root cause (explicit)

- **Not hypercube/architecture incompatibility; it is prompt/format + training-regime conflict.** RAG aug template = `Context:\n[1]…\n\nQuestion: <memory prompt>\nAnswer:`; memory_eval asks `只输出 JSON:{...}`. hc trained with K=3/C=600 RAG context; with RAG-on it follows context/answer style and breaks JSON; **hc RAG-off also 0** (OOD without context); **nomem trained with retrieval_k=0** produces JSON 100%/selection 50.9%/answer 9.1%. So the model *can* do JSON; RAG context injection + template + tiny instruction-following causes the 0. Fix next round: task-aware memory JSON mode (no RAG or JSON-constrained decode), or train memory with RAG contexts; not a hypercube limit.
- Dialogue raw 62.5 also format/instruction sensitivity; not architecture-level.

## Verification / License / Publish status

- Independent verify: **PARTIAL PASS** (P0/P1/P3/P4/P5 PASS; P2 partial: IR PASS, PH PASS, FD only exec, dialogue/memory FAIL); verify/REPORT.md sha `20eb3deeeb00db26c4d55cdd023fc6e8a6c7bc2d7b426557c0f263bce0eef1f5`; final_hashes `b1ea6b00402e918442fad45909576e21b9e6ff98b32e121d27777b1673a79536`; MANIFEST `02a4a80472fb731b749af810…` (115/115).
- **AGPL-3.0**; closed-source commercial use requires commercial license. Teacher Qwen4-35B data source only; no teacher weights packaged/fine-tuned; end side no Python/PyTorch/online API.
- **Publish status (2026-12-19T09:50:41Z):** main pushed **`a675b583580b0319226c86dd039914c205822e5c395c36852997ba8c2ae75028`**; annotated tag **`v0.2.3-h2-hotfixed3`** (`aeb5cc3b…` → `a675b58`) pushed; `git ls-remote` verified.
- **Release/Pre-release NOT created:** no `gh`, no `GH_TOKEN`/`GITHUB_TOKEN` on host (checked 09:50Z); unauthenticated `POST /repos/ship2057/Hydrogen/releases` returned **401 Requires authentication**; `GET /releases/tags/v0.2.3-h2-hotfixed3` returned **404**. **APK not uploaded.** A GitHub PAT cannot be generated by the agent without the account owner's GitHub login/2FA; provide a `repo`-scoped PAT (or run `gh auth login`/web UI) to finish.
- **To finish (maintainer):** GitHub → Releases → Draft a new release → tag `v0.2.3-h2-hotfixed3`, title `Hydrogen H2-hotfixed3 v0.2.3 (Experimental, PARTIAL PASS)`, tick Pre-release, paste this body, upload `h2-hotfixed3/android/dist/hydrogen-h2-hotfix3-debug.apk` (106,886,570 B sha `9238366f…`). Or with a token: `GH_TOKEN=<repo-scoped PAT> gh release create v0.2.3-h2-hotfixed3 <apk> --title "Hydrogen H2-hotfixed3 v0.2.3 (Experimental, PARTIAL PASS)" --notes-file RELEASE_NOTES_HOTFIX3.md --prerelease` (install gh first) / `curl -X POST -H "Authorization: Bearer $GH_TOKEN" ...`.