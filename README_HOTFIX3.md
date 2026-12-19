# Hydrogen H2-hotfixed3 — 停止身份特化，平衡复杂任务与超立方执行层

> 远程 `/ship-ai/Hydrogen/h2-hotfixed3/`；本地 `/home/ship-2057/项目-未知/Hydrogen/h2-hotfixed3/`；不覆盖 H1/H2/H2-hotfixed/H2-hotfixed2；AGPL-3.0；教师 Qwen4-35B 仅数据源。
> **独立验证：PARTIAL PASS（0 未披露阻塞）**：P0 身份模型保留 / P1 数据 / P3 试吃 / P4 端侧 / P5 保护 PASS；**P2 部分**：IR PASS、code PH PASS、FD>0 仅经执行层、**dialogue raw FAIL (62.50%)**、**memory RAG-on FAIL (0)**。Balanced=**hc `08c9401a`**；APK 内嵌 hc；identity v4 `0cfd5fe1` 独立保留不内嵌。

## 0. TL;DR（官方 eval-agent 09:09Z + 09:22 runtime 复检；verify REPORT 09:24Z）

| 目标 | Balanced hc（发布） | 对照/回退 | 判定 |
|---|---|---|---|
| IR valid / intent / field | **97.21 / 93.85 / 81.69%** | H2 hc 92.18/65.92/67.55；base 99.44/94.97；hc_rand 96.65/91.62 | **PASS（超过 H2；无需回退）** |
| code PH compile / pass-all | **98.5 / 98.5%** | base 100/98.5；hc_rand 100/99.5；v4 hc_rand 9.5/0 | **PASS** |
| code FD all-pass | raw 0；**exec-rename 8.67%（13/150）** | base 6.0%（9/150）；hc_rand 8.67%；nomem 1.33%；v4 0 | **PASS via execution layer**（raw FAIL 披露） |
| dialogue (112) | **62.50%** | base 53.57；hc_rand 53.57；v3 hc_rand h3 72.32 / old-index **75.0** | **FAIL**；回退路由 old-index 75.0 单列（mixed policy） |
| memory_eval (110) | **RAG-on 0/0/0/0** | nomem ablation JSON 1.0/selection_hit 50.9%/answer 9.1% | **FAIL**；RAG 伤 JSON 格式，RAG-off 反升（RAG-off 掉点不成立） |
| identity strict（separate） | hc 86.94%（base 87.31；hc_rand 87.69；nomem 81.34） | **v4 hc_rand `0cfd5fe1` frozen 87.69/Go 87.69 独立保留**；h3 索引重评 85.82 | 不作 Balanced 87.69 宣称 |

- **选型**：预注册加权公式（llm 07:40，权威；lead 07:43 bucket=敏感性；nomem=无记忆消融，08:50 排除发布候选；identity 排除）→ composite_raw **hc 0.610136 > base 0.596998 > hc_rand 0.590104**；+exec hc 0.617939；bucket 敏感性 hc 0.70412 > base 0.69296 > hc_rand 0.68268 → **rules_agree=true；Balanced=hc `08c9401a`**（`tinyllm_hotfix3_balanced.h2m` 同 sha）。
- **评分 bug/翻转史（披露）**：PH `pass_all_rate` 字符串/整数 bug=0 + Memory=None → 09:04 草稿选 base；09:07 修正 PH pass_all=test_pass_rate（98.5）且 memory=0 → hc；copy hc→base(09:05:24)→hc(09:07:22)；**公式未改，仅修 bug**；eval 重新审计 PASS 50/0、check_final PASS 235/0。
- **P0 身份独立**：v4 hc_rand `0cfd5fe1`（frozen 87.69 strict+Go 87.69）保留；v4 base `d06c7dae`（h3 重评 78.73）保留；Balanced identity 86.94 separate，不混报。
- **GitHub**：H2-hotfixed2 已 push main `9613e8e`+docs `789fcb2`，tag `v0.2.2-h2-hotfixed2`→`9613e8e`；**Release/Pre-release 未创建**（无 gh/token；POST 401；GET tag release 404；APK 未上传）。**H2-hotfixed3 未 push GitHub**（本轮仅本地/远程交付）。

## 1. 数据（7,708；containment 0；identity 不补）

- 冻结 08:00:38Z：`teacher_train` 6,647 `9716e754…` / val 552 `4f9a868e…` / test 509 `cd77d8ab…` / all **7,708** `9aa4ada8…`；**identity 2,661（baseline 2,662 减 1；未 top-up）**；dialogue 443（新 task：multi_turn/general_chat/qa/roleplay）；IR 1,773（+692，15 intents）；code 1,604（+669，40 新 FD 家族）；memory 957（+556）；long 270（+150，timebox 截断；基线 120）；`lead_identity` 47；`code_fd_train` **850**（562+288，0 overlap val/test/eval）；`code_train_synth` 1,587；baseline_hotfixed2 5,199 完整保留。
- containment 0：raw-all-incl-short + compact + token3 + qline/ids/answers + val/test（current+hotfixed2/hotfixed1 baseline）+ code_fd 0 overlap；eval 集字节不变（268/112/179/110/200/150）+ renamed probes（200/150）；55 containment + 11 split 删除；`verify_hf3` ok=true/0 errors；teacher 1,604/1,604 tests pass；FD 850 refs pass。
- 诚实：long 仅 +150，总 7,708 达 7k–10k 下限，低于 7,900–8,300 计划；top-up raw 2,584 / kept 2,510；teacher valve 无新 refs（eval 缓存 120）。

## 2. Balanced 训练（无 identity 特化；课程；无 nameaug）

- **Loaded mix（stage2，14,000）**：identity **1,960 (14.0%)**、dialogue 1,540 (11.0%)、IR 3,780 (27.0%)、code 3,850 (27.5%)、memory 1,750 (12.5%)、long 1,120 (8.0%)；identity_oversample=**1.0**、refusal=1.0（不再 3.0）；identity_short_only、934 short-refusal 变体；raw data_raw identity 3,281/12,990=25.3% 但 trainer 采样 14.0%。
- **课程**：stage1 8,000=IR 4,000+code 4,000（1200 步）→ stage2 14,000 全混合（1600 步，`init_from` stage1 last.pt）；总 2800 步、bs16×ga2、early_stop=0、lr 1e-3→1e-4（s1）/8e-4→5e-5（s2）、max_seq 1024、K=3/C=600、seed 20261225；无 code nameaug。
- 变体：base `34ba5189`、hc `08c9401a`、hc_rand `33eff960`、nomem `7a1061b2`；均 21.37–21.46M、H2M1、从零。
- Balanced 未再走 44% identity/3.0 oversample：仍取得 IR/PH/FD（exec）/memory 格式与 identity 86.94；**dialogue 未恢复**；**RAG-on memory 0**（RAG context 致 JSON 崩坏；nomem RAG-off JSON 100%）。

## 3. 超立方执行层与消融

- **LLM 执行层（hc）**：composite 0.6101 > **no_exec=base 0.5970**（-0.0131）> **random_routing=hc_rand 0.5901**（-0.0200）→ no_exec/random 掉点成立；RAG off/random/summary(new idx)/broken(new idx)/permute/sparse(derived idx) 见 `results/eval/README.md §0f` 与 `results/eval/llm_rag_ablations/`。
- **Image H2 r2（image-only 标注）**：full/no_exec/random_routing/cell_shuffled_routing/permute_memory/sparse/broken_compress；canonical H2 r2 18.2107；**cell_shuffled/permute_memory/sparse 仅 image H2**；LLM 侧用 no_exec/random + RAG permute/sparse 对应。
- **符号执行层（code）**：函数名 rename/repair；PH raw 98.5→+repair 97.5（PH 用 raw）；FD raw 0→**+repair 13/150=8.67%**（base 9/150=6.0；hc_rand 13/150）；PH-renamed raw 0→exec 95–96%；FD-renamed exec 6.7–8.0%；Go `-code-rename` 与 Python 8/8；运行时快照 PH 39/39、FD 0/39→2/39。
- **IR 回退**：不触发（Balanced hc 97.21/93.85 > H2 92.18/65.92）。
- **dialogue 回退**：v3 hc_rand 48673b92 → h3 索引 72.32 / old-index **75.0**；mixed policy 单列；raw 62.50 FAIL。
- **memory 回退**：nomem（RAG-off）JSON 1.0/selection_hit 0.5091/answer 0.0909；**与 RAG-on 0 相反**：RAG 伤 memory 格式；raw FAIL；RAG-off 掉点不成立（反向）披露；nomem 不参与发布。

## 4. 试吃（222 行 = 122 旧 + 100 新；无 evolution）

- **222 行 = 旧 122（108 LLM hotfixed1 数据 + 14 image round1，archive_r2 保留）+ 新 100 LLM gen0（v5 balanced）**；100 新：94 completed + 6 early_stopped；0 failed；OOM=0；**evolution SKIPPED（0 evo）**；LLM 总计 208 + image 14；`trials.csv` 711,787 B sha **`25b972e7eb6d9c8b2074d108779b756729693c14737fb9f4ee7102c51bec6485`**；`best_config.json` `053028b1…`；README `550bc772…`；`summary.json` `26cbe2a6…`；configs==config_used 222/222；100/100 ckpt/proxy_preds/ablation_preds/buckets。
- 新 100 数据：v5_balanced data_raw train `641bd743…`（12,990）/val `cafbd54e…`（552）/tokenizer `3be2e6ef…`/index `fe6ab3c1…`；旧 122 为 hotfixed1 数据，**不可比**。
- 选择：**primary = task_composite**（5 桶等权含 identity；非 val loss 单选），预注册加权 proxy 映射另列（identity 排除）；**best by task_composite=`llm_r3_g0_056` 0.2850**（T4/content，k=6/C600，lr1.34e-3，400 微步，balanced 18/11/25/26/13/7）；**best by pre-reg proxy=`llm_r3_g0_001` 0.2130**（leadmix refiner sensitivity anchor）；pre-reg base-T0 anchor g0_000 task comp 0.250 / proxy 0.1945；bucket leaders：identity g0_041 .90、dialogue g0_083 .875、IR/code g0_001 .50/.25、memory 全 0（预算内，如实）。
- 消融（n=100，Δ=full-ablated）：no_refiner 平均 **-0.0115**（37正/46负/17零）；random_routing **-0.0095**（38/42/20）；**no_rag +0.1013**（78正/8零/14负）→ RAG 明显有用；refiner/random 在 75–150 opt steps 无稳定收益；与正式 eval no_exec/random 掉点互补。
- **trial-best/发布**：Balanced 用预注册 hc；trial-best（g0_056）**未重训/未用于发布**，held-out official eval **UNRUN**；trial proxy 与 official eval composite 不混用；**trial-best 与预注册脱节未完全解决（如实）**。

## 5. 端侧与发布

- APK `android/dist/hydrogen-h2-hotfix3-debug.apk` **106,886,570 B sha `9238366f3bfec1619db6a7e1c891402249ce470fdade4a551e83a27ea1799397`**；`org.hydrogen.h2.hotfix3` 1.0-h2-hotfix3（versionCode 4）；零权限/无 INTERNET；内嵌 **Balanced hc `08c9401a`** + index `fe6ab3c1` + h1_128 `fb015840` + libh2cli `a000523f`/`f0a7a4e1` + libh1cli；`-code-rename` 可选。runtime_summary `592bb8c0…`（42 行）；runtime README `f164241e…`；parity `701a527e…`；emulator `eb1b19b8…`。
- Go strict identity 268@96：**hc 86.94%**（ref 83.33/nonref 89.38）、**base 87.31%**（85.19/88.75）= Python 精确；hc_rand/nomem Go strict UNRUN（llm 87.69/81.34）；**Balanced identity 独立报告，不作 87.69 宣称**；Identity-Target v4 `0cfd5fe1` 87.69/Go 87.69 保留独立（不内嵌）。
- Go/Python parity：hc RAG-on 10p / RAG-off 10p PASS；rp/stop 30/30（ids/gen/len；text 22/30 U+FFFD policy，默认 off）；RAG prompt 9/9、rag_golden 9/9（fe6ab3c1）；code rename 8/8；emulator 离线 API34 7/7 与 host 一致、selfcheck 25/25。
- Orange Pi AIPro 真机（hc）：selfcheck 25/25；**decode 28.20 ms/tok（t4）/43.41（t1）**、prefill 86.17ms、RSS 179,960KB；RAG cold query 176.2ms；image PNG `14ecbf8d…`；runtime code 样本 PH 39/39（raw/renamed）、FD 0/39→renamed 2/39；**NPU UNRUN**（无 sudo/CANN/torch；npu-smi 310B4 Alarm 74C）——`results/arm64/`。
- 真机 Android 手机/arm64-v8a/API26–33、能耗/热/盲评：UNRUN；无 Python/PyTorch/在线 API；H1 图像保留；APK+模型/索引 <0.75GB；旧 hotfixed2 未改；hotfixed3 未 push GitHub。

## 6. 独立验证

- **`verify/REPORT.md` 37,303 B sha `20eb3deeeb00db26c4d55cdd023fc6e8a6c7bc2d7b426557c0f263bce0eef1f5`**；`verify/out/final_hashes_hotfixed3.txt`（183 行，0 MISSING；其 sha 以该文件/最终 MANIFEST 为准，避免循环引用）；旧 h2-hotfixed2 REPORT `572be574…`/MANIFEST `66eae8ca`/README `04f0bdf4` 未改。
- 裁决 **PARTIAL PASS**（0 未披露阻塞）：**P0/P1/P3/P4/P5 PASS**；**P2 部分**：IR PASS、PH PASS、FD>0 仅经 exec、dialogue 62.50 FAIL、memory 0/0/0/0 FAIL；identity 独立 86.94 不宣称 87；**Balanced=hc 08c9401a**；pre-reg composite hc .610136>base .596998>hc_rand .590104（+exec .617939/.602398/.597907）；lead-bucket hc .70412>base .69296>hc_rand .68268；rules_agree=true；APK 9238366f 内嵌 hc；trials 222（122+100，evo skip）。
- 独立复算：identity 72/75 exact（+3 paraphrase micro-diff）；IR/code/memory/exec/ablation/balanced 一致；protected final issues=[]（h2hf2 2,926 文件/verify 116 =0 changed；h2hf1/H2/teacher/shared/llama.cpp 未改）；scoring-bug/base-draft/copy-flip/candidate-exclusion/evo-skip/data-7,708-below-8k/long-cap 全披露。

## 7. UNRUN / 边界

- 100k+ 数据；350 t/s；MTP；>2048 ctx；真实 Android 手机/arm64-v8a/API26–33；Orange Pi NPU（无 sudo/CANN）；能耗/热/长稳；人工盲评；LPIPS/CLIP；trial 配置 held-out eval；teacher 全量 refs（仅缓存 120）；通用聊天/代码 SOTA；**dialogue raw FAIL、memory RAG-on FAIL、memory RAG-off 反升**；v4 身份模型 h3 索引重评 85.82（frozen 87.69 保留旧索引）；v5 hc_rand/nomem Go strict；full 200/150 runtime（样本 40+40）；memory_eval runtime scoring；real Android/NPU/thermal。

## 8. 复现命令（摘要）

```bash
# 数据：data/scripts_hf3/gen_hotfixed3.py + build_hf3.py（08:00:38Z freeze）
# 索引：memory/scripts/snapshot_and_build.sh（h2_hotfixed3_rag_raw fe6ab3c1）
# Balanced：llm_train/final_pipeline_h3.sh + train_h3.sh + export；scorecard
# 评测：eval/scripts/p1_run_hotfixed3.sh；audit/check_final
# 执行层：llm_train/postprocess.py + infer -code-rename；eval_exec
# 试吃：trial_runner/worker_train_trial_r3.py（task_composite；100 new）
# 端侧：android/scripts/...（hotfix3）；Orange Pi；NPU UNRUN
# 验证：verify/REPORT.md + verify/scripts
```

## 9. 文件索引

| 路径 | 内容 |
|---|---|
| `DESIGN_HOTFIX3.md` | 本轮设计/选型/负结果 |
| `data/` | teacher 7,708 + baseline_hotfixed2 + code_fd 850 + eval + guard |
| `memory/` | canonical index `fe6ab3c1…` + summary/broken + corpus 8,648 + guard |
| `llm_train/` | README_v5/RAG_SPEC_v5、configs、postprocess、exec |
| `models/` | `tinyllm_hotfix3_{base,hc,hc_rand,nomem}.h2m` + balanced copy + v4/v3 |
| `results/eval/` | 官方 rows/scorecard/README/audit/check/fallback/frozen_manifest |
| `results/trials/` | 222 行 trials/README/best_config/summary |
| `results/runtime/`、`results/arm64/` | Go/APK/Orange Pi/NPU UNRUN |
| `results/memory/` | retrieval/ablations/memory coverage/guard |
| `verify/REPORT.md` | 独立验证（PARTIAL PASS） |
| `android/dist/hydrogen-h2-hotfix3-debug.apk` | APK（内嵌 Balanced hc 08c9401a） |