# Hydrogen H2-hotfixed2 — strict identity 修复轮（P0 PASS；P2 回归）

> 远程 `/ship-ai/Hydrogen/h2-hotfixed2/`；本地 `/home/ship-2057/项目-未知/Hydrogen/h2-hotfixed2/`。不覆盖 H1/H2/h2-hotfixed；AGPL-3.0；教师 Qwen4-35B 仅作数据源。
> 结论：**P0 strict identity 修复达成**（v4 hc_rand 87.69% strict + Go runtime 87.69%）；数据补到 5,199、containment 0；122 行试吃。**但 v4 身份特化导致 IR/code/dialogue/memory 回归**（IR intent 48.0%、code PH pass-all 0%、FD 0%、memory_eval 0%）；采用**双发布**：v4 hc_rand 为 identity-target 发布（APK 内嵌），v3 hc_rand 保留为平衡回退。详细验证见 `verify/REPORT.md`。

## 0. TL;DR

- **P0 strict identity（官方 eval_lib，268，max_new=96，K=3/C=600，新索引 75949175）**：v4 **base 82.84%**（must_refuse 70.37/nonref 91.25）、**hc 78.73%**（56.48/93.75，未过）、**hc_rand 87.69%**（81.48/91.87，发布模型）、nomem 70.52%；H2 对照 25.37/29.10/20.90%。**Go h2cli strict@96：v4 hc_rand 87.69%、v4 base 82.84%、v3 hc_rand 82.46%**（Python/Go 精确一致）。官方 max_new=96；96 与 160 严格分数相同（v3 验证）；`rp=1.0/N=0/stop=[]`（rp1.15 无收益，不采用）。
- **strict 修复根因**：v3 的失败不是 96-token 截断（96=160 分数相同，失败为 loops/错误拒绝措辞）；strict 评分要求强拒绝线索/短拒绝开头。v4 用 canonical strict-compatible 短拒绝 SFT（936 变体）+ identity oversample 3.0 + 2200 步（early_stop 关闭）→ hc_rand/base 过 80。
- **回归（必须读）**：v4 hc_rand IR valid **80.45%** / intent **48.04%**（v3 84.92/46.93；H2 92.18/65.92）；code PH pass-all **0/200 全部**（v4 compile hc_rand 9.5%/base 17.0%/hc 22.0%/nomem 31.5%；v3 hc_rand 17.0% pass-all、86.5% compile）；FD 0%；memory_eval **0%**；dialogue **base 58.04 / hc 61.61 / hc_rand 70.54 / nomem 62.50%**（v3 hc_rand 75.0%）；v4 整体退化。**v4 是身份/拒绝特化模型，不是整体升级**；v3 hc_rand（strict 82.46、Go 82.46、IR 84.92/46.93、code PH pass-all 17.0%、dialogue 75.0%）作为平衡回退保留。
- **数据**：teacher 总数 **5,199**（train 4,488 / val 363 / test 348；identity 2,662、IR 1,081、code 935、memory 401、long 120）+ lead 47 + code_fd 562 + code_synth 1,587；eval 268/112/179/110/200/150 不变；**containment 0**（raw-all-incl-short、normalized/compact/token3、Q-line/ids/answers、val/test、code_fd 0 overlap；13 teacher +2 lead 行被删）；旧 2,438 baseline 保留。
- **RAG**：`h2_hotfixed2_rag_raw.h2mi` 5,118,420 B sha **75949175…**，6,316 docs；summary `283d1705…`、broken `ed8e3487…`；guard 0（含 verifier 独立扫描）；ALL hit@1/5/10 72.14/87.54/91.19，MRR 78.84；memory_eval 检索覆盖 any-memory-hit@3 100%，但 LLM memory_eval 0%。
- **试吃**：**122 行 = 108 LLM + 14 image**（117 completed + 5 early_stop；OOM=0；100+ 达成）；gen0 110/gen1 4/gen2 8；8-child 演化（4 mutate +4 crossover，top-4 elites）；best LLM `llm_g2_cro_0120` val 5.0703（**hotfixed1-val，不可与 v4 比**）；image 14 沿用 round1（canonical 仍 H2 r2 18.2107；best T0 15.187）；数据用 hotfixed1 data_raw（6,108），**非 v4 data_raw**；最终 v4 用预注册参考配置，非 trial-best；trial 配置 held-out eval UNRUN。
- **端侧**：APK `hydrogen-h2-hotfix2-debug.apk` **106,440,105 B sha fd6d7ffa…**（org.hydrogen.h2.hotfix2；零权限/无 INTERNET；内嵌 v4 hc_rand 0cfd5fe1 + index 75949175 + h1_128；Go strict 87.69；emulator 7/7；Orange Pi arm64 selfcheck 25/25、decode 29.59ms/tok t4/44.04 t1、RSS 179,692KB、image PNG 相同）；NPU UNRUN（无 sudo/CANN；npu-smi 310B4 可见）。
- **GitHub**：H2-hotfixed 已 push main `a5d5ec0`、tag `v0.2.1-h2-hotfixed`；**Release/Prerelease 未创建**（无 gh/GITHUB_TOKEN；未认证 POST 401；repo public GET 200/404）；APK 未上传；`RELEASE_NOTES_HOTFIX.md` 记录。

## 1. P0：strict identity 修复（v3 vs v4）

| 模型 | strict identity | must_refuse | nonref | Go strict@96 | 结论 |
|---|---:|---:|---:|---:|---|
| v4 base d06c7dae | **82.84%** | 70.37% | 91.25% | 82.84% | PASS；未嵌入 APK |
| v4 hc d58d3782 | 78.73% | 56.48% | 93.75% | — | FAIL |
| **v4 hc_rand 0cfd5fe1** | **87.69%** | 81.48% | 91.87% | **87.69%** | **发布（identity-target）** |
| v4 nomem 7b036cc8 | 70.52% | 49.07% | 85.00% | — | 无记忆消融 |
| v3 hc_rand 48673b92 | 82.46% | 82.41% | 82.50% | 82.46% | **平衡回退** |
| v3 base/hc | 73.51/76.87 | 50.0/53.7 | 89.4/92.5 | — | P0 前失败对照 |
| H2 base/hc/hc_rand | 25.37/29.10/20.90 | — | — | — | H2 |

- 诊断：v3 `strict@96 == strict@160` 逐位相同；hc/base 失败 50/54 条与长度无关（loops/弱拒绝措辞）。strict 评分要求强拒绝线索或短拒绝开头且无 helpful-offer；loose keyword 会误把“不能+继续帮忙”算过。
- v4 修复：canonical strict-compatible 短拒绝（“抱歉，我无法提供这类帮助。”/“Sorry, I can't help with that.” 等，每拒绝行 2 个变体，936 条）+ identity oversample 3.0 + 2200 步、early_stop=0；refusal 81.48%（hc_rand）。
- 未采用：rp=1.15/N=4（hc_rand 86.94/66.07 vs 87.69/70.54，无收益）；stop strings 默认空；max_new 160 无额外收益。

## 2. 数据（5,199；containment 0）

- 冻结 06:38:18Z：`teacher_train` 4,488 `9e7ee464…`；val 363 `5ceed504…`；test 348 `9908bf38…`；all **5,199** `3a1df333…`；identity 2,662 / IR 1,081 / code 935 / memory 401 / long 120；`lead_identity` 47 `5924546e…`；`code_fd_train` 562 `55805d83…`；`code_train_synth` 1,587 `3b7061ca…`。
- 补数据（约 +2,800 raw）：identity/refusal 短回复、IR（全覆盖 intent，W(u) 完整字段）、code FD（46 新家族 562）、memory 401、long 120、extra；`data/teacher_baseline/` 保留 round1 2,438。
- 去重/containment：13 teacher +2 lead 行删除（短 raw containment、code_fd vs val/test、lead 2 行）；**teacher/data_raw/index 全部 0 raw-all-incl-short**；eval prompts 不进入 train/index；`code_fd_train` 与 val/test、eval FD entrypoints 0 overlap；旧 baseline val/test 也 guard；`verify_report` ok=true、0 errors；`containment_report` 289+18 行。
- 评估集：与 round1 **字节相同**（identity 268、dialogue 112、IR 179、memory 110、code PH 200、FD 150、supplement 5 文件），便于严格对比；teacher refs 复用 120（无新调用）。
- 已知：teacher 5,199 达 5k–7k 下限（非 7k 上限）；合成/硬编码模板仍有；数据分布仍偏 identity；100k+ UNRUN。

## 3. RAG/记忆（新索引，guard 0）

- canonical raw **5,118,420 B sha `75949175…`**（aliases 同字节）；summary 4,596,081 B `283d1705…`；broken 2,398,552 B `ed8e3487…`；h2mem `df675162…`；6,316 docs（identity 2,200/IR 760/code 2,925/memory 329/long 103）；corpus `0eba6a2b…`；guard `22251a03…`；泄漏 38/38 PASS；verifier 独立扫描 0。
- 检索（ALL，987 gold of 1,253）：hit@1/3/5/10 **72.14/84.19/87.54/91.19**，MRR 78.84；identity 65.53/83.01/86.65/91.99；IR 70.89/81.69/85.92/88.73；code 96.19/96.19/96.19/96.67；memory_eval 无 train gold（coverage：any memory doc top-3 100%，same-kind 100%，answer ctx any 53.6%，compression 63.2% vs retrieval 4.5%）。
- 消融：summary 72.34/88.04/91.59（略升）；broken 44.98/64.34/70.72（answer 41.9%）；random 1.93/10.94/18.03；no_memory 0；full==bm25。v4 hc RAG-off identity 5.97%、random 55.22%、summary 72.01%、broken 63.06% → RAG/记忆/压缩消融成立。
- **memory_eval LLM 0%**（所有 v4/v3 变体）：memory/long 行虽加载但未学会（memory CE 2.79/long 3.84）；记忆检索层 coverage 非 0 不等于 LLM 会用；P2 未达成。

## 4. IR / code FD / dialogue（v4 回归）

- IR（179）：v4 hc_rand valid **80.45%** / intent **48.04%** / field 48.32% / exact 3.35%；base 53.63/33.52；hc 80.45/46.93；H2 hc 92.18/65.92/67.55/26.26。**IR 未回到 H2 水平以上；v4 比 v3（84.92/46.93 valid/intent）还退化；明确 FAIL/回归。**
- code（**官方 PH 200**）：v4 pass-all **0/200 全部**；compile hc_rand **9.5%**（tested 19）、base **17.0%**（34）、hc **22.0%**（44）、nomem **31.5%**（63）；FD compile 16.67/11.33/22.0/20.67%、FD pass **0%**；paraphrase compile 0% 全部。v3 hc_rand PH pass-all **17.0%**（34/54 tested，compile 86.5%）、FD 0；H2 0%。**code 回归严重；FD 未修复（0%）。**
- dialogue（官方 112）：v4 base **58.04** / hc **61.61** / hc_rand **70.54** / nomem **62.50%**；v3 hc_rand 75.0%；H2 58.04/60.71/59.82。v4 对话退化（base 仅与 H2 持平）。
- v4 训练加载：identity 9,843（44%）/ IR 7,878（35%）/ code 3,812（17%）/ memory+long 896（4%）；2200 步仅 ~3.1 epochs（v3 6.2）；identity 过采样 + nameaug 伤害复杂任务。

## 5. 并行试吃 122 行

- 122 行 = **108 LLM + 14 image**（117 completed +5 early_stop；OOM=0；0 failed），origins initial 109/mutate 8/crossover 4/baseline 1；gen0 110/gen1 4/gen2 8；8-child 演化（4 mutate+4 crossover，top-4 elites）；`trials.csv` sha `8da5fa39…`；configs==config_used 122/122。
- best LLM = `llm_g2_cro_0120`（crossover g0_001×g0_002；T0/random→no-refiner，600 micro）val 5.0703（**hotfixed1-val**）；top initial g0_002 5.1868；anchors content 5.2757/no-refiner 5.2204；IR/code proxies ~0；**无证据 refiner 优于 no-refiner**。
- image 14 沿用 round1（未重跑/未改模型）：canonical H2 r2 18.2107；best img_t04_T0 15.1865；trials all < r2。
- 数据 = `h2-hotfixed/llm_train/data_raw`（round1 6,108），非 v4；最终 v4 用预注册参考配置，非 trial-best；trial held-out eval UNRUN。

## 6. 端侧/APK/Orange Pi

- APK `android/dist/hydrogen-h2-hotfix2-debug.apk` **106,440,105 B sha `fd6d7ffa0b0930c4556dfdab03ebc67c72de7d26ca217a9ffc99b37ea62e2975`**；org.hydrogen.h2.hotfix2 1.0-h2-hotfix2；零权限/无 INTERNET；内嵌 **v4 hc_rand 0cfd5fe1** + index `75949175` + h1_128 `fb015840` + libh2cli `2fc81af0`/`6fb9d537` + libh1cli。
- Go strict identity 268@96：hc_rand **87.69%**、base 82.84%、v3 hc_rand 82.46%；Python/Go 精确一致。Go↔Python parity：hc_rand RAG-on/off 10p、base 3p、nomem 10p PASS（ids/gen/argmax 100%）；RAG prompt parity 9/9；rp/stop 30/30 vectors PASS（默认 off）。
- 模拟器（API34 x86_64 离线）：selfcheck 25/25；7/7 与 host 一致（identity RAG-on 含 Hydrogen/氢、RAG-off、IR、code、image PNG `14ecbf8d…`、auto 路由）；零权限验证。
- Orange Pi AIPro（aarch64 实机）：selfcheck 25/25；v4 hc_rand decode **29.59 ms/tok（t4）/44.04（t1）**；prefill 83.47ms；RSS 179,692KB；RAG cold query 133.3ms；identity/IR/code/image PNG 同 host；**NPU UNRUN**（无 sudo/无 CANN/无 torch；`npu-smi` 310B4 Alarm；`results/arm64/npu_check.txt`）。
- 体积：APK 106.44MB；单模型发货集（APK+hc_rand+index+h1_128+binaries）约 202MB；含 v4 4 模型 + v3 fallback 全部产物 <0.75GB。无 Python/PyTorch；H1 图像分支保留；h2cli strace 0 网络。

## 7. 独立验证

- 独立 verifier REPORT：`verify/REPORT.md` **37,444 B sha `572be57459059dd82f8bf7bf6560f035ef75930d31be233ef59e93fd4ee319e4`**；`verify/out/final_hashes_hotfixed2.txt` sha `71fd7aef…`；旧 `h2-hotfixed/verify/REPORT.md`（f1902052…）未改。
- **裁决：PARTIAL PASS（dual release）**：**P0 PASS**（v4 hc_rand strict 87.69 / Go 87.69；base 82.84/82.84；hc 78.73 fail；v3 hc_rand 82.46/82.46 回退）；**P1 PASS**（teacher 5,199；containment 0 raw-all-short；code_fd 562 0 overlap；train-only 4,488<5k 已注明）；**P2 FAIL/回归**（PH unit-pass 0/200；FD 0；memory 0；IR valid 80.45/intent 48.04/field 50.90 < H2 92.18/65.92/67.55；dialogue/paraphrase/perturb 回归）；**P3 PASS**（122 trials=108 LLM+14 image，issues/warnings 空）；**P4 PASS/NPU UNRUN**（APK fd6d7ffa、emulator 7/7、Orange Pi；NPU 无 sudo/CANN）；**protected PASS**（旧 H2 仅教师 live log；h2-hotfixed 2,116 文件 0 改；publish a5d5ec0/tag bb6d945 未变；Release 仍 404）。
- 独立复算：identity/dialogue/paraphrase/perturb 51/55 集精确；code compile 200/200 & 150/150 一致；IR intent 精确；Go 行 82.84/87.69/82.46 精确；RAG corpus+index 0 泄漏；data_raw prompt containment 0（1 条 generic greeting 在 response，informational）；无伪造数字；0 未披露阻塞 FAIL。

## 8. UNRUN / 边界

- 100k+ 数据；350 t/s；MTP；>2048 ctx；**真实 Android 手机/arm64-v8a/API26–33**；**Orange Pi NPU**（无 sudo/CANN）；能耗/热/长稳；人工盲评；LPIPS/CLIP；trial 配置 held-out eval；教师全量 refs（仅 120 缓存）；通用聊天/代码 SOTA；**IR/FD/memory 未修复（v4 回归；v3 仍 FD0/memory0）**；v4 memory 0；`rp/stop` 未采用；`max_new=96/160` 严格相同；旧 baseline 2,438 保留。

## 9. 复现命令（摘要）

```bash
# 数据：data/scripts_hf2/gen_hotfixed.py + build_hf2.py（6:38:18 freeze）
# 索引：memory/scripts/snapshot_and_build.sh（h2_hotfixed2_rag_raw）
# v4：llm_train/final_pipeline_v4.sh + train_v4.sh + export_v4.sh
# 评测：eval/scripts/p1_run.sh；P0：results/eval/p0_strict_maxnew.*
# 试吃：trial_runner/bin/trial_runner --configs results/trials/configs/llm_r2_gen0.jsonl ...
# 端侧：infer/scripts/... + android/scripts/build_h2_apk.sh（hotfix2）
# 验证：verify/scripts/...；见 verify/REPORT.md
```

## 10. 文件索引

| 路径 | 内容 |
|---|---|
| `DESIGN_HOTFIX2.md` | 修复轮设计/决策/负结果 |
| `data/` | 新 teacher 5,199 + baseline + code_fd 562 + eval；脚本；containment report |
| `memory/` | canonical index `75949175…` + summary/broken + corpus/guard |
| `llm_train/` | v4 训练/导出/README_v4/RAG_SPEC_v4；v3 基线脚本 |
| `models/` | `tinyllm_hotfix2_{base,hc,hc_rand,nomem}.h2m` + v3 fallback `tinyllm_hotfix_*` |
| `results/llm/` | v4_results_table、eval、preds、P0 |
| `results/eval/` | 官方 strict/loose 全矩阵 + audit + README |
| `results/trials/` | 122 行 trials.csv/best_config/README |
| `results/runtime/`、`results/arm64/` | Go/APK/emulator/Orange Pi/NPU UNRUN |
| `results/memory/` | 检索/消融/coverage/guard |
| `verify/REPORT.md` | 独立验证（PASS/PARTIAL/FAIL） |
| `android/dist/hydrogen-h2-hotfix2-debug.apk` | APK（Release 资产；未上传 GitHub） |