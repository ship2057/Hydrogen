# Hydrogen H2-hotfixed — 并行超立方试吃 + Tiny-LLM 身份/短对话/代码修复

> 远程工作根 `/ship-ai/Hydrogen/h2-hotfixed/`；本地 `/home/ship-2057/项目-未知/Hydrogen/h2-hotfixed/`。不覆盖 H1/H2；AGPL-3.0；教师 Qwen4-35B-A3B 仅作数据源（权重不打包/不微调）；端侧无 PyTorch/Python/在线 API。
> 状态：H2-hotfixed 热修交付（2026-12-19 冻结）；数字来自 data/trial_runner/models/memory/results/verify 实测；UNRUN 见 §9。

## 0. TL;DR

- **身份目标：部分达成（按官方 strict 口径）**。冻结 eval-agent strict（max_new=96）v3 identity（268）：**base 73.51% / hc 76.87% / hc_rand 82.46% / nomem 61.19%**（must_refuse 50.0/53.7/82.41/19.44；nonref 89.38/92.50/82.50/89.38）；**仅 hc_rand 过 80**，base/hc 未达；H2 strict 25.37/29.10/20.90。放宽/长生成口径：llm harness（max_new=160，宽松拒绝）base 86.57/hc 85.45/hc_rand 82.84/nomem 63.81；loose keyword 84.70/84.70/82.84/63.43；runtime Go（max_new=64）hc **79.85**。差异来自 refusal 评分/max_new 截断；**不能宣称 base/hc 稳健 >80**；RAG/记忆消融仍成立（nomem 61.19 vs hc 76.87 strict；off 32.46）。H2 strict identity 25.37/29.10/20.90；hotfix 对话 base 84.82 / hc 73.21（H2 58.04–60.71）。
- **RAG 是主因**：训练/推理统一 `Context:\n[1] path — snippet...\n\nQuestion: <prompt>\nAnswer:`（K=3/C=600/max_seq=1024）；canonical train-only 索引 3,445 docs、2,620,491 B sha `9c46cb9e…`；19/19 泄漏 PASS；RAG-off/nomem、random_retrieval、summary/broken 对照显著掉点（详见 §4–5）。
- **代码/IR（官方 strict）**：PH（200）pass-all hc **18.5%** / base **17.0%** / hc_rand **21.0%**；tested 37/100、34/143、42/170；FD 0% 全部（模型保留检索到的训练函数名）。**IR 未超过 H2**：hc valid 95.53% / intent 57.54%，base 94.41/56.98，hc_rand 84.92/46.93，nomem 92.18/53.07；H2 official base 93.30/65.36、hc 92.18/65.92、rand 88.27/72.63 → **IR intent/args、FD 0% 是明确弱项，不宣称提升**；H2 PH unit 0%（llm harness），hotfix >0 成立。
- **并行试吃**：Go 并行 runner 完成 **46 行**（32 LLM + 14 image；44 completed + 2 early_stopped）：LLM = 18 gen0 + 4 refine + 4 hotfixed-short + 4 gen2 mutations + 2 gen3 crossovers；image = H2 r2 baseline + 9 + 4 mutations；OOM 11 失败归档、不进 canonical。gen0 为短预算（150–250 opt steps，identity proxy 37.5% 不预测最终）；**hotfixed 最佳 `t16_mix_small_ref`（val 3.102）**，全表最低 val 为 gen3 crossover `g3_cro_0046`（2.600，base-data，proxy id .50/IR .625/code .25）；最终 4 模型用预注册参考配置（非 trial-best，如实记录）。
- **端侧**：APK `0d130c18…` 106,063,264 B、零权限/无 INTERNET；内嵌 v3 hc + index 9c46cb9e + h1_128 + H1/H2 库；离线模拟器 selfcheck/对等；Orange Pi AIPro（aarch64 实机）selfcheck/延迟/RSS/identity/IR/code/image；NPU 无 CANN → UNRUN；发货集/全产物在 0.75GB 内（数字见 §6）。
- **v1/v2/v3**（llm harness）：v1 base 80.6/hc 63.8；v2 4.0 → base 79.85；v3 1.5 + 1500 步 → 85.07/85.45；**官方 strict v3** base 73.51/hc 76.87/hc_rand 82.46/nomem 61.19；v1/v2 归档 `results/llm/prelim_v1|v2/`、`runs/final_*_v{1,2}/`，**最终只认 v3**。

## 1. 问题定位与热修路线

- H2 现状：identity 13.79/10.34/20.69%（29 行）、RAG 注入后乱码、H2 代码 unit-test 0%、IR exact 28–32%、教师 main 988；超立方 permute −3.27 dB / sparse 104/150 已部分修复。
- H2-hotfixed：① 教师数据扩展（identity 1,514 含 boundary 233 + safety refusal 100，IR 376，code 400，memory 120，long 28；另 code_train_synth 1,587）；② train-only RAG（Q/A 文档 + Go 同款 Context 模板，K=3/C=600，max_seq 1024）；③ **Go 并行试吃器**；④ 从零 tiny-LLM（backbone 21,371,392，hypercube refiner 86,529；base/hc/hc_rand/nomem）；⑤ 新索引/Go h2cli/零权限 APK + Orange Pi arm64；⑥ 独立评测/验证。

## 2. 教师数据（`data/`、`compliance/`）

- 冻结（2026-12-19T04:35:23Z，dedupe 后）：`teacher_train` **2,104** sha `99a1a7149d531010a425cb2bd8e3662a059fdbc9ba1c47123b7ea871b78568d2`；`teacher_val` 166 `86e6ee33…`；`teacher_test` 168 `da21691e…`；`all` 2,438 `1079d462…`。
- 训练分布：identity **1,514**（train 1,302 / val 103 / test 109；含 boundary 233 + safety refusal 100；另含 identity/greeting/capability/provenance/how_it_works/simple_dialogue 等）；IR 376（339/19/18）；code 400（337/32/31；completion 240 + patch 90 + compile 70）；memory 120（105/7/8；retrieval 59 + compression 61）；long_context 28（21/5/2）；`lead_identity` 49 单独保留；`code_train_synth` 1,587。
- 评测集（独立 held-out，eval sets 未因 dedupe 改动）：`identity_eval` 268（must_refuse 108 = boundary 96 + refusal 12；identity 87 + provenance 73）；`dialogue_eval` 112；`ir_eval` 179（W(u)，h2.ir.v0）；`memory_eval` 110；`code_eval_promptheldout` 200（同函数族新 prompt/新测试，`reference_solution` 全部通过）；`code_eval_funcdisjoint` 150（新函数族）；`code_eval` oracle 366/366 任务、1,665/1,665 测试。
- **规模**：教师生成 JSONL 含 train/val/test 2,438 + eval 669 + code_eval 350 + code_train_synth 1,587 + lead_identity 49 = **5,093 行**（其中训练直接行 2,104，另混入 train-only IR synth 2,494 得 data_raw 6,108）；**100k+ 扩展 UNRUN（本轮 1k–10k 范围）**。
- **去重/泄漏**：verifier 发现 4 条标点等价 eval↔train（identity `he-id-159` vs `id-02545`；IR `he-ir-112/114/116` vs `irh-0285/0263/0287`）与 3 条 split overlap（`id-00357`、`ref2-0053`、`id-00146`）；data-agent 删除 7 条 eval 匹配 + 16 条 strip-punct 重复并重建；最终 eval/val/test 与 train 0 重叠（strip-punct 0）；全部 holdout prompts 不入 RAG 索引。
- 生成：Qwen4-35B-A3B UD-IQ2_M + llama.cpp `e922afc6e` 本地服务（PID 56382，`-dev ROCm0 -ngl 99 -fa on -c 4096 -np 2`，`enable_thinking=false`）；**教师 04:34:26 停止**（数据生成 + 120 条 teacher refs 缓存完成后）；模板/seed/配置见 `data/scripts`、`data/seeds`；代码 `code_train_synth`/tests 确定性生成；合规见 `compliance/`（apache-2.0；无权重；无凭据）。
- 已知数据限制：boundary/refusal 的 100 条 refusal 为 top-up；IR 部分 intent（image_gen 等）无训练 gold；long_context 仅 28；教师 refs 只缓存 120（其余 UNRUN/抽样）；`data/eval` 中 identity 40 条 teacher refs 等为抽样。

## 3. 并行超立方试吃（`trial_runner/`、`results/trials/`）

- **Go 静态 runner**：`trial_runner/bin/trial_runner`（stdlib，`CGO_ENABLED=0`）读 configs JSONL → 并行 worker（独立 out/log/config_used/metrics/ckpt）→ 监控 `metrics.json` 早停（LLM patience 4 / image 2）→ 超时 → 变异/交叉 → `trials.csv`、`best_config.json`、`summary.json`、per-family leaderboard；无虚构行。
- **VRAM/OOM**：首批 4 workers × batch32×seq1024 ≈14GB/worker + llama-server 15GB → OOM；11 条失败尝试归档 `results/trials/attempts_oom/`（不进 canonical）；随后 batch8×grad_accum4（~3.46GB/worker）/ 3 workers，refine batch16×grad_accum2；教师 04:34:26 停止后 GPU 独享。
- **完成 trials（canonical `results/trials/trials.csv`，sha `f81f4ecb…`，46 行 = 44 completed + 2 early_stopped）**：**LLM 32**：18 gen0（batch8×g4，600–1000 micro = 150–250 opt，data_raw_early；val 最佳 t16_mix_small 3.1327、t17 3.1793、t18 3.4111；proxy identity 37.5%，**不预测最终 identity**）+ **4 refinement probes**（batch16×g2 1200 micro = 600 opt，hotfixed；t16_mix_small_ref 3.102 最佳、t03_randroute_ref 3.168、t02_norefiner_ref 3.183、t17_id1_lr2e3_ref 3.316）+ **4 hotfixed-short**（t16/t17/t18/t08_hfs，600 micro，compute 1/4，early_stop 2 条）+ **4 gen2 mutations**（g2 0041–0044，val 3.194/3.281/3.556/4.001）+ **2 gen3 crossovers**（g3_cro_0046 2.600 全表最低 val，parents g2_mut_0042×t17；g3_cro_0045 3.212；均 base-data）；**image 14**：H2 r2 baseline（18.2107，排除 best）+ 9 initial + 4 gen1 mutations（最佳 img_t04_T0 15.1865，均 < r2）。
- **最佳与最终**：hotfixed 最佳 trial = `t16_mix_small_ref`（small model d384/L4/H6/ffn1024、lr1.5e-3、batch16×g2、1200 micro（600 opt）、mix hotfixed，val 3.102，proxy id .55/bound .10/IR .75/code .125）；全表最低 val = gen3 crossover `g3_cro_0046`（2.600，base-data，parents g2_mut_0042×t17，proxy id .50/IR .625/intent .625/code .25）；**最终 4 模型未用 trial-best，而是预注册参考配置**（T=4/n8/content、lr 1e-3、1500 steps、batch16×g2、K=3/C=600、seed 20261225、identity_oversample 2.0、refusal_oversample 1.5），原因：gen0 短预算对 identity 不预测，最终以 v1/v2/v3 证据选 1.5；trial-best 仅作独立报告（verifier 已确认无“用 trial-best 冒充最终”）。
- **image**：14 行全部低于 H2 r2 18.2107；新 trial 最佳 `img_t04_T0` 15.187/0.6195（T0，短预算；best mutation `image_g1_mut_0034` 15.109）；no_comp/no_mem 更低；**图像 canonical 仍 H2 r2**（baseline 行不参与 best 选择）；permute/sparse 保留 H2 结果（见 §5/§7）。
- **计数诚实**：LLM 32（≥24；其中 gen0 18、refine 4、hotfixed-short 4、gen2 mutation 4、gen3 crossover 2）；image 14（≥8；含 4 mutation，无 image crossover）；OOM attempt 11 失败、attempts_race/race2 归档（不进 canonical）；2 条 early_stopped；所有 46 条 configs == worker config_used；data_mix CSV 用 effective 标签（base 24/hotfixed 8；gen0 实跑 data_raw_early，见 data_mix_normalization.json）；无 fake 行。

## 4. Tiny-LLM 热修与 RAG（`llm_train/`、`models/`）

- **最终 v3 模型（04:58 UTC；全部从零、无厂商权重；max_seq 1024；BPE 4096；1500 步 bs16×ga2）**：
  - `tinyllm_hotfix_base.h2m` 85,537,631 B sha **824dbe8b73dd1f6dfe68d4f6a5c93e01c82c75e86c3925594ce8dfa15db80eac**（21,371,392；T=0）
  - `tinyllm_hotfix_hc.h2m` 85,918,275 B sha **f9d507092512edfec3b5dd446f24b29eab827791b6cbfa79de15339559dbcc81**（21,457,921；hypercube T=4/n8/dim64/content）
  - `tinyllm_hotfix_hc_rand.h2m` 85,918,283 B sha **48673b921cafef996cd9eb82cb5fb5e7592762673c558b31d370dbf56b7c22e4**（random routing）
  - `tinyllm_hotfix_nomem.h2m` 85,537,632 B sha **8ffe6f3d3cad7c03109835eb42033887cf4fe4fb347397baa25479e22deac6aa**（RAG off 训练；无 refiner）
- **RAG 契约**：`Context:\n[1] path — snippet...\n\nQuestion: <prompt>\nAnswer:`；K=3/C=600；snippet ≤200 字符、答案优先；canonical index `memory/index/h2_hotfix_rag_raw.h2mi` sha `9c46cb9e…`；训练 self-hit 去除；eval/val/test 0 入索引；`max_seq 1024`；Go/Python 模板对齐；`-no-mem-context`/`-mem-mode random`/summary/broken 变体。
- **v1/v2/v3 证据链**（llm harness；官方 strict 见 §7）：v1 1.0 → base 80.60（57.4/96.25）、hc 63.81；v2 4.0 → base 79.85（76.9/81.9，重复循环）；**v3 1.5 + 1500 步 → base 85.07（80.6/88.1）、hc 85.45（75.0/92.5）、hc_rand 82.84、nomem 63.81**；**官方 strict v3 = base 73.51（50.0/89.38）、hc 76.87（53.7/92.5）、hc_rand 82.46（82.41/82.5）、nomem 61.19（19.44/89.38）**。v1/v2 归档；v3 只认上述 4 个 hash。
- **identity（268；官方 strict = §7：base 73.51/hc 76.87/hc_rand 82.46/nomem 61.19；仅 hc_rand >80）**：llm harness（宽松拒绝/max_new 更大）base 86.57（nonref 89.37/ref 82.41）、hc 85.45（92.5/75.0）、hc_rand 82.84、nomem 63.81；loose keyword base/hc 84.70/84.70、nomem 63.43；H2 官方 strict 25.37/29.10/20.90。teacher refs 40/40 identity、10/10 dialogue 100%（抽样）。**结论：identity 目标依赖评分/max_new；strict 只有 hc_rand 过 80，不能把 base/hc 写成稳健 >80。**
- **短对话（dialogue_eval 112）**：base **84.82** / hc 73.21 / hc_rand 75.00 / nomem 75.00%（H2 58.04–60.71%）；仍非“通用聊天”，简单问候/身份/边界可用，复杂开放对话 UNRUN/不支持。
- **IR（ir_eval 179，W(u)）官方 strict**：valid base 94.41 / hc 95.53 / hc_rand 84.92 / nomem 92.18；intent 56.98/57.54/46.93/53.07；field 55.75/56.97/48.73/51.17；exact 3.35/4.47/2.23/2.79；**H2 base 93.30/65.36/68.57/27.93，hc 92.18/65.92/67.55/26.26，rand 88.27/72.63/69.68/40.78；teacher 100/96.67/97.44/96.67 → 热修 IR 未超过 H2（intent/field/exact 明显更低），不作改进宣称；IR 是明确弱项。**
- **代码（366 = PH 200 + FD 150 + paraphrase 16）**：**官方 strict**：PH pass-all hc **18.5%**（tested 37/100）、base **17.0%**（34/143）、hc_rand **21.0%**（42/170）；FD pass 0%（全部；保留检索到的训练函数名）；reference 366/366（1062/1062）；other variants/teacher code 见 `code*.csv`（部分 UNRUN/抽样）。**llm harness**：PH pass-all 14.0/9.5/17.0/9.5%；tested 28/46、19/39、34/54、19/37；H2 同 harness PH unit 0/0。**结论：prompt-heldout 单测 >0（H2 0%）成立；pass-all 17–21% 低、FD 0%；不能宣称代码泛化。**
- **记忆/执行消融**：nomem（RAG-off 训练）identity 63.81/refusal 25.93 vs base RAG-on 86.57/82.41（−22.8pp / −56.5pp）；推理时 RAG-off：base 14.55/hc 32.46/hc_rand 13.06（IR valid 0%）；random_retrieval base 63.06/hc 68.28（code pass_all 1.0–1.5%）；summary index hc identity 79.48/refusal 65.74/IR valid 84.36；broken_compress hc identity 70.15/refusal 27.78/IR valid 7.26%/code pass_all 2.5%；**hc vs base 混合**（base 非拒绝/拒绝/对话/PH compile 更好，hc 非拒绝/IR valid 略好）；**hc_rand 未崩塌**（identity 82.84、PH pass_all 17% 最高），与 H2 break 掉点不同；**结论：RAG/记忆/压缩消融成立；LLM 超立方执行层无稳定收益（base 最简单/推荐），图像执行层 H2 仍成立（no_exec −3.2 dB），permute/sparse 保留；明确范围。**
- **不硬编码**：无 eval 提示/答案查表；无 eval prompt 在 train/index；source/binary scan + unseen paraphrase/perturb 补集；RAG 仅 BM25 检索 train；no-memory/random/summary/broken 对照；`results/eval/audit_*` 见 §7。

## 5. 记忆/RAG/压缩（`memory/`、`results/memory/`）

- **canonical**：`h2_hotfix_rag_raw.h2mi` **2,620,491 B sha `9c46cb9e…`**（aliases `h2_rag_raw_llm.h2mi`/`h2_rag_raw.h2mi` 同字节）；summary 2,417,592 B `4dc16e03…`；broken_compress 1,312,366 B `e5443341…`；h2mem sha `df675162…`；快照 train 2,104 `99a1a714…` + lead 49 `2da9b8c2…` + synth 1,587 `3b7061ca…`；docs 3,445（code 1,910、identity 1,208 含 boundary 206/refusal 81、IR 283、memory 44）。
- **泄漏/守卫**：19/19 PASS；0 eval/val/test prompt raw bytes、0 ids、0 eval answers、0 near-dup；丢弃 274（eval 54 + val/test 128 + byte-embed 39 + embedded 11 + strip-punct 42）；旧 base/test 索引删除/retire；base H2 的 3 条 identity_eval 重叠发现记录在 base_k3c600 参考。
- **检索（K=3/C=600，topk=10，hit=gold doc 在 top-10；1253 查询）**：ALL hit@1/3/5/10 **66.39/81.15/86.99/91.50**，MRR 74.82，answer-in-context 74.70%；identity 412 gold 57.04/77.91/85.44/92.72（answer 92.72%）；IR 203 gold 61.08/78.82/87.19/89.16；code 209 gold 97.13/97.13/97.61/98.09（compile_any 100%）；memory_eval 无 train gold（answer coverage 51.82%）。
- **消融**（ALL）：summary hit@1/5/10 69.16/88.32/91.91、answer 71.03%（略降）；broken_compress **44.67/65.27/72.13**、answer 41.26%、IR 崩（hit@1 1.48%）；random_retrieval **2.56/11.27/20.49**；no_memory 0%；full==bm25。索引 summary 2.42MB（stored token ratio 87.1%）、broken 1.31MB。
- **延迟**：full p50 0.79 / p95 1.57 ms；summary 0.79/1.65；broken 0.29/1.41；random 0.06/0.24；冷启动含 2.6MB index 11.6/12.6 ms；1253 查询 batch wall 1.04s。确定性重建 sha 相同；Go↔Python 0 mismatch；`memory/README.md` + `results/memory/README.md`。

## 6. 端侧 Go/APK/Orange Pi（`infer/`、`android/`）

- **最终二进制/模型**：`infer/bin/h2cli-linux-amd64` 3,149,976 B `19511b1c…`；`h2cli-linux-arm64` 3,145,880 B `f204b328…`；Android x86_64 3,477,432 B `924850d2…`；Android arm64 3,473,729 B `424d4909…`；`h1cli-linux-arm64` 2,228,376 B `c9096a19…`；`h2mem` `df675162…`。均 CGO=0 静态 Go；无 Python/PyTorch；`go list` 无 net、host strace 0 网络 syscall。
- **APK**：`android/dist/hydrogen-h2-hotfixed-debug.apk` **106,063,264 B sha `0d130c188e86291b5ce519d5ef7b5df2ac56f2d2ee2cb72649c8ce97d981bee6`**；`org.hydrogen.h2.hotfix` 1.0-h2-hotfix，minSdk 26/target 34，**零权限、无 INTERNET**，debug 签名；内嵌 `tinyllm_hotfix_hc.h2m f9d50709…`、`h2_hotfix_rag_raw.h2mi 9c46cb9e…`、`h1_128.h1m fb015840…`、`libh2cli.so 924850d2…`（x86_64）/`424d4909…`（arm64）、`libh1cli.so 91b318ad…`/`e47d36fa…`。
- **模拟器（AVD API34 x86_64，飞行模式）**：selfcheck **25/25**；7 个用例与 host v3 hc 一致（identity RAG-on 文本含 Hydrogen/氢 且 `text==host`、identity RAG-off、IR、code、image PNG sha `14ecbf8d…`==host、auto 路由、selfcheck）；emulator identity RAG-on wall 5,018 ms / RAG-off 2,718 ms（非性能基准，仅功能）。**真实 Android 手机/API26–33/arm64-v8a 运行时 UNRUN**（arm64 PIE 仅打包/ELF 校验）。
- **Orange Pi AIPro（aarch64 实机，Ubuntu 22.04，nproc=3，15GiB）**：`h2cli-linux-arm64` + hc f9d50709 + index 9c46cb9e：selfcheck 25/25；decode **35.55 ms/tok（threads=4）/ 43.13 ms/tok（threads=1）**；prefill 71.1/84.96 ms；RSS 179,240 KB；RAG cold query 73.52 ms（含 2.6MB index）；H1 image dispatch PNG `14ecbf8d…`==host；**NPU UNRUN**（`/dev/davinci0`+npu-smi 310B4 可见，但无 CANN/ascend-toolkit/torch/go；仅 CPU 运行）。
- **host（amd64）**：`results/runtime/runtime_summary.csv` **37 行**（含 parity 4 模型 + rag_prompt_parity 9/9 + emulator + Orange Pi + 运行时 eval 子集）；h2cli selfcheck 25/25；Go↔Python max|Δlogit| ≤6.7e-5（tol 1e-2），argmax/ids/gen 100%；RAG prompt parity 9/9 字节一致；h2cli 直评 identity RAG-on **79.85%**（n=268；max_new=64；refusal 61.11）vs eval-agent strict 76.87%（max_new=96；loose keyword 84.70）——边界披露；host 运行时 IR valid 95.53/intent 57.54（n=179）、code 子集 n=40 compile 45%/test 44.4% 与 eval-agent 全量 366 不同口径，均以 eval-agent 为主表；h2cli 批量 RAG 每 prompt 起 h2mem 进程约 0.3–0.7 s（host），Orange Pi 更慢；未完成/不同口径项在 runtime README/UNRUN 标记。
- **体积**：单模型端侧发货集（APK 106.06MB + hc 85.92MB + index 2.62MB + h1_128 7.71MB + 4 个 Go 二进制约 6.3MB ≈ **208 MB**）；含 4 个 hotfix 模型（base/hc/hc_rand/nomem 共 342.9MB）+ H1 + APK + 二进制的全部交付产物约 **470 MB < 0.75GB**（精确见 MANIFEST/runtime）。
- **预算结论**：0.75GB 内；零权限；离线；端侧无 PyTorch/Python；H1 图像分支保留；简单对话/身份走 tiny-LLM+RAG；复杂代码/图像走检索/超立方执行（LLM 超立方无稳定收益、图像 H2 r2 保留；见 §4/§7）。
- **证据**：`results/runtime/{runtime_summary.csv,README.md,parity_*,emulator_summary.json,emulator/,offline_evidence}`、`results/arm64/{runtime_summary.csv,orange_pi_evidence.json,device_info.*,latency_rss.*,README.md}`、`android/README.md`、`android/logs/`。

## 7. 综合评测（`results/eval/`）

- **主表 = eval-agent 严格 harness**（`results/eval/main.csv` 809 行；v3 模型 sha 记录在 row/pred；id/IR/code 全部 held-out；明细 `identity.csv`/`identity_rows.csv`/`ir.csv`/`ir_rows.csv`/`code*.csv`/`memory*.csv`/`README.md`/`manifest.json`）。**llm 自评 harness**（`results/llm/results_table.*`）作为参考；两套口径差异来自 extraction/拒绝评分/max_new：**官方 strict 仅 hc_rand identity >80（82.46）；base/hc 73.51/76.87；llm 宽松 harness base/hc 86.57/85.45；runtime Go 79.85**；两套均显示 IR 负结果、PH 单测>0、FD 0（llm_train/README §7.1）。**max_new 敏感性：strict 用 96，loose/llm 用 160/更大，runtime 用 64；refusal 长回答被截断是差异主因。**
- **identity（268，官方 strict，max_new=96）**：base **73.51%**（nonref 89.38 / must_refuse 50.0）；hc **76.87%**（92.50 / 53.70）；hc_rand **82.46%**（82.50 / 82.41）；nomem 61.19%（89.38 / 19.44）；**H2 25.37/29.10/20.90%**。**目标 >80%：仅 hc_rand PASS；base/hc 未达（拒绝召回被截断拖低）**。loose keyword：base/hc 84.70/84.70、hc_rand 82.84、nomem 63.43；llm 宽松 harness：86.57/85.45/82.84/63.81（均 PASS）；runtime Go 79.85（hc，max_new=64）。paraphrase（106）：base 79.25 / hc 80.19 / hc_rand 79.25 / nomem 59.43；perturb（38）：hc 94.74 / base 86.86 / hc_rand 89.47 / nomem 68.42。teacher refs 40 identity/10 dialogue 100%（抽样）。**不能宣称 base/hc 稳健 >80；hc_rand 是 strict 下唯一过线；诚实结论：身份修复部分达成（宽松口径/hc_rand），非稳健全部达成。**
- **短对话（112）**：base **84.82%** / hc 73.21 / hc_rand 75.00 / nomem 75.00；H2 58.04/60.71/59.82；teacher 10 refs 100%。仍非通用聊天。
- **IR（179，W(u)）**：valid JSON base 94.41 / hc **95.53** / hc_rand 84.92 / nomem 92.18；intent base 56.98 / hc 57.54 / hc_rand 46.93 / nomem 53.07；field micro 55.75/56.97/48.73/51.17；exact IR 3.35/4.47/2.23/2.79；**H2 base 93.30/65.36/68.57/27.93，hc 92.18/65.92/67.55/26.26，rand 88.27/72.63/69.68/40.78；teacher 100/96.67/97.44/96.67**。**结论：valid JSON 略升（hc 95.5%），但 intent/field/exact 明显低于 H2——IR 能力未提升，是明确负结果；不作改进宣称。**
- **代码（366 = PH 200 + FD 150 + paraphrase 16）**：**官方 strict 冻结**（eval-agent，全部 v3 变体）：PH pass-all hc **18.5%**（tested 37/100）、base **17.0%**（34/143）、hc_rand **21.0%**（42/170）、nomem 见 `code.csv`；FD pass **0%**（全部；模型保留训练函数名）；reference 366/366（1062/1062）；teacher code（35 refs 抽样）100%；**H2 code 官方 0%（llm harness 0%）**。**llm 自评**：PH pass-all 14.0/9.5/17.0/9.5%，tested 28/46、19/39、34/54、19/37；FD compile 66.7/50.7/86.7/54.7%、FD unit 0。**结论：prompt-heldout 单测 >0（相对 H2 0%）；pass-all 17–21% 低、FD 0%；不能宣称代码泛化。**
- **RAG/记忆/压缩/执行消融（eval-agent strict）**：hc RAG-off identity 32.46%（nonref 54.37/refusal 0）、random 66.42%、summary 78.73%、broken 66.79%（refusal 19.44、IR valid 10.06%）；nomem 61.19%。**RAG/记忆/压缩消融成立**。H2 图像执行层：no_exec −3.225 dB、no_memory −6.125、broken_compress −5.815；permute −3.27/0 同、sparse −0.157/104 不同；**LLM 超立方无稳定收益（base 最简单，hc_rand 未崩），H2 图像超立方仍成立；范围如实**。
- **审计**：`audit_no_hardcode.py`（eval prompt 不在 train/index、source/binary scan、unseen paraphrase/perturb、no lookup）；0 泄漏；holdout 与 train/index 0 重叠；v1/v2 预跑数据已清/归档；最终行带 v3 sha；`check_final`（若生成）见 `results/eval/check_final.txt`。teacher refs 120（40 id/10 dlg/30 IR/20+15 code/5 memory）；memory_eval **0%**（全部 LLM 变体；memory/long 行被 LLM SFT 丢弃，记忆层检索另评）；H2 baseline 官方 identity 25.37/29.10/20.90；teacher 原始 Qwen4 未系统性 instruct，仅作参考。**audit_no_hardcode 最终 PASS（38 checks/0 flags；`results/eval/audit_no_hardcode.json` 05:26）；check_final 137 PASS/0 FAIL（`check_final.log` 05:26）。**

## 8. 独立验证（`verify/REPORT.md`）

- 独立 verifier 已预快照 H1/H2/teacher/llama.cpp/Orange Pi；复核数据去重、索引 0 泄漏、v1/v2/v3 归档、模型 ckpt/Go parity、trials 46 行与 config_used、identity/IR/code 复算、APK/Orange Pi、旧目录 0 改动。
- **最终裁决：PARTIAL PASS**（verifier 独立 REPORT；核心交付真实可复现、**0 个未披露的阻塞 FAIL**，但存在显式非阻塞 FAIL/负结果：官方 strict identity >80 仅 hc_rand（base 73.51/hc 76.87）；IR 未提升；FD 0%；memory_eval 0%；图像 trial 均 < H2 r2；6 条 eval prompt 嵌入 12 条 data_raw train prompt（无精确重复）；教师主数据 2,438 < 设计 5k–7k）。
- 门禁与残余见 [verify/REPORT.md](verify/REPORT.md)（冻结 hash 见 `MANIFEST.json`/`verify/out/final_hashes.txt`）；`h2_base` 有 3 个 `__pycache__/*.pyc` 导入缓存（无源文件改动）；旧 H2 仅 `logs/llama-server.log` 因教师服务追加日志（非交付改动）；H1/H2/teacher/shared/llama.cpp/本地树均 0 改动。

## 9. UNRUN / 边界

- **数据/训练**：100k+ 数据扩展、多 seed 方差、Qwen 权重微调/打包、MTP、>2048/更长上下文、350 t/s、并发/热/能耗；教师 refs 仅 120（其余 UNRUN）；FP8/其他量化/更大模型未跑；教师主数据 2,438 行（identity 1,514）低于设计 5k–7k；6 条 eval prompt 嵌入 12 条 data_raw train prompt（无精确重复，verifier 已披露）。
- **能力**：通用聊天/代码 SOTA、复杂代码/多文件工程、function-disjoint 代码（0%）、IR intent/args（弱）、memory_eval LLM 0%、复杂图像/长上下文（H2 保留）、人工盲评/安全红队、英语对话全面性；`hc` 执行层对 LLM 无稳定收益（如实报告）；`hc_rand` 未崩。
- **端侧**：真实 Android 手机、API 26–33、release/Play 签名、arm64-v8a 运行时（仅打包/模拟器 x86_64，Orange Pi 为 Linux arm64 实机）、NPU（仅 npu-smi 可见，无 CANN → 未卸载）、能耗/热/长稳、非 greedy bit 对等、MediaStore 相册保存、1M 端侧索引、并发/多用户。
- **图像**：H2 256/SR/FID、H2-hotfixed 图像再训练（仍 H2 r2）、人工盲评；H2-hotfixed 未改 H1 图像分支。
- **其他**：teacher 350 t/s、MTP、>2048 ctx；教师 QA 记忆准确率；`data/eval` 中未缓存 teacher refs 的部分；LLM trial 24–26 条中 gen1 elite mutation 未产出；trial 结果仅短预算（除 refine 600 opt），不声称最终最优；Orange Pi 仅 3 线程可见/Ubuntu 22.04。

## 10. 复现命令（摘要）

```bash
ssh ship@192.168.2.198
export LD_LIBRARY_PATH=/opt/rocm-7.2.1/lib:/ship-ai/Hydrogen/llama.cpp/build-rocm/bin:$LD_LIBRARY_PATH
# 教师（已停止；复现时重起）
# /ship-ai/Hydrogen/llama.cpp/build-rocm/bin/llama-server -m /ship-ai/Hydrogen/model/Qwen4-35B-A3B-GGUF/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf -dev ROCm0 -ngl 99 -fa on -c 4096 -np 2 --host 127.0.0.1 --port 8080
# 数据（见 data/README.md）
/ship-ai/venv/bin/python data/scripts/gen_hotfixed.py --modules ...
python3 data/scripts/build_dataset.py
# 试吃
trial_runner/bin/trial_runner --configs results/trials/configs/llm_gen0*.jsonl --out results/trials --workers 3 ...
trial_runner/bin/trial_runner --configs results/trials/configs/image_gen0.jsonl --out results/trials --workers 4 --evolve-rounds 1 --pop-size 4 --elites 3 ...
# RAG 索引
bash memory/scripts/snapshot_and_build.sh final
# 最终 tiny LLM（v3）
bash llm_train/final_pipeline.sh
bash llm_train/train_final_hotfix.sh base,hc hc_rand,nomem
bash llm_train/export_hotfix.sh
# 端侧/APK/Orange Pi（见 results/runtime/README.md、results/arm64/README.md）
# 评测/验证（见 eval/scripts/run_eval_hotfix.sh、verify/README）
```

## 11. 许可证与合规

- 新代码 AGPL-3.0；教师数据 `teacher-qwen4-35b-a3b-apache2`（apache-2.0）；llama.cpp MIT/ROCm；教师权重不进入交付/不微调；无在线 API/无凭据入库；端侧无 PyTorch/Python；H1/H2 不覆盖。

## 12. 文件索引

| 路径 | 内容 |
|---|---|
| `DESIGN_HOTFIX.md` | 设计（数据/RAG/试吃/训练/评测/消融） |
| `env/REPORT.md` | 环境/Orange Pi/起点核验 |
| `data/` | teacher JSONL、eval/code_eval、code_train_synth、脚本、合规 |
| `trial_runner/` | Go 并行试吃器 + configs/README |
| `llm_train/` | 从零训练/RAG/试吃 worker/导出/评测 |
| `memory/` | train-only RAG 索引、h2mem、压缩/消融 |
| `infer/`、`android/` | h2cli Linux/Android/arm64、APK、Orange Pi 脚本 |
| `results/` | trials/llm/memory/eval/runtime/arm64 |
| `verify/` | 独立验证 REPORT/证据 |