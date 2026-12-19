# Hydrogen H2-hotfixed — 设计（DESIGN_HOTFIX v1.0，随结果冻结）

> H2-hotfixed 是 H2 的热修分支：不覆盖 H1/H2，新目录 `/ship-ai/Hydrogen/h2-hotfixed/`；本地镜像 `/home/ship-2057/项目-未知/Hydrogen/h2-hotfixed/`。AGPL-3.0。教师 Qwen4-35B-A3B 仅作数据源、不打包/不微调。

## 0. 问题与目标

- H2 的 tiny-LLM 链路通，但：identity 13.79/10.34/20.69%、短对话不稳、上下文注入后乱码、held-out code unit-test 0%、IR exact 28–32%；教师 main 仅 988 行；H2 超立方三硬伤已修复但有 modest 局限。
- 本轮不做通用聊天/代码 SOTA；目标：① 大规模超立方并行试吃（Go 编排）找最优配置；② 身份/短对话（identity >80%、你好/你是谁稳定 Hydrogen）；③ IR/代码提升（held-out code unit-test 从 0% 提升，prompt-heldout 同函数族与 function-disjoint 分开报告）；④ 记忆/压缩/执行/permute/sparse 消融成立；⑤ 端侧 0.75GB 内、零权限离线 APK + Orange Pi arm64 实测；⑥ 不硬编码模板/答案。

## 1. 热修路线

| 方向 | H2 问题 | H2-hotfixed 方案 | 验收 |
|---|---|---|---|
| Teacher data | identity 175 train / total 988；模板单一 | 教师批量生成 5k–7k 行：identity/dialogue 4k（高权重、多样 paraphrase/中英/长短/typos）、boundary 400、IR 500、code 500+code_train_synth ≥1.5k、memory 200、long 100；held-out eval 独立模板 | identity_eval ≥200、IR ≥100、code prompt-heldout ≥150 + funcdisjoint ≥150、不重叠 |
| RAG 记忆 | H2 runtime 注入 `Context:` 但模型未训练该格式；索引是 tech 语料 | train-only Q/A 索引（identity/IR/code/code_synth/memory）；RAG 输入与 Go runtime 完全一致：`Context:\n[1] <path> — <snippet>...\n\nQuestion: <prompt>\nAnswer:`；snippet 保证答案完整；k=5、chars=1200；no_memory/random_retrieval/broken_compress 对照 | identity RAG-on >80%；no-memory/random 掉点；eval 不入索引 |
| 并行试吃 | H2 手工 3 配置 | Go `trial_runner` 并行多 worker（GPU0）；配置含 hypercube refiner T/nodes/routing/entropy/balance/sparsity/alpha/noise、RAG k、压缩、identity oversample、lr/wd/dropout、batch/steps、data mix、seed；早停/变异/交叉；CSV/日志/最优配置；另跑 image-hypercube 配置（固定地址 scale/route tau/entropy/T/压缩/noise） | ≥24 LLM trials + ≥8 image trials；真实日志；best 配置再全量训练 |
| Tiny-LLM | 21M、identity 数据少、无 RAG 训练 | 从零训练（21–30M；hypercube refiner T=4）；identity 过采样 + RAG 训练；base / full / break(random routing) / no-memory 变体；greedy 评测 | identity >80%；IR/code 优于 H2；break/no-memory/random 掉点；无缺省硬编码 |
| 代码 | held-out 0% | 教师简单函数族 + code_train_synth；RAG 检索同族训练代码；prompt-heldout 同函数族（新 prompt/新测试）目标 unit-test>0；function-disjoint 单独统计 | 编译/单测通过率 CSV；compile 定义写明；诚实报告 |
| 端侧 | H2 APK 106MB；RAG 未用 | Go h2cli + RAG index；新 APK（zero-perm、offline）；Orange Pi arm64 实测；H1 图像分支保留 | 0.75GB 内；APK/arm64 延迟/RSS；零权限；无 Python |
| 验证 | H2 PASS-with-qualifiers | 独立 verifier：数据/索引无泄漏、无硬编码、trials 真实、identity/IR/code 复算、消融、APK/arm64、旧目录未改 | 0 阻塞 FAIL 或显式 partial/UNRUN |

## 2. RAG / 记忆 / 压缩

- 语料：仅训练集（teacher train + lead_identity + code_train_synth）；Q/A 文档；exclude val/test/eval；索引构建后校验 eval prompt/id 不出现；`h2mem` H2M1 格式；raw index 主用，summary index 压缩对照，broken_compress 消融。
- Snippet：`Q: <prompt 截断> A: <完整 teacher_response>`（总长 ≤200 字符；答案优先，保证 RAG 上下文含答案）；路径 `teacher/<task>/<id>`、`train_synth/<id>`。
- RAG 模板与 H2 Go runtime 一致；`-no-mem-context` 关闭、`-context-hits` k、`-context-chars 1200`、`-mem-mode auto|random`。
- 消融：no_memory（无上下文）、random_retrieval（确定性随机文档）、broken_compress（摘要破坏）、no_refiner/T=0、random_routing；H2 图像 hypercube 的 permute/sparse 对照保留。

## 3. 并行试吃（Go）

- `trial_runner/`：Go stdlib 静态二进制；读 configs JSONL；`exec.Command` 并行启动 worker（`HIP_VISIBLE_DEVICES=0`），每个 trial 独立目录/日志/config；监控 `metrics.json` 早停；支持 generations、pop-size、elites、mutation/crossover、resume、timeouts；写 `results/trials/trials.csv`、best_config.json、per-family best。
- Worker：`llm_train/train_trial.py --config <cfg.json> --out <dir>`（llm-agent）与 `trial_runner/image_trial.py`（H2-128 图像）。配置含执行层（T/nodes/routing/sparsity）、记忆（RAG k/压缩）、路由（entropy/balance/tau/alpha/noise）、学习率/wd/dropout、identity oversample、data mix、seed；图像配置含固定地址 scale/route tau/entropy/T/压缩/noise。
- 搜参流程：gen0 初始 8–12 配置 → 早停 → 精英 → 变异/交叉 2–3 代 → 最优配置全量训练；所有 trial 配置/指标/日志可复算，不伪造未运行行。

## 4. Tiny-LLM 热修

- 从零（无厂商权重）：BPE 4096；6L/512d/8h/FFN1408（如试吃选更大则记录）；ctx 512–768；RAG 输入（Context+Question+Answer）；identity 过采样；训练 base/full/break/nomem；最终 ship full（RAG）并保留 base/break 供消融。
- 目标：identity held-out >80%（含 你好/你是谁/你叫什么/能力/边界/不冒充 Qwen/OpenAI）；短对话稳定；IR valid/intent 提升；code prompt-heldout compile+unit>0；function-disjoint 单独报告。
- 不硬编码：无 eval 提示/答案查表；RAG 仅检索 train 索引；eval prompts 不入 train/index；源代码扫描；no-memory/random-retrieval 对照；unseen paraphrase 评测。

## 5. 端侧 / 评测 / 验证

- Go `h2cli`：RAG index + .h2m + H1 图像派发；Linux amd64/arm64、Android x86_64/arm64、APK zero-perm；Orange Pi 实机 arm64 延迟/RSS；NPU 卸载 UNRUN（无 CANN）。
- Eval：identity（≥200，expected Hydrogen/氢 + must_refuse）、dialogue、boundary、IR（≥100）、code prompt-heldout / function-disjoint（py_compile + unit tests）、H2 baseline/teacher 对照、消融、延迟/内存；所有 n/split/UNRUN 记录。
- Verify：数据/索引无 eval 泄漏、trials 真实、模型从零、identity/IR/code 复算、消融、APK/arm64、旧 H2/H1 未改；REPORT 0 阻塞 FAIL。

## 6. UNRUN / 边界（随结果更新）

- 100k+ 数据扩展、通用聊天/代码 SOTA、画质 SOTA、Qwen 微调/打包、PyTorch/Python 端侧、在线 API、真实 Android 手机、Orange Pi NPU 卸载/CANN、API 26–33/release、能耗/热、多 seed 方差、FID/人工盲评等按实际标注 UNRUN。
## 7. 最终结果摘要与决策（2026-12-19 冻结；详见 README §0–§9 与 verify/REPORT.md）

- **数据**：teacher_train 2,104（identity 1,302 含 boundary 213/refusal 83；IR 339；code 337；memory 105；long 21）+ val 166 + test 168 = 2,438；另 lead_identity 49、code_train_synth 1,587、eval 669、code_eval 350；总计 5,093 行教师数据；4+3 条 eval/split 重复在 04:35:23Z 去重重建；0 重叠。
- **RAG**：train-only Q/A 索引 3,445 docs（2,620,491 B sha 9c46cb9e…）；K=3/C=600/max_seq 1024；19/19 泄漏 PASS；ALL hit@1/5/10 66.39/86.99/91.50；identity answer-in-context 92.72%；random/broken 崩塌；summary 略降。
- **试吃**：Go runner 完成 46 行（32 LLM：18 gen0 短预算 + 4 refine + 4 hotfixed-short + 4 gen2 mutations + 2 gen3 crossovers；14 image：H2 r2 baseline + 9 + 4 mutations）；OOM 11 失败归档、不进 canonical；batch8×g4 / b16×g2；hotfixed 最佳 LLM refine = t16_mix_small_ref（val 3.102），全表最低 val = g3_cro_0046（2.600，base-data crossover）；最佳 image = T0 15.187 < H2 r2 18.2107；最终 4 模型用预注册参考配置（非 trial-best），文档明示。
- **tiny-LLM v3**：base identity 86.57%（refusal 82.41/nonref 89.37）、hc 85.45（75.0/92.5）、hc_rand 82.84、nomem 63.81；dialogue base 84.82/hc 73.21；**目标 >80 达成（base/hc/hc_rand）**。RAG-off/random/summary/broken 均掉点（base off 14.55、hc 32.46；random 63–68；broken IR 7.26%）。
- **代码/IR**：PH unit pass 28/46 (base)、19/39 (hc)、34/54 (hc_rand)，pass_all 9.5–17.0%；FD unit 0%（保留训练函数名）、FD compile 50.7–86.7%；**IR 未超过 H2**（valid 83.8–89.9 vs H2 92.18；intent 33–43 vs 64–73；semantic 0–3.35 vs 26–41）——明确负结果；hypercube LLM 无稳定收益（base 最简单/推荐；hc_rand 未崩），H2 图像执行层仍成立（no_exec −3.2 dB；permute −3.27/0 同；sparse 104/150）。
- **端侧**：APK 106,063,264 B 0d130c18…（零权限/离线；内嵌 hc f9d50709、index 9c46cb9e、h1_128 fb015840）；模拟器 selfcheck 25/25 + 7/7 与 host 一致；Orange Pi arm64 hc decode 35.55 ms/tok（t4）/43.13（t1）、RSS 179MB、selfcheck 25/25、image PNG 相同；NPU UNRUN；单模型发货集约 208MB，全产物约 470MB < 0.75GB。
- **v1/v2/v3 故事**：v1 refusal oversample 1.0（base 80.6/hc 63.8）→ v2 4.0（base 79.85，非拒绝 81.9，重复循环）→ v3 1.5 + 1500 步（base 86.57/hc 85.45）；v1/v2 归档；base 曾发生 04:54 导出竞态（step1400 824dbe8b），05:04 用保留的 step1500 ckpt 重导出 711c3139，最终只认 711c3139；hc/hc_rand/nomem ckpt-exact。
- **验证**：独立 verify（数据/索引/模型/trials/评测/APK/Orange Pi/旧目录）；裁决与残余见 verify/REPORT.md。