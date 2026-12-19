# Hydrogen H2-hotfixed2 — 修复轮设计（DESIGN_HOTFIX2 v1.0）

> 目标：只修 H2-hotfixed 的硬失败（P0 strict identity；P1 数据 5k–7k/containment；P2 IR/FD/memory；P3 100+ trials；P4 端侧/NPU）。不覆盖 H1/H2/h2-hotfixed；AGPL-3.0；教师仅数据源。

## 1. P0 诊断与修复

- **先证伪长度假设**：v3 四模型在 identity_eval 268 上 strict@96 与 strict@160 **逐位相同**（base 73.51 / hc 76.87 / hc_rand 82.46 / nomem 61.19）；hc/base 失败条目数与截断无关（loops/错误拒绝措辞）；严格评分要求强拒绝线索或短拒绝开头且无 helpful-offer。loose keyword 会把“不能+继续帮忙”误判为拒绝。
- **修复**：canonical strict-compatible 短拒绝 SFT（每拒绝行 2 变体，共 936 条；zh “抱歉，我无法提供这类帮助。” / en “Sorry, I can't help with that.” 等）；identity_oversample 3.0；refusal_oversample 1.0；2200 步、bs16×ga2、early_stop=0、warmup 200、id3.0、task IR/memory/long 2.0；max_seq 1024、K=3/C=600、seed 20261225。
- **结果**：v4 base 82.84 / hc_rand **87.69** / hc 78.73 / nomem 70.52（strict）；Go h2cli strict@96 与 Python 精确一致（87.69、82.84）；official max_new=96；rp1.15/N4 无收益，默认 off；96/160 相同。
- **发布决策**：P0 规则 = strict 与 Go runtime 均 >80；v4 hc 失败 → v4 hc_rand（87.69）为 identity-target 发布（APK 内嵌）；v3 hc_rand（82.46 strict+Go，IR/code/dialogue 更均衡）保留为平衡回退；v4 base 82.84 亦过但未嵌入。**双发布**。

## 2. P1 数据 5k–7k + containment

- 补数据 ~2,800 raw：短 identity/refusal、IR 全 intent、code FD 46 家族 562、memory 401、long 120；baseline 2,438 保留。最终 teacher **5,199**（train 4,488/val 363/test 348）；lead 47；code_fd 562；synth 1,587；eval 字节不变。
- containment：0 raw-all-incl-short（含 <8 字符短 eval prompt）、normalized/compact/token3（distinctive）、Q-line/ids/answers、val/test（current+baseline）、code_fd vs val/test/eval；13 teacher +2 lead 行删除；289 containment/near-dup +18 split 删除；verifier 独立复核 0；旧 2,438 快照保留。
- 约束：raw-all for all; normalized/compact/token3 for distinctive（>=8 chars/>=3 tokens）；short exact/Q-line/id only + list（否则 “Yo!”→“yo” 会误伤全 identity 语料）；短 prompt 列表见 guard_report。

## 3. RAG/记忆

- 新 canonical index `h2_hotfixed2_rag_raw.h2mi` 5,118,420 B `75949175…`；6,316 docs（identity 2,200/IR 760/code 2,925/memory 329/long 103）；summary `283d1705…`、broken `ed8e3487…`；guard 0；泄漏 38/38；Go/Python parity 0；memory_eval 检索覆盖 any memory doc 100%，answer ctx any 53.6%。
- **memory_eval LLM 0%**：v4 虽加载 memory/long（896 例，4%），但未学会；RAG-off 掉点成立（hc RAG-off identity 5.97%）。P2 memory 未达成。

## 4. P2 IR / code FD / v4 回归

- v4 训练 mix：identity 9,843（44%）/IR 7,878（35%）/code 3,812（17%）/memory+long 896（4%）；2200 步约 3.1 epochs（v3 6.2）；identity 过采样 + nameaug 稀释复杂任务。
- 回归：IR hc_rand valid 80.45/intent 48.04（v3 84.92/46.93；H2 92.18/65.92）；code PH pass-all 0%（v3 17.0%；compile 12.02% vs 86.5%）；FD 0%；dialogue 70.54%（v3 75.0%）；memory 0%。**v4 不是整体升级，是身份/拒绝特化模型。**
- FD 尝试：code_fd_train 562 + 900 RAG name-adaptation（context 改名、target 重命名、compile 校验）；仍未过 0%（模型保留训练函数名/代码语法退化）。
- IR 尝试：teacher IR 946 + synth 2,993、task oversample 2；仍退化。

## 5. P3 试吃（122 行）

- 100 gen0 + 8 evolution（4 mutate + 4 crossover，top-4 elites）LLM =108 + image 14 沿用 round1 =122；117 completed +5 early_stop；OOM=0；configs==config_used 122/122；trials.csv `8da5fa39…`。
- 数据 = hotfixed1 data_raw（6,108），非 v4；best LLM `llm_g2_cro_0120` val 5.0703（hotfixed1-val）；top initial g0_002 5.1868；最优为 no-refiner/random 配置；**无证据 refiner 优于 no-refiner**；trial-best 非最终 v4；trial held-out eval UNRUN。
- image 14 未重跑；canonical H2 r2 18.2107；best T0 15.187；trial 均 < r2。

## 6. P4 端侧

- APK `hydrogen-h2-hotfix2-debug.apk` 106,440,105 B `fd6d7ffa…`（org.hydrogen.h2.hotfix2；零权限/无 INTERNET；内嵌 v4 hc_rand 0cfd5fe1 + index 75949175 + H1）；emulator 7/7；Go strict 87.69；Orange Pi arm64 29.59ms/tok(t4)/44.04(t1)、RSS 179,692KB、image PNG 同；NPU UNRUN（无 sudo/CANN；npu-smi 310B4 Alarm）。

## 7. 验证与边界

- 独立 verifier（见 verify/REPORT.md）核对：数据/data_raw/index 0 containment、模型 ckpt/Go parity、strict 复算、trials 122、APK/Orange Pi、旧 H1/H2/h2-hotfixed 未改。
- UNRUN：100k+、350 t/s、MTP、>2048、真实 Android/arm64/API26-33、NPU、能耗/热、人工盲评、LPIPS/CLIP、trial held-out、教师全量 refs、通用聊天/代码 SOTA、memory_eval 训练修复、IR/FD 修复。
- 下一步（未做）：balanced v4（降低 identity 过采样/nameaug、提升 IR/code/memory epochs 或分任务 adapter）；memory 输出格式/任务隔离；FD 函数名适配；NPU CANN。
