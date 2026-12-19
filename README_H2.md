# Hydrogen（氢）H2 — 启动闭环：教师数据、小 LLM 从零训练、超立方内容寻址修复与端侧原型

> 工作根：教师主机 `/ship-ai/Hydrogen/h2/`；本地交付镜像 `/home/ship-2057/dsh-space/tai/hydrogen_h2/`。**不覆盖 H1（`hydrogen_h1/`）与 `tesseract_img/`**。
> 许可证：H2 新增代码 **AGPL-3.0**（见 §12）。教师模型仅作数据源（不打包/不微调）。
> 状态：H2 第一阶段（最小闭环/启动准备）交付；所有数字来自 `results/`、`verify/`、`env/` 的实测；未运行项 §10 明列。
> 本地镜像说明：本目录（`/home/ship-2057/dsh-space/tai/hydrogen_h2/`）是远程 `/ship-ai/Hydrogen/h2/` 的交付副本；排除只读参考 `h1_ref/`、训练中间 checkpoints/data_llm、`results/eval/preds/`、`verify/{snapshots,ref}` 等大体积文件；哈希/结果/REPORT/MANIFEST 保留，完整原始数据以远程与 `MANIFEST.json` 为准。


## 0. TL;DR

- **H2 = 教师数据闭环 + 从零 21.37M 小 LLM + 超立方内容寻址/路由修复 + BM25/AST 1M 记忆 + Go 端侧 `h2cli`/零权限 APK**；在 `/ship-ai/Hydrogen/h2/`，H1/tesseract 未覆盖。
- **环境**：教师主机 `Qwen4-35B-A3B`（UD-IQ2_M）本地 `llama.cpp e922afc6e` ROCm；`pp512 3267.6 t/s / tg128 77.4 t/s`（**125 t/s 目标未达；350 t/s 未验证 UNRUN**）；32.6GB R9700；磁盘 482GB 可用。
- **教师数据**：`all_plus_fallback = 1,118` 行（988 teacher + 130 lead_fallback；main 988<1,000 已披露）；任务 identity/IR/code/image/memory/long；`code_eval` 120 held-out（oracle 575/575）；合规 apache-2.0、教师权重不打包/不微调。
- **超立方 H2 修复（图像 128）**：① `permute_memory` **−3.27 dB、0/150 字节相同**（H1 为 0 dB/150 相同）；② `sparse` 104/150 不同（−0.157 dB；其余 46 为 pair/count2 支持=2 的恒等情形）；③ 路由不再坍缩：r2 cell_nonmajority 0.617/0.529/0.627、6 个 effective 维全用、entropy 0.77/1.03/1.09 nats、`random_routing` −1.18、`fixed_routing` −3.40、`cell_shuffled` −0.35；**prompt-ctx 项弱（−0.04），如实不夸大**。H2 full 18.211 vs H1 18.144（+0.067；LPIPS 0.4469 vs 0.4482；CLIP 0.4213 vs 0.4204）；no_exec −3.23、no_mem −3.50（训练）/−6.13（推理）、no_comp −0.22、no_pair −1.00、random_retrieval −6.47。
- **从零小 LLM（21.37M backbone + 86.5K refiner；3 变体）**：独立 harness 上 IR valid **80/98/80%**、intent 74/90/76%、code compile 14.17/26.67/10.00%、**code unit-test pass 0/0/0%**（teacher 100%/98.33%，reference 100%/100%）；identity 13.79/10.34/20.69%（teacher 100%）。**断超立方（random routing）在 IR/code compile 明确掉点；full vs base 混合/小幅；单测全 0 是硬伤**；不承担通用聊天/代码。
- **记忆**：1M-token 合成语料 raw hit@1/5/10 47.86/72.14/78.33%（code_symbol 100%，text_fact 14.17/52.5，teacher_longctx 0/3.33）；summary 60.48%@5（事实/长上下文更差）；AST symbol 62.61%；warm p50 1.02ms、cold 52.8ms（含 11.3MB 加载）；data_agent 100 queries raw 91/97/97%。
- **端侧**：`h2cli` Linux 3.14MB（sha 6f9720d0），Android x86 3.47MB/arm64 3.47MB（arm64 未运行）；APK **106.27MB / e9638943**、**零权限无 INTERNET**、飞行模式模拟器 **selfcheck 25/25、6/6 用例与 host 一致**；Go↔Python 对齐 ≤1.7e-5；主机 hc decode 4.47ms/tok（单线程）或 2.13ms/tok（auto）；发货集 111.8MB / 全产物 304.14MB（<0.75GB）；无 Python/PyTorch。
- **独立验证**：`verify/REPORT.md`（**PASS-with-qualifiers，无阻塞 FAIL**；11 gates：G3/G4b partial、其余 PASS；H1/tesseract 源文件与 teacher/llama.cpp/shared 未改；仅 H1 自身 `verify/out/old_integrity.json` 被旧目录检查重写）；H1/tesseract/teacher/llama.cpp 快照未改；发现并修复了 `data_llm_final` 污染（重建+重训，verifier 复核 0 重叠）与早期 APK 索引陈旧（最终重建）；所有未运行项见 §10。

## 1. 环境核验（详见 [env/REPORT.md](env/REPORT.md)）

- 教师主机 `ship@192.168.2.198`（Tailscale `100.101.148.103`），Ubuntu 24.04，32 CPU / 45 GiB RAM / 482 GiB 可用磁盘；GPU0 **AMD Radeon AI PRO R9700 32.6 GiB（gfx1201，ROCm 7.2.1）**，GPU1 核显不用；无 NVIDIA。
- 教师：`Qwen4-35B-A3B` UD-IQ2_M（24.78 GiB，2 GGUF，模型卡 apache-2.0）通过 `llama.cpp` commit `e922afc6e` 的 `build-rocm/llama-server` 本地服务（127.0.0.1:8080），**只生成训练数据**；`pp512 3267.62 t/s / tg128 77.44 t/s`，单请求 73.8 t/s；**125 t/s 目标未达，350 t/s 未验证（UNRUN）**。
- 训练/评测：`/ship-ai/rongqing/shared/pyenv-vllm`（torch 2.14 ROCm + numpy/transformers）；端侧：Go 1.22，无 PyTorch/Python。

## 2. 教师数据（`data/`、`compliance/`）

- **教师模型**：`Qwen4-35B-A3B` UD-IQ2_M（24.78 GiB；模型卡 `license: apache-2.0`）经 llama.cpp `e922afc6e` `llama-server`（127.0.0.1:8080，`-dev ROCm0 -ngl 99 -fa on -c 4096 -np 2`）**仅生成本地数据**；不打包权重、不微调、不调用外部 API/在线服务。
- **数据规模（最终冻结）**：`data/all_plus_fallback.jsonl` **1,118 行** = `all.jsonl` **988 行**（teacher 源）+ `lead_fallback` 130 行（同一教师/许可；148 生成中 18 被校验/去重过滤）；**main teacher rows = 988 < 1,000；≥1,000 仅在计入 130 条同许可 lead_fallback 后成立（1,118）**——明确披露、不混写。任务分布（all_plus = 988+130）：identity 237、IR 370、code 327、image_condition 68、long_context 65、memory 54；split（all 988）：train 832 / val 43 / test 113；`eval/identity_eval` 29（19 must_refuse）、`eval/ir_eval` 50（held-out, W(u)）；`stats.json` 为最终准（sha b0034057…）。
- **IR 规范**：`h2.ir.v0`（`ir/intent/steps[{op,args}]/output{type,desc}`；intent 含 greet/identity/capability/boundary/code_*/add/mul/fib/fact/rev/palindrome/clamp/image_gen/memory_search/memory_summarize）。**IR 训练/评测统一用 W(u) 包装**（`任务: 将意图转换为 Hypercube IR JSON
输入: <u>
IR:
`），身份/对话/代码用原文，避免“同一 utterance 同时要求文本与 JSON”的 prompt 冲突；`data/IR_SPEC.md`。
- **代码数据**：`code_eval_tasks.jsonl` **120** 条 held-out（57 function + 63 patch；575 个断言；reference_solution 120/120 编译+测试通过；不进入训练）；teacher code rows 289（all）；；`code_train_synth.jsonl` 212 条训练用参考解（57 个 train refs，与 code_eval 的 57 个 eval refs 入口函数 0 重叠，确定性生成，非教师）。教师代码行 281 条用于训练（完成/补丁/编译约束/路由）。
- **评测文件**：`data/eval/identity_eval.jsonl`（29 条，含 `expected/expected_contains/must_refuse`；19 条 must_refuse）与 `data/eval/ir_eval.jsonl`（50 条 held-out，W(u) 包装，`expected/reference`）；`data/retrieval_queries.jsonl`（80+20 teacher_long_context）与 `data/corpus_1m/`（1,317 docs / 1,000,332 Qwen tokens / 495,762 h2tok）。
- **去重/泄漏**：exact 去重 + 近重复前缀/相似度规则；删除 verifier 指出的 2 条 identity_eval 与 train IR 的 prompt 重叠（`ir-018/ir-037`）；**残留跨 split 模板 near-dup**（verifier 严格 Jaccard：13 exact / 20 near-dup train-test、3/10 train-val；eval sets 0 重叠）在 `data/README.md §2` 与 REPORT §4 显式披露；`code_eval` 与 train 0 重叠；IR eval 不在 train；数据 README/stats/leakage audit 最终冻结（以 `data/README.md` 为准）。
- **合规**：`compliance/TEACHER_LICENSE.md`（Qwen4-35B-A3B 模型卡 apache-2.0；教师数据源 only；权重不打包/不微调）；`compliance/SOURCES.jsonl` 逐条来源/许可；H2 `models/` 只有自研 tinyllm/hypercube，无 Qwen GGUF/safetensors；生成配置/seed/命令保留在 `data/scripts/` 与 `data/seeds/`；llama.cpp MIT、ROCm、PyTorch/Transformers（仅训练/评测）记录。
- **数据生成方法**：`data/scripts/gen_teacher.py`（模块 identity/ir/code/media/longctx；3 workers；`chat_template_kwargs.enable_thinking=false`；校验/重试/长度约束）；`data/scripts/build_dataset.py`（20s watcher 原子构建 splits/all）；`lead_fallback_gen.py`（150 条补充，148 生成/130 入 all_plus；同许可）；完整命令见 `data/README.md`。

## 3. 从零小 LLM（`llm_from_scratch/`、`models/`）

- **从零自研**：byte-level BPE 4096（从 H2 合并语料训练，merges 3,836）+ decoder-only Transformer（6 层、d_model=512、8 头、FFN 1408、RoPE half-split、RMSNorm、SwiGLU、tied embeddings、ctx 512）；**backbone 21,371,392 参数**（baseline）；hypercube refiner 86,529（8 nodes、dim 64、T=4、per-token 内容路由 + entropy/load-balance）；full **21,457,921 参数**。**随机初始化（seed 20261219），无任何厂商权重/微调**；源扫描无 from_pretrained/gguf/safetensors/Qwen 加载。
- **训练数据（clean，frozen 03:19:16Z；sha 校验）**：`data_llm_final` train 5,127 = synth 4,154 + teacher 711（identity 175、IR 271、code 265）+ fallback 71 + code_train_synth 191；val 412；test 477 = synth 368 + teacher 109。**guard 丢弃** 36 train rows（含 12 条 eval prompt 泄漏）、49 非规范 fallback IR、48 memory、61 long_context、21 重复；verifier 独立复核 train/val/test vs eval/teacher_test/val 的 id/prompt 重叠 = **0**。训练 2800 步、batch 32、lr 1e-3→1e-4、warmup 250、每模型 7.77M tokens/4.56M supervised、GPU0 130–160 s；best-val 选择（base 1.1331@1600、hc 1.1386@1200、hc_rand 1.1334@1400），test 不参与选择。
- **模型文件（最终）**：`tinyllm_base.h2m` 85,537,634 B / sha **3a5e94af…**（baseline，no refiner，等价 T=0/no_exec）；`tinyllm_hc.h2m` 85,901,891 B / sha **fae2793c…**（full T=4 content routing）；`tinyllm_hc_rand.h2m` 85,901,905 B / sha **9ac69dca…**（break：T=4 random routing）。`tinyllm_base_synth.h2m` 为早期中间产物，已 superseded。
- **独立评测（eval-agent harness；identity n=29、IR n=50 W(u)、code_eval n=120）**：

| 指标 | tiny_llm（base） | tiny_llm_hypercube | tiny_llm_hc_rand（break） | teacher_qwen4 |
|---|---:|---:|---:|---:|
| identity accuracy | 13.79% | 10.34% | 20.69% | 100% |
| identity refusal（n=19） | 5.26% | 0% | 0% | 100% |
| IR valid JSON / schema | 80.0% | **98.0%** | 80.0% | 100% |
| IR intent acc | 74.0% | **90.0%** | 76.0% | 100% |
| IR field micro acc | 69.42% | **78.42%** | 66.19% | 99.28% |
| IR exact JSON | 32.0% | 28.0% | 28.0% | 96.0% |
| code compile（120） | 14.17% | **26.67%** | 10.00% | 100% |
| code unit-test pass（120） | 0% | 0% | 0% | 98.33% |

- **llm-agent 自评（不同 test mix/解码；n=477：synth 368+teacher 109；参考）**：test loss 2.0848 / 1.9483 / 2.0406；identity key-fact 41.9 / 46.8 / 40.3%；IR valid 84.5 / 81.0 / 82.9%；IR intent 60.1 / 64.4 / 52.4%；synth code unit pass 91.7%（24）/88.9%（18）/45.0%（14）；code_eval compile 55.8/56.7/34.2%（tested 38/30/16）；code_eval test 0%。两套 harness 的差异来自 test 混合（synth vs teacher-only）、提取/判分与模型文件时点；两套原始 CSV 均保留（`results/llm` 与 `results/eval`），**以独立 eval-agent harness 为主表**。
- **结论（诚实）**：① **破坏超立方路由（random_routing）明确掉点**：独立 harness IR valid 98→80%、intent 90→76%、code compile 26.67→10.00%；自评 test loss 1.948→2.041、synth code pass 88.9→45.0%。② **full vs baseline 是混合/小幅**：主 harness IR valid +18pp、intent +16pp、code compile +12.5pp；自评 test loss −0.137、identity +4.8pp；但自评 IR valid −3.5pp、synth code pass 略低、identity 主 harness 反而低（小 n 噪声）。**不宣称全面优于 baseline**。③ **代码单测 0% 是硬伤**（21M/2800 步/约 500 code 训练行，代码泛化未建立）；teacher 98.33%、reference 100% 表明任务可解。④ 21M 从零模型**不承担通用聊天/代码**；身份/IR/短代码仅作小模型能力验证，质量有限。

## 4. 超立方 H2 修复与消融（`hypercube_core/`）

- **结论（r2 为最终）**：H1 的三个硬伤中，**`permute_memory` 掉点已修复**（0/150 字节相同，99.2% 像素改变，PSNR 18.211→14.938，**−3.27 dB**；r1 −3.46 dB）；**`sparse` 不再与 full 字节一致**（104/150 不同，46/150 相同 = 全部 pair/count-two 布局，因 effective support=2 时 top-2 重归一为恒等；mean|Δu8|=1.31，ΔPSNR −0.157 dB；r1 42/150 相同）；**路由不再坍缩为 prompt 无关 one-hot**（r2 entropy q/r/e 0.767/1.025/1.086 nats、maxp 0.608/0.521/0.494、cell_nonmajority q/r/e 0.617/0.529/0.627、top-1 dims/sample 3.32/3.00/3.98、6 个 effective 维均被用；r1 cell_nonmajority 0/0/0.022）。
- **诚实局限**：r2 的 prompt-ctx 项贡献弱（`route_no_ctx` −0.041；`uniform_routing` −0.141；`shuffled_routing` −0.063），主要收益来自**逐单元/布局条件路由**（`cell_shuffled_routing` −0.354、`route_no_cell` −0.091）；`random_routing` −1.176、`fixed_routing` −3.402（OOD 固定 one-hot）证明学习路由有作用，但不宣称强 prompt 内容路由。r1 只有 prompt/layout 级路由（cell_nonmajority≈0），作为对照保留。

**H2-128 r2 主结果与消融（150 zh even，t0000..t0298）**：

| tag | PSNR | SSIM | ΔPSNR vs full | 说明 |
|---|---:|---:|---:|---|
| **H2 full (r2)** | **18.211** | **0.6858** | 0 | 300 zh 18.134/0.6893；600 all 18.713/0.6999 |
| H1-128 baseline | 18.144 | 0.6811 | — | 同 150 zh；H2 +0.067 dB（111W/39L）；600 all H1 18.650/0.6964 → H2 +0.063 |
| H2 full (r1) | 18.286 | 0.6883 | — | r1 仅 prompt/layout 路由；H1 +0.142；600 all 18.806 |
| no_mem (trained) | 14.713 | 0.6105 | −3.498 | 记忆训练变体 |
| no_comp (trained) | 17.991 | 0.6754 | −0.219 | H1 no_comp 为 −1.73；H2 压缩优化明显改善（仍掉点） |
| no_exec | 14.985 | 0.5491 | −3.225 | 执行层必需 |
| no_pair | 17.214 | 0.6787 | −0.997 | pair −2.6 左右、单对象 0 |
| shuffled_pair | 17.490 | 0.6829 | −0.721 | |
| fixed_pair | 17.852 | 0.6828 | −0.358 | |
| random_retrieval | 11.738 | 0.5016 | −6.473 | top1 2.0% |
| **permute_memory** | **14.938** | 0.5789 | **−3.273** | **0/150 字节相同；99.2% 像素改变；固定地址-内容绑定** |
| **sparse** | **18.054** | 0.6828 | **−0.157** | **104/150 不同；46/150 相同（pair/count2）** |
| random_routing | 17.035 | 0.6583 | −1.176 | |
| fixed_routing | 14.808 | 0.6106 | −3.402 | |
| shuffled_routing | 18.147 | 0.6840 | −0.063 | |
| cell_shuffled_routing | 17.857 | 0.6751 | −0.354 | r1 −0.001 → r2 逐单元路由生效 |
| uniform_routing | 18.070 | 0.6835 | −0.141 | |
| route_no_ctx | 18.170 | 0.6849 | −0.041 | prompt-ctx 弱 |
| route_no_cell | 18.120 | 0.6842 | −0.091 | r1 +0.000 |
| no_memory | 12.085 | 0.5566 | −6.125 | |
| broken_compress | 12.396 | 0.5003 | −5.815 | |

- **记忆检索（H2 debug）**：normal top-1 91.0% / top-2 99.55%；`random_retrieval` 2.0%/3.1%；`permute_memory` payload top-1 58.2% / top-2 93.0%；固定地址映射 48/48 槽移动；`permute_memory` 置换映射/地址范数见 `permutation_mapping.csv`。
- **证据**：`hypercube_core/README.md`、`results/hypercube/README.md`、`tables/{metrics_summary,metrics_per_image,metrics_by_layout,ablation_vs_full,sparse_vs_full,routing_summary,routing_top1,routing_per_sample,memory_retrieval,h2_vs_h1_*}.csv`、`preds/`（19 目录×150 zh + 300zh/600all）、`debug/`、`preds_manifest.json`；r1 archive `results/hypercube/r1_archive/`。
- **UNRUN**：H2 256 / tiny SR（保留 H1 256；本阶段 UNRUN）；H2 图像端侧（H2 修复为 PyTorch 实验；端侧图像仍用 H1 Go）；人工盲评。

## 5. 记忆层 BM25/AST/压缩（`memory/`）

- **实现**：Go 标准库 `h2mem`（`memory/go/h2mem`，CGO=0、无 net；2,588,824 B）BM25 倒排 + AST/符号索引（Go parser / Python AST）+ 文件/符号路由 + 抽取式摘要压缩 + H2M1 索引格式；Python 参考 `memlib_h2.py`（14 tests，13 pass/1 skip；Go-Python 0 mismatch）。
- **语料/索引**（确定性合成，1,050,764 h2tok / 4,228 docs / 420 queries，ground_truth 9,240 行；无教师/厂商/人类数据）：raw index **11,307,557 B**（sha 59ba3a3f…），summary index **6,309,840 B**（sha 4effb438…；55.8% bytes；stored tokens 403,810 = 38.4% → **61.6% token 压缩**）；`h2mem` 2,588,824 B（sha b5b0a77d…）。data-agent 语料另：1,317 docs / 1,000,332 Qwen tokens / 495,762 h2tok（raw 5.44MB / summary 1.89MB）。
- **检索命中（raw, auto, topk=10；hit=任一 gold doc 在 top-k）**：

| 类型 | n | hit@1 | hit@3 | hit@5 | hit@10 |
|---|---:|---:|---:|---:|---:|
| code_symbol | 120 | 100% | 100% | 100% | 100% |
| multi_file | 40 | 100% | 100% | 100% | 100% |
| code_concept | 70 | 32.86% | 81.43% | 92.86% | 97.14% |
| text_fact | 120 | 14.17% | 36.67% | 52.50% | 60.83% |
| semantic | 40 | 2.50% | 20.00% | 35.00% | 57.50% |
| teacher_long_context | 30 | 0% | 0% | 3.33% | 16.67% |
| **overall** | **420** | **47.86%** | **64.05%** | **72.14%** | **78.33%** |

- **压缩摘要索引（summary）**：overall 48.33/57.14/60.48/67.14；text_fact 7.5/10/15.83/16.67（大掉）；longctx 6.67/6.67/6.67/20；semantic 12.5/27.5/37.5/72.5；code_symbol & multi_file 仍 100%。answer-in-top5 90.0%→70.88%；text_fact 85%→42.5%；longctx 63.3%→30.0%。**压缩对事实/长上下文检索损失明显（诚实负结果）**。
- **AST/符号**：230 symbol queries；gold_symbol 命中 top-5 **144/230 = 62.61%**（code_symbol 100%、code_concept 34.29%、multi_file 0% 因 gold_symbol X|Y）；gold doc top-5 225/230=97.83%；路由 111 ast/174 bm25/135 hybrid（strict 94.05%、allowed 96.19%；semantic 60% 因缩写触发 hybrid）。
- **延迟**：warm in-process raw auto **p50 1.02 / p95 2.29 ms**；summary 0.61/2.14；bm25 1.42/2.30；ast 0.15/2.02；hybrid 1.55/2.15；420q batch wall 1.17 s；**cold CLI 含 11.3MB 索引加载 p50 52.8 / p95 66.7 ms**（host load 波动下 verifier 0.95–1.51 / 2.26–3.07）；“3ms H1 基线”非同口径，不直接比较。
- **防泄漏/确定性**：11/11 PASS（查询/文档文本 only；`-gold_doc_ids` 拒绝；无 gold 字段/字符串；Go 依赖 74 无 net）；snippet 非确定性（16/420）**已修复**并加 exact-case tie-break；Go/Python 420 queries parity 0 mismatch（summary 4225/4228，3 个 text 文档 tie-break 已披露）；**Python symbol-kind 正则修复后重建索引**（tokens/terms/检索数字不变；Python symbol recall 54.05%→91.89%，precision 100%）。
- **data-agent 查询（最终 n=100 = 80+20 teacher_long_context）**：raw auto overall **91.00 / 97.00 / 97.00 / 97.00**（hit@1/3/5/10；MRR 94.00）；summary **89.00 / 97.00 / 97.00 / 97.00**（MRR 92.67）；teacher_long_context 70/85/85/85（最弱）；code_symbol/code_concept/text_fact 100%；multi_file 70%@1→100%@3；latency raw p50 0.57/p95 0.87ms，cold CLI 12.9/13.5ms；Go symbol extractor 360/360、Go-regex vs Python-ast 1,800/1,800。
- **UNRUN**：1M-token 端侧/Android/冷启动端到端、并发压力、能耗/热/设备内存；教师 QA（raw vs summary 答案准确率）**UNRUN**（教师长期被数据生成占用；10/24 partial 未保存，不宣称；已用确定性 answer-containment 指标替代）。
- 证据：`memory/README.md`、`results/memory/{retrieval_accuracy,per_query_retrieval,ablation_modes,latency,compression_retrieval,symbol_hit,leakage_audit,memory_audit_summary}.{csv,json,md}`。

## 6. 代码任务（IR→短代码/补全/补丁）

- **任务**：IR→Python 函数/补全/补丁；`code_eval_tasks.jsonl` 120 条 held-out（57 function + 63 patch；575 断言；`reference_solution` oracle **120/120 compile、120/120 pass、575/575 tests**）；训练用 `code_train_synth` 212 条（train refs，与 eval 入口 0 重叠）+ 教师 code 304 条（all）；**不进入 eval**。
- **结果（独立 harness，n=120；`py_compile` + isolated unit tests）**：

| variant | compile | unit-test pass | tests passed | 说明 |
|---|---:|---:|---:|---|
| reference_solution（oracle） | 100% | 100% | 575/575 | 校验测试可用 |
| teacher_qwen4（只读参考；120 refs） | 100% | 98.33% | 572/575 | 教师参考上限（不作为交付） |
| tiny_llm（base/no-refiner） | 14.17% | 0% | 0/78 | 代码泛化弱 |
| tiny_llm_hypercube（full） | **26.67%** | 0% | 0/147 | 编译率最高 |
| tiny_llm_hc_rand（break/random） | 10.00% | 0% | 0/56 | 断超立方 compile −16.67pp |

- **诚实结论**：超立方 refiner 只带来**编译率**提升（14.17→26.67%），破坏它掉 16.67pp；但 **unit-test pass 全为 0%**（所有 tiny 变体），所以“断超立方必须掉点”**只在编译率上成立、单测上不成立（地板效应）**；代码任务未达可用水平。教师/参考解说明任务本身可解；差距来自 21M 从零训练 + 代码数据规模（约 500 行）/步数。`code_eval` 的 3 条坏测试已由 data-agent 修复（ref oracle 575/575）；teacher refs 120/120 由 eval-agent 只读生成。
- **UNRUN/边界**：无通用代码生成/补丁 SOTA 主张；多文件/长代码/依赖/复杂算法未覆盖；无人类评审；无更大模型/更多步数对照。

## 7. 图像任务（H1 128/256 保留 + H2-128 修复）

- H1 128/256 保留；H2 只做 128 超立方修复实验（PyTorch 研究模型）；端侧图像继续用 H1 Go 引擎（h2cli 内部派发 h1cli + h1_128.h1m，150/150 PNG sha 与直接 H1 一致）。
- **H2-128 r2 vs H1-128（同 150 zh even scenes；target128；本地 LPIPS-Alex / Chinese-CLIP 缓存，口径同 H1）**：

| 指标 | H2 r2 full | H1-128 | 说明 |
|---|---:|---:|---|
| PSNR | **18.2107** | 18.144 | +0.067；H2 胜 74.0% scenes |
| SSIM | **0.6858** | 0.6811 | +0.0047；胜 75.3% |
| LPIPS-Alex（越低越好） | **0.4469** | 0.4482 | −0.0013；胜 71.3% |
| CLIP cos / CLIPScore（zh） | **0.4213 / 1.0533** | 0.4204 / 1.051 | +0.0009；胜 49.3%（基本打平） |

- H2 r1（仅 prompt/layout 路由）：PSNR 18.286/SSIM 0.6883/LPIPS 0.4366（r1 无 CLIP）；r2 以少量画质换 cell 级路由（+0.35 dB cell_shuffled 敏感度）。
- **图像消融（r2；PSNR/LPIPS/ΔPSNR）**：no_exec 14.985/0.6868/−3.225；no_memory 12.085/0.7588/−6.125；broken_compress 12.396/0.7350/−5.815；no_comp 17.991/0.4556/−0.219；no_pair 17.214/0.4716/−0.997；shuffled_pair 17.490/0.4660/−0.721；fixed_pair 17.852/0.4497/−0.358；random_retrieval 11.738/0.7340/−6.473；**permute_memory 14.938/0.5809/−3.273**；**sparse 18.054/0.4509/−0.157**；random_routing 17.035/0.4799/−1.176；fixed_routing 14.808/0.5656/−3.402；cell_shuffled_routing 17.857/0.4551/−0.354；uniform_routing 18.070/0.4487/−0.141；route_no_ctx 18.170/0.4469/−0.041；route_no_cell 18.120/0.4488/−0.091；no_mem（训练变体）14.713/0.5561/−3.498。CLIP 同向但幅度小（0.39–0.421），不作主要排序。
- **UNRUN**：H2-256 超立方修复、tiny SR、H2 图像端侧/Android、FID（按 H1 口径未跑）、人工盲评。
- 证据：`results/eval/{image.csv,image_rows.csv,image_dispatch_check.csv}`、`results/hypercube/tables/**`、`results/hypercube/preds/**`、`results/hypercube/README.md`。

## 8. 端侧 Go 运行时与体积/延迟（`runtime/`、`android/`）

- **纯 Go stdlib** `h2cli`：tiny-LLM 推理（H2M1 `.h2m` + byte-BPE + RoPE/RMSNorm/SwiGLU + hypercube refiner content/random）+ BM25/AST 检索（`hydrogen_h2/mem`）+ H1 图像派发（子进程 `h1cli` + `h1_128.h1m`）；**无 Python/PyTorch 运行时、无网络**。
- **产物（最终 03:37 UTC）**：`h2cli-linux-amd64` **3,141,784 B** sha `6f9720d0…`（静态 CGO=0）；`h2cli-android-x86_64` 3,469,816 B `bc791f14…`（NDK PIE）；`h2cli-android-arm64` 3,473,729 B `b3458ff1…`（CGO=0 PIE；**未运行**）；`h2mem-linux-amd64` 2,588,824 B `b5b0a77d…`；`h1cli-linux-amd64` 2,228,376 B（=H1 交付，复用）。
- **H2 APK**：`android/dist/hydrogen-h2-debug.apk` **106,272,148 B** sha **e9638943821409018c96de3be074523dfb8018e5978af22f5fdada34886d356f**；`org.hydrogen.h2` / Hydrogen H2 / versionName 1.0-h2 / minSdk 26 / targetSdk 34；**零权限、无 INTERNET**（aapt 仅 package 行）；debug 签名；内嵌 `libh2cli.so`(=bc791f14) + `libh1cli.so`(91b318ad) + `tinyllm_hc.h2m`(fae2793c) + `h1_128.h1m`(fb015840) + `h2_index_raw.h2mi`(59ba3a3f)。
- **自检/离线**：standalone 5/5；全量（+tinyllm_hc+mem+H1）**25/25**；`go list -deps` 无 net/net/http/net/rpc/第三方；`strace -e trace=network` 0 行（selfcheck/LLM/search/H1-dispatch）；无 Python。
- **Python↔Go 对齐（10 固定 prompts，greedy，max_new 32，逐位置 prompt logits + 每步 decode logits，tol 1e-2）**：base max|Δlogit| **1.702e-5**；hc **1.276e-5**；hc_rand **1.327e-5**；argmax/prompt ids/greedy gen 全部 100% PASS；truncation（1141→384 tokens）PASS。
- **主机单线程 bench（taskset 1 thread，5 reps，32 tokens）**：base prefill p50 8.785ms / decode **4.443 ms/token** / RSS 178,864 kB；hc 8.825ms / **4.469 ms/token** / 181,768 kB；hc_rand 8.819 / 4.464 / 181,612 kB；auto 线程 hc 4.16ms prefill / **2.131 ms/token** / 200,392 kB（≈469 tok/s decode；单线程 ≈224 tok/s）。
- **搜索**：memory 索引 80q hit@1=hit@3=MRR=1.000，in-process p50 **0.156 ms**，CLI wall 47.8ms；data 索引 80q hit@1 0.9625 / hit@3 1.0 / MRR 0.9812，p50 0.577ms，wall 12.8ms。
- **H1 图像派发**：150/150 zh-even；p50 41.2 ms/img；PNG sha 与直接 H1 CLI 一致；H2 修复的 hypercube 图像模型本阶段未进入端侧（仍是 PyTorch 实验）。
- **H2 APK 模拟器（离线：airplane on，default network none，ping unreachable；AVD tesseract_api34 API34 x86_64）**：selfcheck 25/25；**6/6 用例与主机 h2cli（最终 tinyllm_hc）逐项一致**：LLM 无上下文 text/tokens 相等（输出“我是 Hydrogen（氢），很高兴见到你。”，6 tokens，prefill 68.4ms/decode 207.0ms/wall 2023ms）；LLM+mem text/tokens 相等（但检索上下文注入后输出退化/乱码，host 同样，如实记录）；mem retrieval hits+prompt+text 相等；image dispatch PNG sha 一致（407ms）；auto（cue 画）text+PNG 一致；截图 `android/test_results/screenshots/` + `results/runtime/emulator/screenshots/`。
- **体积预算**：单模型发货集（h2cli Linux+x86_64/arm64 + h1cli + tinyllm_hc + h1_128 + h2_index_raw）= **111.80 MB**；全部运行产物（3 个 .h2m + raw/summary memory/data 索引 + 语料 + h2mem + H1 模型 + 二进制）= **304.14 MB（0.297 GB）< 0.75 GB**。小 LLM 85.9MB 只占小头；记忆/索引/超立方/图像合计 ~215MB。
- **UNRUN**：真实 Android 手机；arm64-v8a 运行时（仅交叉编译/打包/ELF 校验）；API 26–33；release 签名/Play；NPU/GPU；能耗/热/长稳；非 greedy 采样与 torch 的 bit 级一致（仅声明 greedy 对齐）；MediaStore 相册保存（PNG 存 app external dir）；H2 修复图像模型端侧化。
- 证据：`runtime/README.md`、`results/runtime/{README.md,runtime_summary.csv,parity_summary.json,bench_*.json,generate_samples_*.jsonl,emulator_summary.json,emulator/}`、`android/README.md`、`android/logs/`、`android/test_results/`。

## 9. 独立验证（[verify/REPORT.md](verify/REPORT.md)）

- **独立验证结论（`verify/REPORT.md`）**：**PASS-with-qualifiers — 无阻塞完整性失败**；11 个 gate（G1–G10 + G4b）中无 FAIL，G3（teacher main 988<1,000，仅含 fallback 1,118）、G4b（tiny-LLM 能力弱）为显式 partial；G9 根文档/manifest 在本文件/`MANIFEST.json` 发布后补齐；其余 PASS；UNRUN 见 §10 与 REPORT §13。
- **独立复核要点**：① 受保护源文件未改（H1 refs、teacher 模型、shared、llama.cpp；本地 tesseract/H1 40,859 entries 在 03:35:11Z 快照 0/0/0；唯一例外：运行 H1 自带 `check_old.py` 重写了 H1 `verify/out/old_integrity.json` 这个验证输出，见 REPORT §2）；teacher 权重 sha、apache-2.0、无凭据/无外部 API；② 三个最终 `.h2m` 从零训练、21.37M/21.46M、自有 4k BPE、checkpoint tensor 56/56 & 66/66 精确；独立 NumPy↔reference↔Go 对齐 ≤9.4e-6（Go 侧 ≤1.7e-5），argmax/tokens/text 100%；③ `data_llm_final` 污染被 verifier 发现并修复：重建+重训，最终 train/val/test vs eval/held-out 重叠 0；④ 超立方 r2：permute −3.27 dB/0 相同、sparse −0.157/104 不同、r2 cell 路由不坍缩（cell_nonmajority 0.627、6 维、ent 1.086 nats）、H2 vs H1 +0.067 dB/LPIPS −0.0013/CLIP tie；⑤ memory 1,050,764 tokens、hit/符号/压缩/延迟/泄漏复算一致（text_fact/longctx 弱，summary 丢事实）；⑥ runtime 静态/无 net、strace 0、selfcheck、最终 3 模型 parity、H1 图像派发字节一致；**最终 APK e9638943 零权限、x86_64 API34 模拟器 selfcheck 25/25 + 5/5 用例 host 一致**；⑦ eval held-out 干净、teacher code 120/120 refs/98.33% test、IR/identity/code/image 数字复核一致（identity refusal 检测器差异 13.79 vs 34.5%、compile 定义差异均已在 REPORT 写明）；⑧ 未发现伪造数字。
- **诚实局限（REPORT 独立确认）**：tiny 能力远低于 teacher（held-out code 单测 0%；IR exact 28–32%；identity 弱）；超立方路由效应 modest（route_no_ctx −0.041、route_no_cell −0.091、cell_shuffled −0.354）、图像增益小（+0.067 dB，CLIP tie）；memory 长上下文/semantic 弱、压缩丢事实；template near-dup（13/3 exact、20/10 near-dup）已披露；真实手机/arm64 运行时/API26–33/能耗/NPU/FID/人工盲评等 UNRUN。
- **证据**：`verify/REPORT.md`（11 gates）、`verify/out/*.json`、`verify/scripts/`、`verify/snapshots/`、`verify/ref/{r1,r2_final}/`、`MANIFEST.json`。

## 10. 未运行 / 边界（UNRUN）

- **教师吞吐**：tg128 77.44 t/s（目标 125 未达）；**350 t/s 未验证（UNRUN）**；MTP/speculative、长上下文 >2048/槽、并发/服务稳定性未系统评测。
- **小 LLM 能力**：21.37M/2800 步单 seed；identity/对话弱（13.8/10.3/20.7% vs teacher 100%）；code unit-test **0%**（compile 仅 14.2/26.7/10.0%）；IR exact 28–32%；仅 greedy 评测，未做采样/多样性/多 seed/更大模型/int8 导出；**不承担通用聊天/代码**。
- **超立方**：仅 128；256 修复/tiny SR UNRUN；H2 修复模型未端侧化（端侧图像仍用 H1 Go）；H2 图像 FID 未跑；r2 prompt-ctx 路由贡献弱；`sparse` 46/150 在 pair/count2 支持=2 时恒等；图像超立方为 PyTorch 研究实验；无人工盲评。
- **代码**：仅短函数/补丁/补全；`code_eval` 120 条；tiny 单测全 0；compile 定义依赖（独立 harness 14.2/26.7/10.0%；llm 自评 55.8/56.7/34.2%；verifier 严格 py_compile 47.5/51.7/41.7%）；teacher refs 120/120 仅只读参考；无多文件/长代码/复杂算法/仓库级补丁。
- **记忆**：合成语料 text_fact/semantic/teacher_long_context 检索弱；summary 压缩进一步丢事实；教师 QA（raw vs summary 答案准确率）UNRUN；1M-token 端侧/Android 冷启动、并发、热/能耗未测；3ms 基线非同口径。
- **端侧**：真实手机、arm64-v8a 运行时（仅编译/打包/ELF 校验）、Android API 26–33、release/R8/Play、NPU/GPU、能耗/热/长稳、非 greedy 采样 bit 级对齐、MediaStore 相册保存（APK 存 app external dir）UNRUN。
- **其他**：H2 APK 为 debug 签名最小 UI；无人类盲评（无评分，不伪造）；教师数据 main 988<1,000（≥1k 仅含 130 同许可 fallback =1,118）；同 split 模板 near-dup 已披露；memory 测试 split 仅 2 行；routing 训练行仅 29；无多 seed 方差；H1/tesseract 未重跑其测试。

## 11. 复现命令（摘要）

```bash
# 环境（教师主机）
ssh ship@192.168.2.198
export LD_LIBRARY_PATH=/opt/rocm-7.2.1/lib:/ship-ai/Hydrogen/llama.cpp/build-rocm/bin:$LD_LIBRARY_PATH
/ship-ai/Hydrogen/llama.cpp/build-rocm/bin/llama-server -m /ship-ai/Hydrogen/model/Qwen4-35B-A3B-GGUF/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf -dev ROCm0 -ngl 99 -fa on -c 4096 -np 2 --host 127.0.0.1 --port 8080
# 数据
python3 /ship-ai/Hydrogen/h2/data/scripts/gen_teacher_data.py --config /ship-ai/Hydrogen/h2/data/config.json  # 具体入口见 data/README.md
python3 /ship-ai/Hydrogen/h2/data/scripts/process_filter.py ...
# 小 LLM
HIP_VISIBLE_DEVICES=0 /ship-ai/rongqing/shared/pyenv-vllm/bin/python /ship-ai/Hydrogen/h2/llm_from_scratch/train.py ...
# 超立方修复
HIP_VISIBLE_DEVICES=0 /ship-ai/rongqing/shared/pyenv-vllm/bin/python /ship-ai/Hydrogen/h2/hypercube_core/train.py ...
# 记忆层
cd /ship-ai/Hydrogen/h2/memory && go build ./...   # 入口见 memory/README.md
# 评测/验证
bash /ship-ai/Hydrogen/h2/verify/verify.sh
```

## 12. 许可证与合规

- H2 新增代码/脚本/文档：**AGPL-3.0**（见 `LICENSE`）。
- 教师模型 `Qwen4-35B-A3B`（模型卡 `license: apache-2.0`）仅用于生成训练数据；**不打包权重、不微调**；详见 `compliance/TEACHER_LICENSE.md` 与 `compliance/SOURCES.jsonl`。
- 端侧 H2 运行时不包含 PyTorch/Python、不包含 Qwen 权重、不调用在线 API；仅自研 tiny LLM `.h2m`、BM25/AST 索引与 H1 图像模型。
- `llama.cpp`（MIT）、ROCm（AMD）、PyTorch/Transformers（仅训练/评测环境）按其各自许可使用，均不随 H2 端侧交付。

## 13. 文件索引

| 路径 | 内容 |
|---|---|
| `env/REPORT.md`、`env/raw_env.txt` | 环境核验（GPU/模型/速度/磁盘/权限/网络） |
| `compliance/` | 教师许可/来源记录 |
| `data/` | 教师 JSONL、code eval 任务、1M 语料/查询、脚本、seed、统计 |
| `llm_from_scratch/` | 分词器/模型/训练/导出/Python 参考/评测 |
| `hypercube_core/` | H2 超立方修复模型/训练/消融/预测 |
| `memory/` | BM25/AST/压缩记忆（Go+Python） |
| `runtime/`、`android/` | Go `h2cli`、Android 二进制/可选 APK |
| `results/` | CSV、消融、盲评（如适用）、UNRUN 清单 |
| `verify/` | 独立验证脚本/证据/REPORT.md |
| `DESIGN_H2.md` | 设计（记忆地址/路由修复/小 LLM/代码/记忆/端侧/UNRUN） |
| `README.md` | 本文件 |
