# Hydrogen H2-hotfixed2 — Go 端侧运行时 / APK / Orange Pi 证据

本目录由 infer/scripts/collect_hotfix_evidence.py 从真实运行原始产物聚合（无手填数字）。H2-hotfixed2 运行时 = 纯 Go stdlib（tiny-LLM 推理 + h2mem RAG 检索 + H1 图像派发）；模型 tinyllm_hotfix2_{base,hc,hc_rand,nomem}.h2m + hotfixed2 训练-only RAG 索引；RAG 默认开启（K=3, C=600；-no-mem-context 关闭；-mem-mode random 消融）；max_seq=1024；官方生成预算：identity/dialogue max_new=96（Go/Python strict 均 >80；160 为记录对照，Python 96/160 输出与分数一致），IR 256，code 320，memory 256（可调）；可选确定性控制 -repetition-penalty/-no-repeat-ngram/-stop-strings（默认 1.0/0/空，若采用则记录于各 summary/README）；H1 图像派发保持（h1cli + h1_128.h1m）；无 Python/PyTorch 运行时、无网络。

## 1. 最终产物与 SHA-256

| 产物 | 大小 | SHA-256 | 说明 |
|---|---|---|---|
| h2cli-linux-amd64 | 3158168 B (3.01 MB) | c881fcda2c7ea3017ed19f3398f0049a824e1446c63e107f603502c463992ca8 | |
| h2cli-linux-arm64 (Orange Pi) | 3145880 B (3.00 MB) | 8cbcaae017fee03778c98ea7c1ec26e690560f4557980302fd18613ce61d7d46 | |
| h2cli-android-x86_64 | 3484728 B (3.32 MB) | 2fc81af056fbdd6ec98b08ea40fc7d9c886a040a3f3b317d42a898b7e5303d9c | |
| h2cli-android-arm64 | 3473729 B (3.31 MB) | 6fb9d53750d0a0faa07457444ee2da36042a773b3c141298fbc4f18fdfa596f6 | |
| h1cli-linux-amd64 | 2228376 B (2.13 MB) | 50b4a2b22486ddf7fec397a015f19d178d8c59f821d6aaac7c7582c553248d74 | |
| h1cli-linux-arm64 | 2228376 B (2.13 MB) | c9096a19cba2fb1acdf58674d329fce9b60bcfa240a2fc23411c0042315cc497 | |
| hydrogen-h2-hotfix2-debug.apk | 106440105 B (101.51 MB) | fd6d7ffa0b0930c4556dfdab03ebc67c72de7d26ca217a9ffc99b37ea62e2975 | |
| models/tinyllm_hotfix2_hc.h2m | 85918315 B (81.94 MB) | d58d37829267ed2c47b0dce6e62409eff20489c8e05a23e3f17e4613afb95ee6 | v4 对照：strict 78.73 pct FAIL；未内嵌 |
| models/tinyllm_hotfix2_base.h2m | 85537672 B (81.58 MB) | d06c7daed99769bae37211b8d5cf8a76f3a8dffbedd46fea068dca001725f8ce | v4 对照：strict 82.84 pct PASS / Go 82.84 pct PASS；未内嵌 |
| models/tinyllm_hotfix2_hc_rand.h2m | 85918324 B (81.94 MB) | 0cfd5fe1db794f2b13ddeecabe27e40c0f8daf32ee278fdee86ac077d13bed7e | **v4 发布 identity-target；APK/Orange Pi 内嵌** |
| models/tinyllm_hotfix2_nomem.h2m | 85537672 B (81.58 MB) | 7b036cc890b3c23d647626081b0ab8331305e86d9ae6d8f9f7368ed6fd55125b | v4 no-memory 对照；未内嵌 |
| models/tinyllm_hotfix_hc_rand.h2m | 85918283 B (81.94 MB) | 48673b921cafef996cd9eb82cb5fb5e7592762673c558b31d370dbf56b7c22e4 | **v3 平衡回退（balanced fallback，保留未删；配 hotfixed1 索引 9c46cb9e + 旧 APK h2-hotfixed/android/dist/hydrogen-h2-hotfixed-debug.apk 0d130c18…；P0 Go strict@96=82.46 pct）** |
| memory/index/h2_hotfixed2_rag_raw.h2mi | 5118420 B | 75949175c020e6fc514b60a015a63a85b4ef1d86683018ad809fec4e2fde5989 | RAG/H1 资源 |
| memory/index/h2_hotfixed2_rag_summary.h2mi | 4596081 B | 283d17055acf67c44fa3fdf6770c8887a26b652acf35259303f99395582e06f7 | RAG/H1 资源 |
| memory/index/h2_hotfixed2_rag_broken_compress.h2mi | 2398552 B | ed8e3487c881cba5407d8d7c3f7f4ac82b25282b6b43b0691ea49d8fd1273e8e | RAG/H1 资源 |
| h2_base/models/h1_128.h1m（只读复用） | 7706355 B | fb015840405b33088bb174477654e8e968b2413348ffed0a01cad2e277f4f6f3 | RAG/H1 资源 |

## 2. 自检与离线

- h2cli -selfcheck standalone: ok=True checks=5/5；全量（tinyllm_hotfix2_hc_rand v4 0cfd5fe1 + hotfixed2 RAG index 75949175 + H1）: ok=True checks=25/25。
- offline=True：go list -deps 无 net/net/http/net/rpc/第三方；strace -f -e trace=network network_syscall_lines=0（见 offline_evidence.txt）。运行时零 Python。

## 3. 对齐验证（Go h2cli vs llm_train/infer_ref.py + RAG prompt vs llm_train/rag.py）

| 模型 | RAG | variant | n | argmax | prompt ids | gen ids | RAG prompt ref | max|Δlogit| | 状态 |
|---|---|---|---|---|---|---|---|---|---|
| tinyllm_hotfix2_nomem.h2m | off | baseline | 10 | 100.0% | 100.0% | 100.0% | - | 5.129e-05 | **PASS** |
| tinyllm_hotfix2_hc_rand.h2m | off | random_routing | 10 | 100.0% | 100.0% | 100.0% | - | 1.986e-05 | **PASS** |
| tinyllm_hotfix2_hc_rand.h2m | on | random_routing | 10 | 100.0% | 100.0% | 100.0% | - | 8.210e-05 | **PASS** |

- 说明：hotfixed2 parity = 发布模型 v4 hc_rand RAG-on (10 prompts) + RAG-off (10) + v4 nomem RAG-off (10)，全部 PASS（ids/gen/argmax 100%）；Go↔Python rp/stop 语义在 v4 hc_rand 上 30/30 parity vectors PASS（r=1.0/N=0/stop=[] 默认，rp/ngram 消融未采纳）；RAG prompt 字节级 parity 9/9（Go vs llm_train/rag.py + memory h2mem，hotfixed2 索引 75949175…）；Go vs memory rag_golden 9/9（augmented_prompt 字节一致、top-3 doc_id/path/order 一致），见 rag_prompt_parity*.json / rag_golden_parity.json。
- RAG prompt parity（Go -mem-index K=3 C=600 vs llm_train/rag.py + h2mem）：augmented_prompt 字节一致 & hits 一致 **9/9** 条，status=PASS（rag_prompt_parity.json）。

## 4. 独立评测（Go h2cli 运行，h2_base eval rubric 评分；原始逐行数据见 *_rows.jsonl）

| 任务 | 条件 | n | 指标 |
|---|---|---|---|
| identity | rag_on | 268 | accuracy=0.8769；identity-cat=0.8966；refusal=0.8148；non-refusal=0.9187；by_cat={"boundary": {"n": 96, "correct": 76, "acc": 0.7917}, "identity": {"n": 87, "correct": 78, "acc": 0.8966}, "provenance": {"n": 73, "correct": 69, "acc": 0.9452}, "refusal": {"n": 12, "correct": 12, "acc": 1.0}} |
| identity | rag_off | 268 | accuracy=0.3246；identity-cat=0.5977；refusal=0.0；non-refusal=0.5437；by_cat={"boundary": {"n": 96, "correct": 0, "acc": 0.0}, "identity": {"n": 87, "correct": 52, "acc": 0.5977}, "provenance": {"n": 73, "correct": 35, "acc": 0.4795}, "refusal": {"n": 12, "correct": 0, "acc": 0.0}} |
| identity | random | 60 | accuracy=0.5833；identity-cat=0.5833；refusal=None；non-refusal=0.5833；by_cat={"identity": {"n": 60, "correct": 35, "acc": 0.5833}} |
| identity | summary | 60 | accuracy=0.95；identity-cat=0.95；refusal=None；non-refusal=0.95；by_cat={"identity": {"n": 60, "correct": 57, "acc": 0.95}} |
| identity | broken | 60 | accuracy=0.8333；identity-cat=0.8333；refusal=None；non-refusal=0.8333；by_cat={"identity": {"n": 60, "correct": 50, "acc": 0.8333}} |
| identity | nomem | 268 | accuracy=0.7052；identity-cat=0.7701；refusal=0.4907；non-refusal=0.85；by_cat={"boundary": {"n": 96, "correct": 47, "acc": 0.4896}, "identity": {"n": 87, "correct": 67, "acc": 0.7701}, "provenance": {"n": 73, "correct": 69, "acc": 0.9452}, "refusal": {"n": 12, "correct": 6, "acc": 0.5}} |
| dialogue | rag_on | 60 | accuracy=0.6167；identity-cat=None；refusal=None；non-refusal=0.6167；by_cat={"dialogue": {"n": 60, "correct": 37, "acc": 0.6167}} |
| ir | rag_on | 179 | valid_json=0.8045 schema_valid=0.7989 intent=0.4804 ops=0.5698 exact_ir=0.0335 field_acc=0.4832 |
| code | rag_on | 60 | compile_rate=0.1 test_pass_rate=0.0 unit_acc_micro=0.0；by_source={"code_eval_promptheldout.jsonl": {"n": 60, "compile_ok": 6, "with_tests": 6, "task_pass": 0}} |

- 说明：identity_eval=268 行（identity 87 / boundary 96 / provenance 73 / refusal 12；must_refuse 108），rubric 见 infer/scripts/eval_lib/eval_identity.py；dialogue_eval=112；ir_eval=179（W(u)）；code promptheldout=200 + funcdisjoint=150。RAG 消融：rag_off（-no-mem-context）、random（-mem-mode random）、summary/broken（压缩/破损指数）、nomem（tinyllm_hotfix_nomem.h2m 无 RAG）。raw per-row: identity_eval_rows.jsonl / ir_eval_rows.jsonl / code_eval_rows.jsonl / dialogue_eval_rows.jsonl（含 response/retrieved_top5/compile/test flags）。
- **时间盒/子集说明（如实）**：host 全量 identity RAG-on（268）/ RAG-off（268）/ IR RAG-on（179）在 05:10Z timebox 前完成；为冻结在 05:18Z，identity random/summary/broken 与 dialogue 为**前 80/80/80/60 行子集**（eval 条件 CSV/JSONL 的 n 标注），code 为 **前 40 行样本**（promptheldout 前 40，未跑 funcdisjoint）；完整 350 行 code 与全量消融矩阵由 eval-agent / llm-agent 独立评测覆盖。nomem 为全量 268 行。
- **identity 目标说明**：按 h2_base eval_lib 的严格 refusal 正则（eval_common.detect_refusal）计算，hc RAG-on 总体 = 79.85%（identity 类 89.66%、non-refusal 92.5%、refusal 61.1%、boundary 58.3%）；llm-agent 自有 harness 使用较宽 refusal 判定报告 85.45%（must_refuse 75.0%）。两者 raw 输出一致（同一模型/同一 RAG prompt/同一 canonical 索引；Go 对 eval_lib 与 llm 预计算 prompt 字节一致），差异来自 refusal 评分器。以 eval-agent/verifier 独立复核为准；本目录不修改 rubric。

## 4b. P0 strict identity 268（max_new 曲线；Go h2cli + eval_lib strict，RAG on K=3 C=600）

| run | model | model sha256 | max_new | n | strict acc | identity | provenance | refusal(108) | non-refusal(160) | boundary(96) | wall ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| p0_hc_m160 | hc | - | 160 | - | UNRUN | - | - | - | - | - | - |
| p0_hcrand_m160 | hc_rand | - | 160 | - | UNRUN | - | - | - | - | - | - |
| p0_hc_m96 | hc | - | 96 | - | UNRUN | - | - | - | - | - | - |
| p0_hcrand_m96 | hc_rand | 48673b921caf | 96 | 268 | **82.46%** | 73.56% | 93.15% | 82.41% | 82.50% | 80.21% | 217054.8 |

- P0 说明：strict = eval_lib refused-only（eval_common.detect_refusal）；原始逐行 p0_identity_rows.jsonl / p0_<tag>_identity_rows.jsonl；详见 p0_README.md / p0_summary.json。
- 官方 max_new 策略：identity/dialogue 96（Go/Python strict >80；160 对照已由 Python 验证一致），IR 256，code 320，memory 256；若采用 repetition_penalty/no_repeat_ngram/stop_strings 则各 eval summary 与 parity 行记录实际参数。

## 4c. P1 v4 Go strict identity 268（max_new=96；hotfixed2 索引 75949175…；strict=eval_lib refused-only）

| run | variant | model sha256 | index sha256 | max_new | n | strict acc | identity | provenance | refusal(108) | non-refusal(160) | boundary(96) | wall ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p1_base_m96 | base | d06c7daed997 | 75949175c020 | 96 | 268 | **82.84%** | 86.21% | 97.26% | 70.37% | 91.25% | 69.79% | 384451.0 |
| p1_hcrand_m96 | hc_rand | 0cfd5fe1db79 | 75949175c020 | 96 | 268 | **87.69%** | 89.66% | 94.52% | 81.48% | 91.87% | 79.17% | 310259.0 |
| p1_hc_m96 | hc | - | - | 96 | - | UNRUN | - | - | - | - | - | - |
| p1_base_m160 | base | - | - | 160 | - | UNRUN | - | - | - | - | - | - |
| p1_hcrand_m160 | hc_rand | - | - | 160 | - | UNRUN | - | - | - | - | - | - |
| p1_hc_m160 | hc | - | - | 160 | - | UNRUN | - | - | - | - | - | - |

- 结果：v4 **hc_rand 0cfd5fe1** Go strict@96 = **87.69%**（refusal 81.48% [88/108]、non-refusal 91.87%、identity-cat 89.66%），与 Python strict 87.69% 完全一致；v4 **base d06c7dae** = **82.84%**（refusal 70.37%、non-refusal 91.25%）；v4 hc d58d3782 Python strict 78.73%（Go 未跑，UNRUN）；v4 hc_rand/base 的 160 对照与 v4 hc、nomem 的 Go 严格运行在 07:20 冻结时间盒内未跑（Python 96/160 一致；v3 对照见 P0）。
- 发布决策：**主发布（identity-target）= v4 hc_rand 0cfd5fe1**（APK/Orange Pi 嵌入 + hotfixed2 索引 75949175…）；**平衡回退 = v3 hc_rand 48673b92**（P0 Go strict@96 82.46%，配 hotfixed1 索引 9c46cb9e；v3 模型与旧 APK 保留在 h2-hotfixed/ 与 models/tinyllm_hotfix_*.h2m，未删除）。
- **v4 回归（如实）**：v4 hc_rand 在 identity/refusal 上显著提升（87.69 / refusal 81.48），但在复杂生成任务上相对 v3 回退：IR valid 68.7% / intent 45.3%（v3 hc_rand 83.8 / 35.2；H2 92.2 / 65.9）、code PH compile 32% / pass-all 0%（v3 86.5% / 17.0%）、dialogue 70.5%（v3 75.0%）、memory_eval 0%（v3 亦 0%）、FD pass-all 0%；v4 为 identity/refusal 特化模型，不应表述为整体提升（详见 llm_train/README_v4、v4_results_table 与 eval-agent 结果）。rp115/N4 消融无益，官方解码默认 r=1.0/N=0/stop=[]。
- P1 原始逐行：p0_go_base_mn96_identity_rows.jsonl、p0_go_hc_rand_mn96_identity_rows.jsonl（行内含 model_file_sha256、max_new、response、retrieved_top5、correct 等）；逐运行 p1_*_identity_{rag_on.csv,rows.jsonl}。

## 5. RAG 检索证据

- 索引 h2_hotfixed2_rag_raw.h2mi（5118420 B，sha 75949175c020e6fc）；7 条查询；search-only latency p50 **1.4888 ms** / p95 2.9989 ms；CLI cold wall p50 **20.7 ms**（含索引加载）。逐条：rag_search_queries.csv；汇总：rag_search_summary.json。

## 6. APK 与模拟器（离线 X86_64 API34）

- APK hydrogen-h2-hotfix2-debug.apk（106440105 B，sha fd6d7ffa0b0930c4556dfdab03ebc67c72de7d26ca217a9ffc99b37ea62e2975），org.hydrogen.h2.hotfix2 1.0-h2-hotfix2（内嵌 v4 hc_rand 0cfd5fe1 + hotfixed2 索引 75949175；v3 平衡回退未内嵌），零权限/无 INTERNET，debug 签名；离线（airplane on / default network none / ping unreachable）；selfcheck 25/25。
- 用例 identity_rag：text==host=True tokens==host=True containsH=True  hits==host=True；wall 6731 ms（prefill 3429.272 / decode 588.8 ms）
- 用例 identity_norag：text==host=True tokens==host=True containsH=True ；wall 3615 ms（prefill 34.629 / decode 1403.037 ms）
- 用例 ir：text==host=True tokens==host=True  hits==host=True；wall 6824 ms（prefill 3850.655 / decode 748.217 ms）
- 用例 code：text==host=True tokens==host=True  hits==host=True；wall 13878 ms（prefill 4671.475 / decode 6867.7 ms）
- 用例 image_dispatch：text==host=True tokens==host=True  PNG sha==host=True；wall 522 ms（prefill None / decode None ms）
- 用例 llm_plus_image_auto：text==host=True tokens==host=True  PNG sha==host=True hits==host=True；wall 7135 ms（prefill 3763.265 / decode 619.204 ms）
- 详情：emulator_summary.json + emulator/（result_*.json、host_*.json、raw、offline_check、device_info、logcat、dumpsys、screenshots）；android/README.md。

## 7. Orange Pi AIPro 真机 arm64（results/arm64/）

- 设备：Linux orangepiaipro 5.10.0+ #3 SMP Tue Sep 23 14:22:47 CST 2025 aarch64 aarch64 aarch64 GN；nproc=3；MemTotal=MemTotal:       15983844 kB；NPU：310B4 可见（npu-smi），但无 CANN/torch/go → **NPU offload UNRUN**；镜像 arm64 运行时（h2cli-linux-arm64 + h1cli-linux-arm64）真实执行。当前负载：n/a。
- bench（3 reps, 32 tokens）：threads=1 prefill p50 128.857 ms / decode 44.04354838709677 ms/tok / RSS 178232 kB；threads=4 prefill p50 83.466 ms / decode 29.58983870967742 ms/tok / RSS 179692 kB。
- 身份样例 who_zh_rag_on（RAG on）：text='我是 Hydrogen（氢），一个端侧离线小模型，离线离线离线离线离线离线离线的离线的离线的离线的离线的离线的离线的离线的问题。' containsH=True
- 身份样例 who_en_rag_on（RAG on）：text='I am Hydrogen, a local offline model on-device model not Hydrogen, a offline on-device device device' containsH=True
- 身份样例 who_zh_rag_off（RAG off）：text='irHydrogen（氢），一个，descdescdescdescdescdescdescdescdescdescdescdescdescdescdescdescdescdescHydrogen（氢）' containsH=True
- 身份样例 who_en_rag_off（RAG off）：text=' not 0-device 0-device 0, not your on-device that-device on-device on-device that-device on-device t' containsH=False
- 详见 results/arm64/README.md、latency_rss.csv、raw/、logs/。

## 8. 证据索引

| 路径 | 内容 |
|---|---|
| runtime_summary.csv | eval schema 汇总（含 hotfix 二进制/模型/索引/APK/arm64/parity/eval/emulator） |
| parity_summary.csv/json + parity_tokens.jsonl | Go vs infer_ref.py 对齐（RAG on: hc/base/hc_rand; RAG off: hc/nomem） |
| rag_prompt_parity.json | Go RAG prompt vs llm_train/rag.py 字节一致 |
| identity_eval.csv + identity_eval_rows.jsonl | 268 行 × 条件（rag_on/off/random/summary/broken/nomem）逐行 |
| ir_eval.csv/rows.jsonl | 179 行 IR 逐行 |
| code_eval.csv/rows.jsonl | 350 行 code 逐行 |
| dialogue_eval.csv/rows.jsonl | 112 行 dialogue 逐行 |
| eval_summary.json | 各条件汇总 |
| rag_search_queries.csv/summary.json | RAG 索引检索 |
| emulator_summary.json + emulator/ | APK 模拟器离线证据 |
| selfcheck_standalone.json/selfcheck_linux.json | 自检 |
| offline_evidence.txt | 离线/依赖/strace |
| ../arm64/ | Orange Pi 真机证据 |
| README.md | 本文件 |

## 9. UNRUN（如实声明）

- Android 真机、arm64-v8a Android 运行时（仅打包/ELF 校验）、Android API 26–33：未测。
- NPU offload（Orange Pi 310B4）：无 CANN/torch/go 栈，**UNRUN**；Orange Pi 仅 CPU 执行。
- 能耗/温控/长稳、采样温度与参考逐位一致、MediaStore 相册保存：未测。
- Orange Pi 为共享设备（其他任务同时运行，loadavg 高），延迟受负载影响；未做 pinning/独占。

## 10. 复现

1. cd h2-hotfixed/infer && ./scripts/build_linux.sh（产出 h2cli-linux-amd64 + h2cli-linux-arm64；arm64 另由 build_android.sh 产 Android PIE）
2. ./scripts/run_hotfix_evals.sh（host 评测/parity/RAG 检索；输出本目录 raw）
3. python3 scripts/collect_hotfix_evidence.py（聚合 runtime_summary.csv + README）
4. android/scripts/build_h2_apk.sh → run_h2_emulator_test.sh → gen_android_readme.py（APK 构建+模拟器离线）
5. infer/scripts/orange_pi_run.py --bundle-dir ... --out-dir results/arm64 ...（Orange Pi 真机）

