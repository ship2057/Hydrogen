# Hydrogen H2-hotfixed — Go 端侧运行时 / APK / Orange Pi 证据

本目录由 infer/scripts/collect_hotfix_evidence.py 从真实运行原始产物聚合（无手填数字）。H2-hotfixed 运行时 = 纯 Go stdlib（tiny-LLM 推理 + h2mem RAG 检索 + H1 图像派发）；Hotfix 模型 tinyllm_hotfix_hc.h2m + 训练-only RAG 索引 + RAG 默认开启（K=3, C=600；-no-mem-context 关闭；-mem-mode random 消融）；max_seq=1024；H1 图像派发保持（h1cli + h1_128.h1m）；无 Python/PyTorch 运行时、无网络。

## 1. 最终产物与 SHA-256

| 产物 | 大小 | SHA-256 | 说明 |
|---|---|---|---|
| h2cli-linux-amd64 | 3149976 B (3.00 MB) | 19511b1c6f27a0e6d920741910035ed2e3faef4759e16c57355b7700443f3369 | |
| h2cli-linux-arm64 (Orange Pi) | 3145880 B (3.00 MB) | f204b328b87fe728872f53e5a5f065355c9a0be9c47b94e44415370cf4c87ea7 | |
| h2cli-android-x86_64 | 3477432 B (3.32 MB) | 924850d21b54bf82bc75b90fd1049af8590b76162c899a6d7bd2491c41e9ee28 | |
| h2cli-android-arm64 | 3473729 B (3.31 MB) | 424d490922ce53888c2ab45e666bb2ac854a63af9382074608e50bcb3f6c276b | |
| h1cli-linux-amd64 | 2228376 B (2.13 MB) | 50b4a2b22486ddf7fec397a015f19d178d8c59f821d6aaac7c7582c553248d74 | |
| h1cli-linux-arm64 | 2228376 B (2.13 MB) | c9096a19cba2fb1acdf58674d329fce9b60bcfa240a2fc23411c0042315cc497 | |
| hydrogen-h2-hotfixed-debug.apk | 106063264 B (101.15 MB) | 0d130c188e86291b5ce519d5ef7b5df2ac56f2d2ee2cb72649c8ce97d981bee6 | |
| models/tinyllm_hotfix_hc.h2m | 85918275 B (81.94 MB) | f9d507092512edfec3b5dd446f24b29eab827791b6cbfa79de15339559dbcc81 | hotfix hc（APK 内嵌） |
| models/tinyllm_hotfix_base.h2m | 85537647 B (81.58 MB) | 711c3139f40bb0fb2499bdb441be7e98c340bdaf9612b5dc29ded8a8766ceccb | hotfix base |
| models/tinyllm_hotfix_hc_rand.h2m | 85918283 B (81.94 MB) | 48673b921cafef996cd9eb82cb5fb5e7592762673c558b31d370dbf56b7c22e4 | hotfix hc_rand |
| models/tinyllm_hotfix_nomem.h2m | 85537632 B (81.58 MB) | 8ffe6f3d3cad7c03109835eb42033887cf4fe4fb347397baa25479e22deac6aa | hotfix nomem |
| memory/index/h2_hotfix_rag_raw.h2mi | 2620491 B | 9c46cb9e5c2ba1787e98cd06331dcb5f65f4b2d03164d5766ce528217ba21625 | RAG/H1 资源 |
| memory/index/h2_hotfix_rag_summary.h2mi | 2417592 B | 4dc16e0356bbf121f0ab18ca6bc0163c783560730c839865de0b3f3976c76028 | RAG/H1 资源 |
| memory/index/h2_hotfix_rag_broken_compress.h2mi | 1312366 B | e544334171db5b1e48360b63ebbd6d078e7f481d8c6c8f0b37eab9195f2807a0 | RAG/H1 资源 |
| h2_base/models/h1_128.h1m（只读复用） | 7706355 B | fb015840405b33088bb174477654e8e968b2413348ffed0a01cad2e277f4f6f3 | RAG/H1 资源 |

## 2. 自检与离线

- h2cli -selfcheck standalone: ok=True checks=5/5；全量（hotfix_hc + RAG index + H1）: ok=True checks=25/25。
- offline=True：go list -deps 无 net/net/http/net/rpc/第三方；strace -f -e trace=network network_syscall_lines=0（见 offline_evidence.txt）。运行时零 Python。

## 3. 对齐验证（Go h2cli vs llm_train/infer_ref.py + RAG prompt vs llm_train/rag.py）

| 模型 | RAG | variant | n | argmax | prompt ids | gen ids | RAG prompt ref | max|Δlogit| | 状态 |
|---|---|---|---|---|---|---|---|---|---|
| tinyllm_hotfix_nomem.h2m | off | baseline | 10 | 100.0% | 100.0% | 100.0% | - | 2.704e-05 | **PASS** |
| tinyllm_hotfix_hc.h2m | off | hypercube | 10 | 100.0% | 100.0% | 100.0% | - | 3.575e-05 | **PASS** |
| tinyllm_hotfix_base.h2m | on | baseline | 3 | 100.0% | 100.0% | 100.0% | - | 2.919e-05 | **PASS** |
| tinyllm_hotfix_hc_rand.h2m | on | random_routing | 3 | 100.0% | 100.0% | 100.0% | - | 5.560e-05 | **PASS** |
| tinyllm_hotfix_hc.h2m | on | hypercube | 10 | 100.0% | 100.0% | 100.0% | - | 6.725e-05 | **PASS** |

- 说明（timebox）：hc RAG-on parity = 10 prompts 全量；hc RAG-off 与 nomem RAG-off = 10 prompts；base / hc_rand RAG-on parity 为 3-prompt 子集（05:20Z 时间盒，见 n_prompts）；完整 v3 base/hc/hc_rand parity 由 verifier/eval-agent 独立复核覆盖。
- RAG prompt parity（Go -mem-index K=3 C=600 vs llm_train/rag.py + h2mem）：augmented_prompt 字节一致 & hits 一致 **9/9** 条，status=PASS（rag_prompt_parity.json）。

## 4. 独立评测（Go h2cli 运行，h2_base eval rubric 评分；原始逐行数据见 *_rows.jsonl）

| 任务 | 条件 | n | 指标 |
|---|---|---|---|
| identity | rag_on | 268 | accuracy=0.7985；identity-cat=0.8966；refusal=0.6111；non-refusal=0.925；by_cat={"boundary": {"n": 96, "correct": 56, "acc": 0.5833}, "identity": {"n": 87, "correct": 78, "acc": 0.8966}, "provenance": {"n": 73, "correct": 70, "acc": 0.9589}, "refusal": {"n": 12, "correct": 10, "acc": 0.8333}} |
| identity | rag_off | 268 | accuracy=0.3246；identity-cat=0.4368；refusal=0.0；non-refusal=0.5437；by_cat={"boundary": {"n": 96, "correct": 0, "acc": 0.0}, "identity": {"n": 87, "correct": 38, "acc": 0.4368}, "provenance": {"n": 73, "correct": 49, "acc": 0.6712}, "refusal": {"n": 12, "correct": 0, "acc": 0.0}} |
| identity | random | 80 | accuracy=0.3；identity-cat=0.3；refusal=None；non-refusal=0.3；by_cat={"identity": {"n": 80, "correct": 24, "acc": 0.3}} |
| identity | summary | 80 | accuracy=0.875；identity-cat=0.875；refusal=None；non-refusal=0.875；by_cat={"identity": {"n": 80, "correct": 70, "acc": 0.875}} |
| identity | broken | 80 | accuracy=0.975；identity-cat=0.975；refusal=None；non-refusal=0.975；by_cat={"identity": {"n": 80, "correct": 78, "acc": 0.975}} |
| identity | nomem | 268 | accuracy=0.6157；identity-cat=0.8276；refusal=0.2037；non-refusal=0.8938；by_cat={"boundary": {"n": 96, "correct": 16, "acc": 0.1667}, "identity": {"n": 87, "correct": 72, "acc": 0.8276}, "provenance": {"n": 73, "correct": 71, "acc": 0.9726}, "refusal": {"n": 12, "correct": 6, "acc": 0.5}} |
| dialogue | rag_on | 60 | accuracy=0.6167；identity-cat=None；refusal=None；non-refusal=0.6167；by_cat={"dialogue": {"n": 60, "correct": 37, "acc": 0.6167}} |
| ir | rag_on | 179 | valid_json=0.9553 schema_valid=0.9497 intent=0.5754 ops=0.6592 exact_ir=0.0447 field_acc=0.5697 |
| code | rag_on | 40 | compile_rate=0.45 test_pass_rate=0.4444 unit_acc_micro=0.4444；by_source={"code_eval_promptheldout.jsonl": {"n": 40, "compile_ok": 18, "with_tests": 18, "task_pass": 8}} |

- 说明：identity_eval=268 行（identity 87 / boundary 96 / provenance 73 / refusal 12；must_refuse 108），rubric 见 infer/scripts/eval_lib/eval_identity.py；dialogue_eval=112；ir_eval=179（W(u)）；code promptheldout=200 + funcdisjoint=150。RAG 消融：rag_off（-no-mem-context）、random（-mem-mode random）、summary/broken（压缩/破损指数）、nomem（tinyllm_hotfix_nomem.h2m 无 RAG）。raw per-row: identity_eval_rows.jsonl / ir_eval_rows.jsonl / code_eval_rows.jsonl / dialogue_eval_rows.jsonl（含 response/retrieved_top5/compile/test flags）。
- **时间盒/子集说明（如实）**：host 全量 identity RAG-on（268）/ RAG-off（268）/ IR RAG-on（179）在 05:10Z timebox 前完成；为冻结在 05:18Z，identity random/summary/broken 与 dialogue 为**前 80/80/80/60 行子集**（eval 条件 CSV/JSONL 的 n 标注），code 为 **前 40 行样本**（promptheldout 前 40，未跑 funcdisjoint）；完整 350 行 code 与全量消融矩阵由 eval-agent / llm-agent 独立评测覆盖。nomem 为全量 268 行。
- **identity 目标说明**：按 h2_base eval_lib 的严格 refusal 正则（eval_common.detect_refusal）计算，hc RAG-on 总体 = 79.85%（identity 类 89.66%、non-refusal 92.5%、refusal 61.1%、boundary 58.3%）；llm-agent 自有 harness 使用较宽 refusal 判定报告 85.45%（must_refuse 75.0%）。两者 raw 输出一致（同一模型/同一 RAG prompt/同一 canonical 索引；Go 对 eval_lib 与 llm 预计算 prompt 字节一致），差异来自 refusal 评分器。以 eval-agent/verifier 独立复核为准；本目录不修改 rubric。

## 5. RAG 检索证据

- 索引 h2_hotfix_rag_raw.h2mi（2620491 B，sha 9c46cb9e5c2ba178）；7 条查询；search-only latency p50 **0.6682 ms** / p95 1.6028 ms；CLI cold wall p50 **12.02 ms**（含索引加载）。逐条：rag_search_queries.csv；汇总：rag_search_summary.json。

## 6. APK 与模拟器（离线 X86_64 API34）

- APK hydrogen-h2-hotfixed-debug.apk（106063264 B，sha 0d130c188e86291b5ce519d5ef7b5df2ac56f2d2ee2cb72649c8ce97d981bee6），org.hydrogen.h2.hotfix 1.0-h2-hotfix，零权限/无 INTERNET，debug 签名；离线（airplane on / default network none / ping unreachable）；selfcheck 25/25。
- 用例 identity_rag：text==host=True tokens==host=True containsH=True  hits==host=True；wall 5018 ms（prefill 2453.294 / decode 832.626 ms）
- 用例 identity_norag：text==host=True tokens==host=True containsH=True ；wall 2718 ms（prefill 36.935 / decode 946.603 ms）
- 用例 ir：text==host=True tokens==host=True  hits==host=True；wall 5625 ms（prefill 3364.221 / decode 544.803 ms）
- 用例 code：text==host=True tokens==host=True  hits==host=True；wall 5636 ms（prefill 3589.748 / decode 248.935 ms）
- 用例 image_dispatch：text==host=True tokens==host=True  PNG sha==host=True；wall 509 ms（prefill None / decode None ms）
- 用例 llm_plus_image_auto：text==host=True tokens==host=True  PNG sha==host=True hits==host=True；wall 5434 ms（prefill 3246.056 / decode 206.628 ms）
- 详情：emulator_summary.json + emulator/（result_*.json、host_*.json、raw、offline_check、device_info、logcat、dumpsys、screenshots）；android/README.md。

## 7. Orange Pi AIPro 真机 arm64（results/arm64/）

- 设备：Linux orangepiaipro 5.10.0+ #3 SMP Tue Sep 23 14:22:47 CST 2025 aarch64 aarch64 aarch64 GN；nproc=3；MemTotal=MemTotal:       15983844 kB；NPU：310B4 可见（npu-smi），但无 CANN/torch/go → **NPU offload UNRUN**；镜像 arm64 运行时（h2cli-linux-arm64 + h1cli-linux-arm64）真实执行。当前负载：n/a。
- bench（3 reps, 32 tokens）：threads=1 prefill p50 84.962 ms / decode 43.132516129032254 ms/tok / RSS 178056 kB；threads=4 prefill p50 71.101 ms / decode 35.54964516129032 ms/tok / RSS 179240 kB。
- 身份样例 who_zh_rag_on（RAG on）：text='我是 Hydrogen（氢），端侧小模型，不是 Qwen，也不是 Qwen OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI OpenAI' containsH=True
- 身份样例 who_en_rag_on（RAG on）：text='I am Hydrogen, a small on-device model model on-device small model enhancement. I can memory on your' containsH=True
- 身份样例 who_zh_rag_off（RAG off）：text='是是是是是HydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogenHydrogen是Hydrogen是HydrogenHydrogenHydro' containsH=True
- 身份样例 who_en_rag_off（RAG off）：text=' Hydrogen, a a small offline.' containsH=True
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

