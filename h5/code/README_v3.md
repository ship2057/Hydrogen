# H5-Code v3 — MBPP official train-split distillation (code-only, two prompt styles)

> 负责人：`h5-code`（tree-a828bc6086fd2406，Round 2）。主机 204：`/ship-ai/Hydrogen/h5/code`；本地镜像：`/home/ship-2057/dsh-space/tai/H5/code`。
> **结论：HumanEval-164 仍是负结果——v3 学生 greedy pass@1 = 94/164 = 57.32%，低于 base 72.56%（-15.24pp），也低于 v1 68.29%、v2 59.76%。MBPP-500：301/500 = 60.20%（95% CI [55.85%, 64.40%]），高于 base 56.40%（282/500，+3.80pp，CI 与 base 重叠）——MBPP 有小幅正迁移，但 HumanEval 大幅下降，整体不算命中提升。`student-merged-v3` 不部署、不替换 base、不改 APK/EXE。**

## 0. TL;DR

| 项目 | 结果 |
|---|---|
| 数据源 | **仅** MBPP 官方 raw train split：`bench/data/raw/mbpp.jsonl` 的 task_id **1–10 + 511–974 = 474 题**（不是 374；511..974 为 464 题）。test split task_id **11–510（500 题）严禁进入训练**；HumanEval 不进入训练 |
| Teacher | 204 本机 Qwen4-35B-A3B GGUF（`21650/v1`，alias `teacher`，`enable_thinking=false`），prompt 用 h5-bench harness 的 `SYSTEM_MBPP + USER_MBPP_TEMPLATE`（text + 官方 tests） |
| Teacher 通过率 | 首轮 391/474（82.5%）；对 83 条失败重试一次再收 13 条 → **404/474 接受（85.2%）**，70 条最终拒绝（AssertionError 64、SyntaxError 4、NameError 1、IndexError 1） |
| 过滤方式 | 官方 `test_list` + `test_setup_code`，逐 assert 在隔离 subprocess 执行（直接复用 `bench/harness/execution.py::check_mbpp`，超时 15s），全部通过才接受 |
| SFT | **code-only**，无 UNKNOWN、无 reasoning；assistant 仅一个 ```python 代码块。每题 2 种 prompt 风格：HumanEval 风格（`SYSTEM_HUMANEVAL` + 函数签名/docstring + 2 条 doctest 示例）与 MBPP 风格（`SYSTEM_MBPP` + text + 官方 tests）。合计 **808 条**（404×2；train 776 / dev 32；dev 为 task 级留出 16 题） |
| 训练 | LoRA r=16 / α=32 / 7 投影层，18.46M 可训练（1.18%），776 条 × 3 epochs，effective batch 16，max_len 1152（实际 max 797、mean 243.6、mean supervised 60.5、0 截断）；**224.1s**，train_loss **0.1116**，peak VRAM **6.60GB**（allocated）/ 7.24GB reserved |
| HumanEval-164（同协议 greedy） | base **72.56%**（119/164）；teacher **91.46%**（150/164）；v1 68.29%（112）；v2 59.76%（98）；**v3 57.32%（94/164，95% CI [49.66%, 64.63%]）** → -15.24pp vs base；abstain 0/164 |
| MBPP-500（同协议 greedy） | base **56.40%**（282/500，CI [52.02, 60.68]）；teacher **75.40%**（377/500）；**v3 60.20%（301/500，CI [55.85, 64.40]）** → +3.80pp vs base（CI 重叠） |
| 污染审计 | 404 个训练 task_id 全部 ⊆ train split，与 test 11–510 交集 **空**；8-gram Jaccard 对 HumanEval-164 与 MBPP test split（text+tests 及 prompt-only）最大值均为 **0.0**，>0.3 / >0.5 计数全 **0** |
| 部署状态 | 未部署、未替换 base、未改 APK/EXE；teacher 保持 ON；host 未 poweroff |

## 1. 数据协议与落盘

### 1.1 划分与污染边界
- `bench/data/raw/mbpp.jsonl` 共 974 行，task_id 1..974。官方 train split = `1–10` ∪ `511–974` = **474 题**；官方 test split = `11–510` = 500 题（即 `bench/data/mbpp_500.jsonl`）。
- 脚本启动即断言：`len(train) == 474`、`train_ids ∩ test_ids == ∅`；build 阶段再次断言 accepted IDs ⊆ train 且 ∩ test = ∅。
- **未使用**：test split 11–510 的题目/测试/代码、HumanEval-164 的题目/测试/答案（HumanEval 仅在审计函数里只读加载用于 8-gram 对比，以及作为标准评测集）。
- **未使用**：MBPP 官方 `code`（canonical solution）不作为 SFT target；SFT target 全部是 teacher 生成的代码（canonical code 仅在审计里用于计算相似度，见 1.4）。

### 1.2 Teacher 生成与执行过滤（`scripts/v3_mbpp_data.py`）
- 对每题构造 MBPP 协议 prompt（`bench/harness/prompts.py::build_mbpp_messages`：`SYSTEM_MBPP` + text + `test_setup_code` + 官方 `test_list`），调 teacher（`chat_template_kwargs={"enable_thinking": false}`，temperature 0.2，max_tokens 800，4 并发）。
- 用 `prompts.extract_code(..., "mbpp")` 抽取代码块；用 `execution.check_mbpp(problem, code, timeout=15)` 对每个官方 assert 在独立 subprocess（`python -I`、RLIMIT、超时）执行；全部通过才接受；失败写入 `teacher_mbpp_train_rejects.jsonl` 并记录 failure_type。
- 结果：pilot 20 题 18 接受（19.5s）→ 全量 454 题首轮 373 接受（269.9s）→ 对 83 条首轮失败重试一次（temperature 0.45，95.4s）再接受 13 条。**最终 404/474 接受（85.2%）**；70 条最终拒绝（AssertionError 64、SyntaxError 4、NameError 1、IndexError 1）。
- 接受样本的 teacher 输出：completion tokens 均值 68.2（max 523），prompt tokens 均值 215.2；teacher elapsed 均值 1.87s。
- 数据文件：`data/v3/mbpp_train_474.jsonl`（train 原始 474 题）、`data/v3/teacher_mbpp_train.jsonl`（404 接受，含 teacher_code、test_list、entry_point、humaneval_prompt）、`teacher_mbpp_train_rejects.jsonl`（70 拒绝）、`teacher_mbpp_stats.json`。

### 1.3 SFT 构造（`scripts/v3_build_sft.py`）
- **风格 A（humaneval）**：`messages = [SYSTEM_HUMANEVAL, USER_HUMANEVAL_TEMPLATE.format(prompt=<sig+docstring>), assistant]`；`<sig+docstring>` 由 teacher 代码 AST 提取入口函数（tests 中被调用的函数）生成：`def <entry>(<args>):` + 任务 text 作为 docstring + 最多 2 条由官方 assert 转成的 doctest 示例（`>>> call` / `expected`），与 HumanEval 的“签名+docstring+doctest”形态一致。
- **风格 B（mbpp）**：`messages = build_mbpp_messages(problem)`（`SYSTEM_MBPP` + text + 官方 tests）+ assistant，与 MBPP 标准评测协议逐字一致。
- **Assistant 统一为**：` ```python\n<teacher_code>\n``` `，只含代码块，无 reasoning、无 UNKNOWN（审计：808/808 通过“仅一个 python 代码块”检查；UNKNOWN/不知道 泄漏 0）。
- 每题生成 2 条样本：**808 条**（404 humaneval + 404 mbpp）；task 级确定性切分（按 task_id 排序每 24 题留 1 题）→ dev 16 题（32 条：16+16）、train 388 题（**776 条**：388+388）。dev task_id：525, 553, 585, 615, 646, 673, 698, 729, 758, 787, 813, 840, 869, 896, 923, 949。
- 落盘：`data/v3/sft_v3_train.jsonl`（776）、`sft_v3_dev.jsonl`（32）、`sft_v3_all.jsonl`（808）、`audit_v3.json`。

### 1.4 污染审计（`data/v3/audit_v3.json`）
- 训练 task_id：404 个，全部 ⊆ {1–10, 511–974}；与 test 11–510 交集 `[]`；覆盖 1–10 中的 9 题 + 511–974 中的 395 题。
- 8-gram 词面 Jaccard（SFT prompt+assistant vs 基准 blob；prompt-only text 也单独算）：
  - HumanEval-164（prompt+canonical_solution）：max **0.0**，>0.3 计数 0，>0.5 计数 0；
  - HumanEval prompt-only：max **0.0**；
  - MBPP test split 11–510（text+code+test_list）：max **0.0**，>0.3 计数 0，>0.5 计数 0；
  - MBPP test split prompt-only text：max **0.0**。
- 结论：在 8-gram 词面层面，训练数据不含 MBPP test split 与 HumanEval 的题目/测试/代码文本；MBPP 官方 train/test 本身是 disjoint split，但注意该审计是词面级，不能排除语义级相似（MBPP 数据集本身存在已知的近似重复争议）。
- 参考信息（非污染）：teacher 代码与 MBPP train 的 canonical `code` 的 8-gram Jaccard 均值 0.0325，max 1.0（短单行解可能完全相同），exact 字符串相等 0 条；target 始终是 teacher 输出。

## 2. 训练（`scripts/train_lora.py`，复用 v1 代码）

- 环境：204 单卡 AMD Radeon AI PRO R9700 32GB；torch 2.14.1+rocm7.2、transformers 4.57.3、peft 0.22.0；`HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0`；Qwen2 rotary patch 启用。
- 配置：LoRA r=16、alpha=32、dropout=0.05、target q/k/v/o/gate/up/down_proj；3 epochs；batch 2 × grad-accum 8 = 16；lr 1e-4 cosine；warmup 5%；max_len 1152；bf16；gradient checkpointing；sdpa；seed 42；**147 optimizer steps**。
- 数据长度（`logs/v3_train.log`）：examples 776、max_len 797、mean_len 243.6、mean supervised tokens 60.5、truncated 0。
- 结果（`models/student-lora-v3/train_info.json`）：**train_loss 0.1116**（v1 为 0.5009——v3 是 code-only 单块 target，更易拟合）、elapsed **224.1s**、peak VRAM allocated **6.60GB** / reserved 7.24GB。
- 产物：`models/student-lora-v3/`（PEFT adapter）、`models/student-merged-v3/`（merged HF）。

## 3. 标准评测（h5-bench harness，同协议不变）

协议：`bench/harness/prompts.py`（`he_mbpp_chat_v1`）；HumanEval 用 `SYSTEM_HUMANEVAL` + 官方 prompt，MBPP 用 `SYSTEM_MBPP` + text + 官方 tests；greedy（temperature=0, top_p=1, n=1, max_tokens=1024），HF transformers + rotary patch；官方测试隔离执行。v3 运行命令见 `scripts/run_v3_he.sh` / `scripts/run_v3_mbpp.sh`。

### 3.1 HumanEval-164
| 模型 | 结果 | 95% CI | UNKNOWN/不知道 | 平均 completion tokens | 备注 |
|---|---|---|---|---|---|
| base Qwen2.5-Coder-1.5B-Instruct | **119/164 = 72.56%** | [65.27, 78.81] | 0/164 | 159.3 | 基线 |
| teacher Qwen4-35B-A3B | 150/164 = 91.46% | [86.18, 94.85] | 0/164 | 212 | 参照 |
| student v1（模板 342，混 UNKNOWN） | 112/164 = 68.29% | [60.82, 74.93] | 0/164 | 77.3 | 负结果 |
| student v2（模板 HumanEval 风格） | 98/164 = 59.76% | — | 0/164 | 61.6 | 负结果 |
| **student v3（MBPP train，code-only，双风格）** | **94/164 = 57.32%** | [49.66, 64.63] | **0/164** | **76.5** | **负结果（-15.24pp vs base）** |

证据：`bench/results/runs/humaneval164_student_merged_v3/{REPORT.md,report.json,generations.jsonl,executions.jsonl,per_task.jsonl}`（run id `humaneval164_student_merged_v3`）。

**失败分析（来自 `per_task.jsonl` + `generations.jsonl`）**：
- v3 失败 70 题：AssertionError 47、**NameError 18**、ValueError 2、AttributeError 1、TypeError 1、SyntaxError 1；base 失败 45 题（NameError 仅 1）。abstain 两者均 0/164。
- **NameError 的直接原因：丢 import**。统计输出中使用了 `List/Dict/Tuple/...` 泛型注解却没有 `from typing import ...` 的样本：base 47 个使用、缺 import **0**；v1 23 个使用、缺 0；v2 2 个使用、缺 2；**v3 13 个使用、缺 13**。例：`HumanEval/0` 输出 `def has_close_elements(numbers: List[float], ...)` 但没有 `from typing import List`（基线和 v1 都会补 import）。
- 输出显著变短：v3 平均 76.5 tokens（base 159.3，v1 77.3）；v3 的 teacher target 平均只有 60.5 个监督 token（MBPP 多为短函数/单行解），SFT 把 base 的“补全 import/helper/完整函数体”习惯压掉了。

### 3.2 MBPP-500（test split 11–510，未进训练）
协议同 3.1（MBPP 用 `SYSTEM_MBPP` + text + 官方 tests，greedy，max_tokens 1024；500 题 test split 11–510，全部未进训练）。

| 模型 | 结果 | 95% CI | 平均 completion tokens | 失败分布 |
|---|---|---|---|---|
| base Qwen2.5-Coder-1.5B-Instruct | 282/500 = **56.40%** | [52.02, 60.68] | 94.5 | Assertion 179、NameError 12、TypeError 11、IndexError 7、SyntaxError 2 等 |
| teacher Qwen4-35B-A3B | 377/500 = **75.40%** | [71.44, 78.97] | 96.9 | Assertion 120、IndexError 1、SyntaxError 1、TypeError 1 |
| **student v3** | **301/500 = 60.20%** | [55.85, 64.40] | **70.9** | Assertion 178、NameError 8、TypeError 6、SyntaxError 2、IndexError 2、ValueError 1、timeout 2 |

- **相对 base +3.80pp（+19 题），但 95% CI 重叠**（差值约 1.2σ），只能算“小幅正迁移/方向性改善”，不足以声称显著提升；相对 teacher 仍有 -15.2pp。
- 输出仍明显更短（70.9 vs 94.5 tokens）；失败类型与 base 相近（Assertion 占绝大多数），NameError 从 12 降到 8。
- 证据：`bench/results/runs/mbpp500_student_merged_v3/{REPORT.md,report.json,generations.jsonl,executions.jsonl,per_task.jsonl}`（run id `mbpp500_student_merged_v3`）；耗时：生成 ~6 min + 执行 95.4s（500 题）+ 报告。
- 解读：v3 训练数据就是 MBPP train（prompt 里带 tests、teacher 短解），在 MBPP 同协议 test 上获得小幅增益属于分布内迁移；不能据此认为通用代码能力提升。

## 4. 结论与失败归因
1. **v3 在 HumanEval 上更差（57.32%，-15.24pp）**：MBPP train 的 teacher 解普遍很短（completion 均值 68.2 tokens；SFT 监督 token 均值 60.5），且 MBPP 协议的 prompt 自带上/下文测试、不需要 typing import；3 epochs 后模型学到“短、直接、带 fence”的风格，丢掉了 base 在 HumanEval 上补 import/完整实现的先验（NameError 18，其中 13 条是 typing 泛型缺 import）。
2. **“只用真实题目”不等于“分布对齐”**：虽然 v3 用的是真实 MBPP train（不是模板），但 prompt 形态（MBPP: text+tests vs HumanEval: 签名+docstring+doctest / 代码补全）与答案长度分布仍和 HumanEval 差距大；双风格混合（50% MBPP 风格带完整 tests）没有解决 HumanEval 评测时的 import/补全行为。
3. **MBPP 上的迁移**：MBPP train→MBPP test 有小幅正迁移（282→301，+3.80pp，CI 重叠），说明 SFT 学到了 MBPP 协议的短代码风格与部分题型；但 HumanEval -15.24pp（119→94）是明显的分布外退化。综合看：**分布内小赚、分布外大亏，不算命中提升**。
4. **不保留为 H5-Coder**：按 lead “命中提升才保留”的规则，v3 不保留为 H5-Coder： base Qwen2.5-Coder-1.5B（HumanEval 72.56% / MBPP 56.40%）仍是当前代码能力首选；v3 权重仅留作负结果与诊断（`models/student-lora-v3`、`models/student-merged-v3`）。

## 5. 限制与未做
- 单次 greedy（n=1）、单 seed、仅 HumanEval-164 / MBPP-500；无 pass@k、无多 seed/CI 对比检验（CI 有重叠区间需自行解读：v3 [49.66,64.63] 与 base [65.27,78.81] 不重叠，方向上明确低于 base）。
- 未做消融：2 epochs vs 3 epochs、仅 MBPP 风格 vs 仅 HumanEval 风格、混入 base replay/通用代码数据、模型规模（3B/7B）与全参微调均未跑；因此“风格/轮数/数据量”各自贡献无法拆分。
- MBPP train 的 canonical code 仅用于审计相似度，未用于 SFT；teacher 输出在简单题上可能与 canonical 高度相似（max Jaccard 1.0、均值 0.0325）。
- 污染审计是 8-gram 词面级；MBPP 数据集已知存在语义近似重复，无法排除语义级相关性；HumanEval 未进入训练，但 HumanEval 与 MBPP 存在少量同源题型（公开事实），本报告不作“零语义重叠”声明。
- 训练数据中 HumanEval 风格 prompt 的 doctest 示例来自 MBPP train 的官方 assert（每题最多 2 条）；MBPP 风格 prompt 含 train 的官方 tests。MBPP test split 的 tests/答案从未被读取用于训练。
- MBPP-500 的 v3 评测由本轮 h5-code 用 h5-bench harness 运行并写入 `bench/results/runs/mbpp500_student_merged_v3/`（base 282/500、teacher 377/500 为 h5-bench 既有结果）；HumanEval-164 v3 同。
- 未改 APK/EXE、未做 GGUF/端侧转换、未做 LCB 评测（本轮未跑）。

## 6. 文件与复现
- 数据：`data/v3/`（`mbpp_train_474.jsonl`、`teacher_mbpp_train.jsonl`、`teacher_mbpp_train_rejects.jsonl`、`teacher_mbpp_stats.json`、`sft_v3_{train,dev,all}.jsonl`、`audit_v3.json`）。
- 脚本：`scripts/v3_mbpp_data.py`、`v3_build_sft.py`、`v3_manifest.py`、`run_v3_teacher.sh`、`run_v3_train.sh`、`run_v3_he.sh`、`run_v3_mbpp.sh`（以及复用 `train_lora.py`、`infer.py`、`teacher_client.py`、`prompts.py`、`common.py`）。
- 日志：`logs/v3_teacher.log`、`logs/v3_train.log`、`logs/v3_he.log`、`logs/v3_mbpp.log`。
- 模型：`models/student-lora-v3/`、`models/student-merged-v3/`；哈希见 `MODEL_SHA256SUMS_V3` 与 `DATA_MANIFEST_V3.json`。
- 评测：`bench/results/runs/humaneval164_student_merged_v3/`、`bench/results/runs/mbpp500_student_merged_v3/`（h5-bench 目录）。

```bash
cd /ship-ai/Hydrogen/h5/code
# 1) teacher 生成 + 官方测试过滤（474 题，4 并发，可断点续跑）
venv/bin/python scripts/v3_mbpp_data.py --workers 4 --max-tokens 800 --temperature 0.2 --timeout 15
venv/bin/python scripts/v3_mbpp_data.py --workers 4 --max-tokens 800 --temperature 0.45 --timeout 15 --retry-rejects
# 2) 构造 code-only SFT（双风格）+ 污染审计
venv/bin/python scripts/v3_build_sft.py
# 3) LoRA 训练（3 epochs）
HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  venv/bin/python scripts/train_lora.py --train data/v3/sft_v3_train.jsonl --dev data/v3/sft_v3_dev.jsonl \
  --out models/student-lora-v3 --merged-out models/student-merged-v3 --epochs 3 --lr 1e-4 \
  --batch-size 2 --grad-accum 8 --max-len 1152 --attn sdpa --gc
# 4) 标准评测（h5-bench harness）
./scripts/run_v3_he.sh
./scripts/run_v3_mbpp.sh
# 5) manifest
venv/bin/python scripts/v3_manifest.py
```
说明：teacher 生成是随机采样（temperature 0.2/0.45），不可 bit 复现；落盘的 teacher/SFT 数据已带 sha256，训练与评测可复现。
