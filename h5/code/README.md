# H5-Code v1（35B 教师蒸馏首版）— 结果与负结果

> 结论先说：**Qwen4-35B-A3B 教师 HumanEval 91.46%，Qwen2.5-Coder-1.5B 基线 72.56%，本轮 342 条 SFT 学生 68.29%——第一版蒸馏没有提升，反而下降 4.27pp；不部署为学生替换。** 这是一次真实训练+官方评测的负结果，不粉饰。

## 1. 教师与学生

- 教师：`Qwen4-35B-A3B`（35B MoE，本机 `Qwen4-35B-A3B-GGUF/UD-IQ2_M`，Hydrogen llama.cpp build-rocm，`-np 4`，端口 21650；生成时关闭 thinking：`chat_template_kwargs={enable_thinking:false}`，否则答案在 `reasoning_content`）。
- 学生：`Qwen2.5-Coder-1.5B-Instruct`（hf-mirror/ModelScope 下载到 `models/Qwen2.5-Coder-1.5B-Instruct`，3.09GB）；这是**预训练底座微调**，不是从零 H5-Coder；不是 35B 教师权重。
- 训练：LoRA r=16/alpha=32，342 条 train（226 code + 116 UNKNOWN）、15 dev；3 epochs，effective batch 16，max_len 640，lr 1e-4；**107.9s**，train loss **0.5009**，trainable 18.46M/1.56B (1.18%)，peak reserved 6.17GB；合并保存 `models/student-merged-v1`。

## 2. 官方标准结果（同协议、同 prompt、greedy n=1、temperature=0、max_tokens=1024）

| 模型 | HumanEval-164（OpenAI 官方题/测） | 95% CI | UNKNOWN/不知道 | 平均输出 | 平均延迟 |
|---|---|---|---|---|---|
| Qwen4-35B-A3B 教师 | **150/164 = 91.46%** | [86.18, 94.85] | 0/164 | 212 tok | 11.1s（含排队） |
| Qwen2.5-Coder-1.5B 基线 | **119/164 = 72.56%** | [65.27, 78.81] | 0/164 | 159 tok | 3.57s |
| H5-Code v1 学生（SFT 342） | **112/164 = 68.29%** | [60.82, 74.93] | 0/164 | 77 tok | 1.68s |

- 证据：`bench/results/runs/humaneval164_{base...,student_merged_v1,teacher...}/` 下 `REPORT.md/report.json/generations.jsonl/executions.jsonl/per_task.jsonl`；原始数据/测试协议哈希在 report。
- 学生失败：AssertionError 42、NameError 6、TypeError 2、AttributeError 1、ValueError 1；输出明显变短（77 vs 159 tok），说明 SFT 学到了更短的风格，但没学到更多正确性。
- **负结果解释（假设，未做消融）**：342 条太小；模板题/UNKNOWN 数据把模型拉向短答与“先 UNKNOWN”格式；HumanEval 用 chat/instruct 协议且没有 UNKNOWN 指令；LoRA 3 epochs 可能过拟合模板。需要更多真实代码题、混合保持通用代码能力、分离 UNKNOWN 训练、做数据规模/轮数消融后再判断。

## 3. 诚实弃答（补充集，非标准 benchmark）

- `unknown_eval` 是作者构造的 46 条（contradictory 3、out_of_scope 6、underspecified 15、unsolvable 4、unsupported_language 18），system prompt 明确要求 UNKNOWN；**不是标准 benchmark，易饱和**。
- 学生：**46/46 abstain**，false-answer 0；base 在带同样的弃答 system prompt 下也 **46/46 abstain**（但 base 21.7% 仍带 code block；student 0%）——所以这组不能证明学生比 base 更会识别“不知道”，只能说明指令遵循；**无弃答指令的 HumanEval 两者都是 0/164 UNKNOWN**。
- 另一组作者弃答补充集（30 条，base）：controls 10/10；unanswerable 9/10、underspecified 8/10，非可答合计 17/20=85% abstain、15% 误答（未做语义判分）。

## 4. 数据与审计

- `data/template_train.jsonl` 226 code；`data/unknown_train.jsonl` 116；`data/sft_train.jsonl` 342；`data/unknown_eval.jsonl` 46；`data/eval_pool.jsonl` 63（44 code + 19 unknown）。
- 模板题覆盖字符串/列表/字典/滑窗/区间/图/DP/矩阵/日期/栈/编码/校验等 30+ 家族；保留 5 个家族作为 template eval（`roman,bits,game_of_life,schedule,vectors`），**不是独立来源 held-out**。
- 污染审计：HumanEval 最大 8-gram Jaccard **0.0417**、MBPP **0.0267**（阈值 0.5）；训练/评测 prompt 去重后 342 唯一；未使用 HumanEval/MBPP 题目/答案训练。见 `data/audit_report.json`。
- 模板 eval（44 code +19 unknown，作者侧）：base code pass 0/44（全部被 UNKNOWN 指令带成弃答）、student **35/44 = 79.55%**、unknown 19/19；这是**自建模板 eval，不是独立 benchmark**，与 HumanEval 的负结果不一致，说明数据分布/协议影响很大。

## 5. 当前交付状态

- APK/EXE **不包含** H5-Code；APK 收口为窄任务+本地“我不知道”（72/72）；Win7+ 窄版 H5Win 已交付（11/11、22/22，wine/Linux，未真机 Win7）。
- 1.5B 学生 `models/student-merged-v1` 保留供复现，**不部署**；base Qwen2.5-Coder-1.5B 仍是当前代码能力首选（HumanEval 72.56%）。
- 未完成/未宣称：MBPP-500 base 只生成 248/500（incomplete，不报 pass@1）；teacher MBPP 进行中；LiveCodeBench 已准备但未跑；无 pass@k、无 SWE-bench、无独立 hidden test；无代码模型 Win7 推理。

## 6. 关键文件

- `scripts/gen_template_tasks.py`、`scripts/task_templates*.py`、`scripts/gen_unknown.py`、`scripts/build_sft.py`、`scripts/train_lora.py`、`scripts/infer.py`、`scripts/summarize_eval.py`、`scripts/teacher_client.py`
- `bench/harness/`（HumanEval/MBPP 执行评测，官方数据）、`bench/results/runs/`、`bench/results/unknown_eval/`、`bench/README.md`
- `data/audit_report.json`、`results/summary_{base,student}.json`、`models/student-merged-v1/`（未进 git，路径与 sha 另记）

## 7. 下一步（如果继续）

1. 先扩大真实代码数据（非模板、非 benchmark 泄漏），如 teacher 生成 2k-5k 带测试的题，或 CodeContests/CodeAlpaca 风格；做数据规模/轮数消融。
2. 把 UNKNOWN 数据与代码 SFT 分阶段或降比例，避免稀释 HumanEval；在 HumanEval 风格提示上混合少量数据，惩罚“过度短答/提前 UNKNOWN”。
3. 试 full fine-tune / 更大学生（3B/7B）对照；评测 MBPP、LiveCodeBench；加 pass@10/100 与 independent hidden tests。
4. 代码模型进 EXE 前，先确认 Win7 的 1.5B CPU 推理路径（llama.cpp 旧版/其他）；当前 EXE 只证明窄任务链可在 Win7 目标上跑。

