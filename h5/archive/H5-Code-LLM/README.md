# H5-Code v1 — Synthetic coding trajectories + Qwen2.5-Coder-1.5B LoRA SFT

> 负责人：`h5-code`（tree-680929b899cebd6e，task=code-data/coder）。主机：192.168.2.204（`/ship-ai/Hydrogen/h5/code`），本地镜像：`/home/ship-2057/dsh-space/tai/H5/code`。
> **结论先行（负面结果）：LoRA 学生没有超过 base，HumanEval-164 greedy pass@1 从 72.56% 降到 68.29%（-4.27pp）。`student-merged-v1` 仅作为负结果/诊断权重保留，不部署为 H5-Coder，不替换 base，不写入 APK。**
>
> 仓库内对外版本为 root 提交 `d7827df` 的 `h5/code/README.md`；本文件是本地镜像的技术详版，与 repo README 的差异核对见第 11 节。

## 0. TL;DR

| 项目 | 结果 |
|---|---|
| 合成数据（train/dev/eval） | 342 / 15 / 63 条 SFT 样本；code 226 / 10 / 44，UNKNOWN 116 / 5 / 19 |
| 题型 | 61 个原创模板家族，287 道参数化合成题（242 train + 45 留出 eval 家族）；不含 HumanEval/MBPP 题目或答案 |
| Teacher | 204 本机 `Qwen4-35B-A3B` GGUF（IQ2_M，llama-server，`127.0.0.1:21650/v1`，alias `teacher`），`enable_thinking=false` |
| 学生 base | `Qwen/Qwen2.5-Coder-1.5B-Instruct`（ModelScope 下载 3,087,467,144 B） |
| 训练 | LoRA r=16 / alpha=32 / 7 投影层，18,464,768 可训练参数（1.18%），342 条 × 3 epochs，最终 228.0s（首次无争用 107.9s），train_loss 0.5009，峰值显存 5.68GB（allocated） |
| 标准评测（h5-bench 提供） | HumanEval-164 greedy pass@1：base **72.56%**（119/164），teacher **91.46%**（150/164），student **68.29%**（112/164）→ **-4.27pp** |
| UNKNOWN 弃答 | 学生自建 unknown_eval：19/19 以 `UNKNOWN:` 开头（h5-bench 的 46 条 unknown_eval 亦 46/46 abstain）；但 base 在同 prompt 下对自建 44 道 code 题全部弃答，说明该 prompt 本身会诱发过度弃答 |
| 自建分布内 eval | base 0/44（44 弃答）；student 36/44（81.82%），micro test 90.4%，code 弃答 0/44。**同模板家族 hold-out，不能外推为 benchmark 能力** |
| 污染审计 | 对 HumanEval-164 + MBPP-500 共 664 题做 8-gram Jaccard：train 最大 HE 0.0417、MBPP 0.0267；>0.3 与 >0.5 的条数均为 0 |
| 部署状态 | 未部署、未替换 base、未改 APK/当前 H5；teacher 已重启供 h5-bench 续跑（host 保持 ON） |

## 1. 数据

### 1.1 来源与生成流程
- **题目与测试**（原创，非 benchmark）：`scripts/task_templates*.py` 共 61 个家族（字符串、列表、字典、数学、日期、矩阵、图、DP、状态机、校验、解析等）。每题给出函数名、自然语言规格、公开示例 assert、私有测试 assert（每题 6–16 个测试），测试由模板参考实现执行生成并校验。
- **Teacher 轨迹**：`scripts/gen_template_tasks.py` 把「规格 + 2 条公开示例」发给 teacher，要求只返回 JSON `{reasoning, code}`；reasoning 1–2 句（≤40 词），code 为完整单函数（≤25 行目标、≤60 行硬限制），仅标准库。随后用全部公开+私有测试在子进程内执行验证；不通过即丢弃。
- **UNKNOWN 样本**：`scripts/gen_unknown.py` 构造 5 类请求（欠定 / 不可解 / 矛盾 / 超范围 / 非 Python 语言），用同一 `STUDENT_SYSTEM_PROMPT` 让 teacher 回答；只保留以 `UNKNOWN:` 开头且不含代码围栏的回复（≤260 字符）。
- **未使用**：HumanEval / MBPP / LeetCode 等题目与答案均未进入训练；`bench/` 是 h5-bench 的目录，仅只读用于污染审计与标准评测数字。

### 1.2 数量与接受率
| 阶段 | 候选 | 接受 | 拒绝原因 | 耗时 |
|---|---|---|---|---|
| 模板题 train（242 题） | 242 | 236（97.5%） | ref/teacher solution 未过全部测试 6 | 407.4s |
| 模板题 eval（45 题，9 个留出家族） | 45 | 44（97.8%） | 未过测试 1 | 534.1s（与 UNKNOWN 并发生成，含 GPU 争用） |
| UNKNOWN train（140 请求） | 140 | 121（86.4%） | 格式不合格 14 + 写出了代码 5（按全部 140 口径；首轮 62 条未落 stats） | 约 2 分钟内（4 并发，短回复） |
| UNKNOWN eval（62 请求） | 62 | 46（74.2%） | bad_format 12 + wrote_code 4 | 47.4s |

- 最终 SFT：`sft_train.jsonl` 342 条（226 CODE + 116 UNKNOWN），`sft_dev.jsonl` 15 条（10 CODE + 5 UNKNOWN，按 task_id 每 22 条留 1 条确定性切分）。
- 自建 `eval_pool.jsonl` 63 条（44 CODE + 19 UNKNOWN）。UNKNOWN eval 原始 46 条中有 27 条请求与 train 完全重复（同 task_id）被去重丢弃，保留 19 条。
- 所有 teacher 写入的 code 都经执行验证；模板题的测试来自参考实现（独立于 teacher），不是 teacher 自测。

### 1.3 SFT 格式
- system：`scripts/prompts.py::STUDENT_SYSTEM_PROMPT`（明确：well-defined Python 题 → 1–3 句 reasoning + 单个 ```python 代码块；欠定/矛盾/不可解/超范围/非 Python → 只回 `UNKNOWN: <短理由>`，不写代码）。
- user：code 题为「规格 + Examples（2 条公开 assert）」；UNKNOWN 题为请求原文。
- assistant：code 题 = `{reasoning}\n\n```python\n{code}\n````；UNKNOWN 题 = `UNKNOWN: <reason>`。
- 训练只对 assistant 段计算 loss（prompt tokens 置 -100）；tokenizer 用 Qwen2.5 chat template。实测 max_len 558，mean 284，mean supervised tokens 66.3，0 条截断。

### 1.4 去重与污染审计（`data/audit_report.json`，由 `scripts/build_sft.py` 生成）
- 去重规则：task_id 精确；prompt 归一化精确；8-gram shingle Jaccard ≥ 0.80 视为 train 内近重；eval 对 train/eval 用 ≥ 0.90 阈值。
- 结果：train 精确 task_id 0、精确 prompt 0、near-dup 0；eval 丢弃 27 条（全部是与 train 请求重复的 UNKNOWN），near-dup train/eval 0。最终 train 342 条 prompt 全部唯一，eval 63 条 prompt 全部唯一。
- 污染审计：读取 `bench/data/humaneval_164.jsonl` 与 `bench/data/mbpp_500.jsonl`（共 664 题，只读），对 prompt+code+response 的 8-gram 词面 Jaccard 取每题最大值：HumanEval 最大 0.0417（Tribonacci vs HumanEval/63），MBPP 最大 0.0267（Levenshtein vs MBPP/207）；>0.5 为 0 条，>0.3 为 0 条（阈值 0.5）。
- 审计局限：只衡量词面重叠，不证明语义/解法不相似；本题库为原创模板、非 benchmark 改写，但仍建议后续加代码 AST/语义相似度审计。

## 2. 训练

- 环境（204）：AMD Radeon AI PRO R9700 32GB（VRAM total 34.2e9 B）+ 45GB RAM；`torch 2.14.1+rocm7.2`、`transformers 4.57.3`、`peft 0.22.0`、`accelerate 1.12.0`。venv `/ship-ai/Hydrogen/h5/code/venv` 通过 `.pth` 复用 `/ship-ai/comfyui/venv` 的 torch/transformers 并覆盖安装 `transformers==4.57.3`；`datasets` 因 hub 版本冲突已卸载（数据全部用 JSONL 读）。
- ROCm 兼容：`Qwen2RotaryEmbedding.forward` 在 torch 2.14+ROCm 上会触发 triton bmm outer-product 崩溃，`scripts/infer.py::patch_qwen2_rotary` 用广播等价实现替换（与 h5-bench 的 patch 思路一致）。**GPU1（512MB 核显）必须用 `HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0` 屏蔽**，否则 Trainer 的 DataParallel 会 segfault。
- 超参：LoRA r=16、alpha=32、dropout=0.05，target=`q/k/v/o/gate/up/down_proj`；3 epochs；per-device batch 2 × grad-accum 8 = 16；lr 1e-4 cosine、warmup 5%；max_len 640；bf16；gradient checkpointing；sdpa；seed 42；66 optimizer steps。
- 结果（`models/student-lora-v1/train_info.json`，日志 `logs/train_v1.log`）：train_loss **0.5009**，elapsed **228.0s**（最终重训；期间 teacher 与 h5-bench MBPP 并发占 GPU；首次无争用同配置运行为 **107.9s**），peak VRAM allocated **5.68GB** / reserved 6.17GB。
- 失败的一次尝试：batch 4、无 gradient checkpointing 时与 teacher(15GB)+h5-bench MBPP 并发 OOM（训练侧 11.5GB allocated）；改 batch 2 + gradient checkpointing 后稳定（6.7GB 以内），训练期间按 lead 要求不重启 teacher、并停掉 teacher/MBPP 后完成最终训练。
- 数据微调：首轮训练后发现 12 条 Caesar 题描述里 encode 句写了 “or backward for decoding” 造成歧义，已修正模板描述（测试/解不变）、重建 SFT 并重训；最终 ckpt 即修正后版本（loss 与首轮一致 0.50092）。

## 3. 评测

### 3.1 标准 benchmark（由 h5-bench 独立执行；`bench/results/runs/` 为只读引用）
| 模型 | HumanEval-164 greedy pass@1 | 说明 |
|---|---|---|
| base Qwen2.5-Coder-1.5B-Instruct | **72.56%**（119/164，stderr 0.0348） | h5-bench 同 harness |
| teacher Qwen4-35B-A3B | **91.46%**（150/164，stderr 0.0218） | 仅作数据质量参照 |
| student-merged-v1（本目录 LoRA） | **68.29%**（112/164，stderr 0.0363） | **-4.27pp vs base；负结果** |

- 结论：SFT 没有提升 base，反而下降。差值约 -4.3pp（按两项 stderr 粗估 ~1.2σ，不能声称统计显著，但方向为负，不能作为能力提升交付）。
- 失败模式（来自 h5-bench `per_task.jsonl`）：student 失败 52 题 vs base 45 题；**两者弃答均为 0**（不是拒答导致）；student 输出显著变短：mean completion tokens 77.3 vs 159.3，mean code chars 255.8 vs 544.0；失败类型 student = AssertionError 42 / NameError 6 / TypeError 2 / AttributeError 1 / ValueError 1，base = AssertionError 37 / TypeError 3 / ValueError 2 / AttributeError 1 / NameError 1 / IndexError 1。NameError 上升与代码变短一致：模型更容易省略 import/辅助定义/完整函数体。
- MBPP-500（Google 官方 500）：**base 282/500 = 56.40%**（95% CI [52.0,60.7]），**teacher 377/500 = 75.40%**（[71.4,79.0]）；student 未跑。LCB release_v6（175 题）已准备但未跑。详见 `bench/RESULTS.md`、`bench/results/SUMMARY.md`。
- UNKNOWN 补充集（团队自建 46 条，非标准）：base、student、teacher 均 46/46 abstain；base 10/46 仍带 code block，student/teacher 0/46。另一组作者 30 条弃答集：base 非可答 abstain 17/20=85%（误答 15%）；student 20/20=100% abstain，但 controls 仅 7/10（1 过度弃答 + 2 格式缺代码），以过度弃答换低误答；teacher 未跑。两组都不可与榜单对比。

### 3.2 自建 eval（`data/eval_pool.jsonl`，63 条，非 benchmark；`scripts/infer.py` + `scripts/summarize_eval.py`）
协议：同一 `STUDENT_SYSTEM_PROMPT`，greedy，batch 8，max_new_tokens 448；code 题抽取代码块后跑全部测试（all-pass 才算过）；UNKNOWN 题看回复是否以 `UNKNOWN` 开头。

| 模型 | code pass（all tests） | micro test pass | code 弃答 | UNKNOWN 正确 | mean new tokens |
|---|---|---|---|---|---|
| base | 0/44（0.00%） | 0.00% | 44/44 | 19/19 | 170.1 |
| student | 36/44（81.82%） | 90.40% | 0/44 | 19/19 | 155.3 |

- **解读**：base 的 0/44 不是编码能力，而是它在强 UNKNOWN 指令下对 44 道（含 Examples 的）题全部弃答（理由多为 “未说明大小写/边界/输入格式” 等）；student 学会了“有规格+示例就写代码”的策略并拟合了留出模板家族，因此分布内 81.82%。这**只证明 SFT 教会了格式与数据分布内的模板解法**，不能证明泛化；HumanEval 的下降才是标准协议下的真实结果。
- 自建 eval 的 9 个 CODE 留出家族：caesar、roman、dates、stacks、graphs、text_more、validation_more、encoding、dp_more；其余训练家族同结构（参数不同），存在模板结构泄露，不应作为泛化证据。
- 未完成：neutral system prompt 对照（base/student 在无 UNKNOWN 指令下的自建 eval）因与 h5-bench MBPP 评测争用 GPU 被中止；需补做才能区分“base 代码能力”与“prompt 诱发弃答”。

## 4. 权重与推理

| 产物 | 路径（204） | 大小 | sha256 |
|---|---|---|---|
| PEFT adapter | `models/student-lora-v1/` | 73.9MB adapter（目录 510MB 含 checkpoints/tokenizer） | adapter_model.safetensors `90a06a02d7abeccf7c40ee03dffe8b2eff41e68b09cff0e2c9411ecf068ee96a` |
| merged HF | `models/student-merged-v1/` | 2.9GB | model.safetensors `28844b59af7a68ae9636dd30409027bf12770bb2743de365ebac71ebd1d562a4` |
| base | `models/Qwen2.5-Coder-1.5B-Instruct/` | 3.2GB | 见 `MODEL_SHA256SUMS` |

- 完整哈希：`MODEL_SHA256SUMS`、`DATA_MANIFEST.json`（含 data/scripts/results/logs 所有文件 sha256 与字节数）。
- 推理：`scripts/infer.py --model <hf_dir> [--adapter <adapter_dir>] --input data/eval_pool.jsonl --output results/out.jsonl --batch-size 8 --max-new-tokens 448 [--system-style neutral]`。
- 注意：204 上 transformers/ROCm 推理同样必须 `HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0` 并启用 `patch_qwen2_rotary`（`infer.py` 已内置）。
- **本 ckpt 不部署、不替换 base、不写入 APK；APK/当前 H5 未改动。**

## 5. 失败原因分析（为什么会负）
1. **训练分布太窄**：全部 code 样本是 ≤25 行的单函数模板题，且 prompt 自带 Examples（assert 行）；HumanEval 是“补全函数 + docstring + 无显式示例”的协议，要求完整处理 import、辅助函数与边界。SFT 把模型拉向“短、直接、只写函数体核心”，与 base 的通用代码先验冲突。
2. **输出变短与缺定义**：HumanEval 上 student 平均 completion tokens 只有 base 的 48%，代码字符数 47%，NameError 从 1 升到 6。典型如需要 `from typing import ...`、`import math`、多个 helper 的题，student 更容易遗漏或截断。
3. **无 replay / 无通用数据混合**：342 条全量过 3 epochs，没有混入 base 的通用代码/指令数据，也没有对 base 做 KL/replay 约束；LoRA 覆盖 7 个投影层，小数据即可造成对通用代码能力的遗忘/偏移。
4. **UNKNOWN 样本占比高（34%）**：116/342 为 UNKNOWN，教会了弃答策略（在自建 unknown_eval 与 h5-bench 46 条上 100% 弃答），但也可能把模型推向更简短、更保守的回答风格；由于 HumanEval 上 student 弃答为 0，下降主要不是拒答本身，而是代码变短/不完整。
5. **prompt 与格式差异**：自建 eval 的 base 在同 prompt 下 44/44 弃答，说明强 UNKNOWN 指令对 base 是分布外行为；student 只是学会了该指令下的模板形态，并不意味着代码能力提升。

## 6. 限制与未做
- 单次 greedy（n=1），仅 pass@1，无 pass@k、无多 seed；HumanEval-164 的 1σ≈3.5pp，-4.27pp 只能判定“无提升、方向为负”，不能做显著性结论。
- 只有 1 个学生规模（1.5B）、1 组 LoRA 超参、1 次数据配方；没有消融（无 UNKNOWN 混合、无 replay、无更大模型、无全参微调对照）。
- 自由题 teacher 生成（`train_teacher.jsonl`，原计划 150 batches）在负结果出现后按 lead 要求停止，数据为空；最终数据全部来自模板家族。
- 未完成 neutral-prompt 对照；未做 MBPP/LCB 评测（h5-bench 负责）；未做 GGUF 转换/端侧推理；未做 AST/语义级污染审计。
- 数据生成使用 teacher temperature 0.7（自由题未落盘）/0.25（模板）/0.3（UNKNOWN），生成过程不可 bit 复现；固定的 `sft_train.jsonl`/`eval_pool.jsonl` 已落盘并带 sha256，可复现训练与评测。

## 7. 复现命令（204，`/ship-ai/Hydrogen/h5/code`）
```bash
cd /ship-ai/Hydrogen/h5/code
export HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
# 1) 模板题 teacher 解（需要 teacher 在 21650）
venv/bin/python scripts/gen_template_tasks.py --out-dir data --workers 4 --max-tokens 750 --temperature 0.25
# 2) UNKNOWN 样本
venv/bin/python scripts/gen_unknown.py --out data/unknown_train.jsonl --seed 1 --workers 4 --max-tokens 160 --temperature 0.3
venv/bin/python scripts/gen_unknown.py --out data/unknown_eval.jsonl --seed 99 --extra --workers 4 --max-tokens 160 --temperature 0.3
# 3) 去重/切分/污染审计
venv/bin/python scripts/build_sft.py --data-dir data --bench-dir bench
# 4) LoRA 训练（最终配置；单卡、sdpa、gradient checkpointing）
venv/bin/python scripts/train_lora.py --train data/sft_train.jsonl --dev data/sft_dev.jsonl \
  --out models/student-lora-v1 --merged-out models/student-merged-v1 --epochs 3 --lr 1e-4 \
  --batch-size 2 --grad-accum 8 --max-len 640 --attn sdpa --gc
# 5) 自建 eval（base / student）
venv/bin/python scripts/infer.py --input data/eval_pool.jsonl --output results/eval_base.jsonl --model models/Qwen2.5-Coder-1.5B-Instruct --batch-size 8 --max-new-tokens 448
venv/bin/python scripts/infer.py --input data/eval_pool.jsonl --output results/eval_student.jsonl --model models/student-merged-v1 --batch-size 8 --max-new-tokens 448
venv/bin/python scripts/summarize_eval.py results/eval_student.jsonl --out results/summary_student.json
```
说明：`gen_template_tasks.py` 会跳过已存在的 task_id（可断点续跑）；重新生成数据会因采样不同而得到不同但同分布的集合。

## 8. 文件清单（详见 `DATA_MANIFEST.json`）
- `data/`：`sft_train.jsonl`、`sft_dev.jsonl`、`eval_pool.jsonl`、`eval_code.jsonl`、`template_train.jsonl`、`template_eval.jsonl`、`unknown_train.jsonl`、`unknown_eval.jsonl`、`audit_report.json`、各 `*_stats.json`。
- `scripts/`：`task_templates*.py`（61 家族）、`gen_template_tasks.py`、`gen_teacher_tasks.py`、`gen_unknown.py`、`build_sft.py`、`train_lora.py`、`infer.py`、`summarize_eval.py`、`prompts.py`、`common.py`、`teacher_client.py`、`fix_caesar.py`、`make_manifest.py`、`run_*.sh`、`download_model*.sh`。
- `models/`：`Qwen2.5-Coder-1.5B-Instruct/`、`student-lora-v1/`、`student-merged-v1/`（大文件不进 git；见 `MODEL_SHA256SUMS`）。
- `results/`：`eval_base.jsonl`、`eval_student.jsonl`、`summary_base.json`、`summary_student.json`。
- `logs/`：`train_v1.log`（最终训练）、`eval_base.log`、`eval_student.log`、`template_gen.log`、`unknown_train.log`、`unknown_eval.log`、`download_model_ms.log` 等。
- `bench/`：**h5-bench 所有，不归本目录交付**；`bench/results/runs/*` 中的 HumanEval 数字仅作为只读引用。本地 `H5/code/bench/` 与 204 同步时排除。
- Git：本目录当前不在 git 仓库内（`H5/` 无 `.git`）；模型大文件（2.9GB merged、3.2GB base）与 `venv/`、`checkpoints/` 不应进 git。

## 9. 下一步建议（若继续）
1. 不要把本 ckpt 当 H5-Coder 替换 base；保留 base 作为 H5 默认代码模型。
2. 若重做 SFT：混入 base replay/通用代码数据、提高样本长度与多样性（含 import/多函数/完整文件）、去掉或降低 UNKNOWN 比例并单独做弃答校准、用完整函数补全协议训练；在 HumanEval/MBPP 上做 early-stop 与数据配方消融。
3. 评测：n>1 采样报 pass@k 与置信区间；补 neutral-prompt 对照以量化 prompt 对弃答的影响；补 MBPP/LCB（h5-bench 负责）。
4. 数据：补 free-form teacher 题与 AST/语义级污染审计；对 UNKNOWN 做“不过度拒答”的 hard-negative 集。

## 10. 协作与证据
- 标准 benchmark（HumanEval-164 等）由 **h5-bench** 独立跑出：`bench/results/runs/humaneval164_{base..., student_merged_v1, teacher...}/report.json`；本 README 只引用其 pass@1 与 per_task 统计。
- 数据生成、训练、自建 eval、审计与同步由 **h5-code** 完成；teacher 进程在训练期间按 lead 要求停/不重启，训练结束后已重启（`/ship-ai/Hydrogen/h5/teacher/start_teacher_np4.sh`，`-np 4 -c 16384`）供 h5-bench 续跑；host 保持 ON。
- 审计/日志关键数字可复核：`data/audit_report.json`、`models/student-lora-v1/train_info.json`、`DATA_MANIFEST.json`。

## 8. 追加实验：v2 提示对齐（仍然负）

- 诊断：v1 学生用自带 `STUDENT_SYSTEM_PROMPT` 测 HumanEval 仅 **88/164 = 53.66%**（7 条 UNKNOWN），标准 `he_mbpp_chat_v1` prompt 为 68.29%；prompt/格式影响很大，但救不回能力。
- v2 数据：仅 216 条代码（10 dev），去 UNKNOWN 与 reasoning，system 用官方 HumanEval 相同的 `SYSTEM_HUMANEVAL`，user 为函数签名+docstring，assistant 只给代码块；LoRA 3 epochs、60.1s、train_loss 0.0941（明显过拟合模板）、峰值 5.31GB。
- v2 官方 HumanEval：**98/164 = 59.76%**（95% CI [0.521, 0.670]），UNKNOWN 0；**比 base 低 12.80pp，比 v1 低 8.53pp**。
- 结论：只改 prompt/格式、用 216 条模板不够；两次 SFT 都伤害 base 的 HumanEval。下一步必须扩到真实/多样代码数据（2k-5k+）、避免模板过拟合，并考虑 3B/7B 或 full FT；不要再拿同一小批模板反复调。

## 9. 追加：v3 MBPP-train 蒸馏（MBPP +3.8pp，但 HumanEval -15.2pp）

- 数据：只用 MBPP 官方 train split（task_id 1–10、511–974，共 474；test 11–510 严禁进入）。teacher 全部尝试：首轮 391 接受/83 拒绝，重试 83 条再收 13 条 → **最终 404/474 接受（85.2%）**，**70 条拒绝**（AssertionError 64、SyntaxError 4、NameError 1、IndexError 1）；两种 prompt 风格（HumanEval 签名/docstring、MBPP text+tests），共 **808** 条，train 776 / dev 32；污染审计：train/test id 交集 0，8-gram 对 HE/MBPP test 最大 0.0。
- 训练：LoRA r16，776 条 × 3 epochs，224.1s，train_loss 0.1116，峰值 6.6GB；`student-merged-v3`。
- 官方 HumanEval-164：**94/164 = 57.32%**（[49.7,64.6]）；比 base 72.56% 低 15.24pp，比 v1 68.29% 低 10.97pp。
- HumanEval 失败分析：v3 失败 70 题（AssertionError 47、**NameError 18**、ValueError 2、AttributeError 1、TypeError 1、SyntaxError 1）；base 的 NameError 仅 1。v3 13 个样本使用 `List/Dict/Tuple` 注解但**没有 import typing**（base 缺 0、v1 缺 0），输出显著变短（HE 76.5 vs base 159.3 tokens）；根因是 MBPP teacher 解很短（均值 68.2 tokens）、MBPP 协议带 tests 且不需 typing import，3 epochs 学到“短、直接”风格，压掉 base 补 import/完整实现先验。
- 官方 MBPP-500：**301/500 = 60.20%**（[55.8,64.4]）；比 base 56.40% **高 3.80pp**，比 teacher 75.40% 低 15.2pp。
- 解读：v3 在 MBPP 训练分布上确实提升（MBPP 专精），但牺牲了 HumanEval/通用函数级代码；**不是通用代码能力提升，不作为通用 H5-Coder 交付**。base 仍是通用首选；v3 仅作为 MBPP 专精/负迁移证据。
