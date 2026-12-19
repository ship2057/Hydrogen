# Hydrogen H4 — Neural Hypercube + Generated Signpost + Dataset-as-Context + No KV Cache (pilot)

> 新目录 `/ship-ai/Hydrogen/h4/`；不与 H1/H2/H2-hotfixed/H2-hotfixed3/H3 混用或覆盖。H3 的 HSM 是静态检索/规则 baseline，**不是神经超立方**；H4 才是 learnable state + generated signpost 的神经超立方 pilot。
> **判定：pilot PASS（本任务/本规模），不是语言/代码/通用智能的 PASS。** 生成路牌（learned signpost）达到 88.6–89.1%，与外部固定路牌 oracle（88.6%）持平；random 38.2%、none 3.1%、context-off 1.55%（chance 1.56%）→ 路牌与数据集上下文消融成立；无 attention/KV；97,286 参数；state 16 KB。

## 0. 一句话
**H4 把‘泄漏测试里的固定配对路牌’变成了由神经超立方每个 cell 每步自己生成的 neighbor signpost；把数据集行存进 context cells（key→parameter/value），不再靠 RAG/LLM/KV cache；在 N=64 Q6、T=6、M=16、K=V=64 的 dataset-as-context 参数召回任务上，learned 89.11% vs 外部 oracle 路牌 88.6%，random 38.16%、no routing 3.11%、no context 1.55%，chance 1.56%。**

## 1. 任务（dataset as context / parameter communication）
- 每个样本：64 个 Q6 超立方 cell；随机选 M 个 cell 放入 dataset 行 `(key, value/parameter ID)`（M=8/16/32；K=V=64）；query 给一个 key 和一个**随机目的 cell dst**；目标 cell 持有对应 value，需要通过 T=6 步局部路由，把参数/值送到 dst；dst 读出 value。
- 数据每步在线随机生成；测试是新的随机 dataset/keys/values/dst（held-out random instances），模型不记忆固定数据集；不是 teacher 文本数据，不涉及 code/IR/memory 污染。
- 数据集就是上下文：没有 RAG、没有 LLM、没有 KV cache、没有权重中的 key/value 表；context cells 即 dataset。

## 2. 神经超立方 + 生成路牌
- State：`payload_i`（每个 cell 的 d=64 维状态）+ `key_i/value_i` context + 位置/目的地址；初始 payload 只在匹配 query key 的 target cell。
- 每步每个 cell 生成 signpost：`s_i = MLP([payload_i, key_i, q, pos_i, dst_i, target_i, posbits_i, dstbits_i])` → Q6 的 6 个邻居 logits（直通 hard top-1；训练 soft + straight-through）；cell 把 payload 沿 signpost 选中的邻居发送；`payload_i ← payload_i + recv_i`；T=6 步后读 dst 的 payload 做 value 分类。
- `learned`：路牌由神经网络生成；`fixed`：外部最短路径 oracle 路牌（**只作诊断/泄漏对照，不是主结果**）；`random`：随机邻居；`none`：不路由；`context-off`：清空 key/value context。
- **无 KV cache**：没有 self-attention/KV/history；状态只是 N×d=16,384 B；每 query 重新 T 步；参数 97,286。

## 3. 结果（GPU R9700；seed 20261219；batch 256；lr 3e-3；Adam）
| 模式 | 训练步 | eval acc (M=16) | 说明 |
|---|---|---|---|
| **learned signpost** | 16,000 | **89.10% ± 0.11pp**（3 seeds: 88.99/89.11/89.21；40×256；seed1 probe 88.83%） | 生成路牌；主结果 |
| fixed oracle signpost | 12,000 / 16,000 | 88.61% / **88.87%**（seed1） | 外部固定路牌诊断；非主结果；与 learned 同预算近似相等 |
| random signpost | 12,000 | **38.16%** | 路牌消融（扩散仍传播一部分，但掉 50.9pp） |
| no routing | 12,000 | **3.11%** | 无路牌；≈chance |
| context-off | learned 16k ckpt | **1.55%** | 数据集上下文消融；=chance 1.56% |
| chance | — | 1.56% | 1/64 |

**M scaling（learned 16k，probe；检测集 M=8/16/32）**：94.58% / 88.83% / 77.62% → 数据集上下文可扩展，但 M=32 已明显下降（N=64 时一半 cell 是 row）。

**判定**：pilot 过 gates：① learned 3-seed **89.10±0.11%** ≥85%；② learned ≈ external oracle（16k: 89.10 vs 88.87；生成路牌替代外部路牌）；③ random/none/context-off 明显掉（50.9pp / 86pp / 87.6pp）；④ 无 KV；⑤ 新随机 dataset 上泛化；⑥ 参数 97k。**不宣称**：R1 copy/语言/IR/代码/图像；M>32/大 N；学习型 key 匹配（当前 query key 匹配是 hard equality，路由/读出/状态是神经的）；长程多跳；真机/APK。

## 4. 与 Tesseract 负结果的关系（为什么之前的 fixed_pair 是唯一像成功的）
- `tesseract_w` W1 fixed_pair 0.9999、`tesseract_n1` fixed(C=1) 0.9256 都是**外部配对/固定路牌**；shuffled/no_pair 1–15% 是因为**没有可生成的地址**；`N1 candidate_hit 0.81–0.84 vs top1 0.03` 更直接说明 value 在候选里，缺的是地址选中。
- 本 pilot 的 **fixed oracle** 就是那个外部路牌（88.6%）；**learned signpost** 由 cell 自己生成后达到 89.1%——证明“只要有东西生成路牌，参数/内容就能沿站间传递”，且不靠固定配对泄漏。
- 元胞自动机不可做站点交互（见 `tai/tesseract_short_paper_zh` / tri-state-ca 负结果）：H4 **不靠局部 CA 规则**，而是显式学一个每 cell 每步的 neighbor signpost（地址/参数路由）；与 CA 结论不冲突。
- 没有复刻 R1 copy 任务；H4 先做 **dataset-as-context + 参数通讯**（更直接对应“数据集存成上下文”）；R1/copy 在 context map 下的版本列为下一步。

## 5. 数据污染审计（用户提示：LLM 拒绝生成，理由“无权访问设备文件”）
- 对 `h3/data` 的 teacher/raw/lead/cells 全扫：**没有** `无权访问设备文件` 精确串；**没有** code/IR/memory 中的设备/文件权限拒绝。
- 仅有 **19 条 identity boundary** 的“能否读文件/访问设备”类 prompt（teacher 18 train+1 test；val 0），以及 lead identity 1 条含“不能访问你的设备文件”；它们是**有意边界数据**，非 code/IR/memory 污染；`无权限` 2 条、`无法访问设备` 2 条，也都在 identity boundary。
- 另有 **12 条 IR** 文件访问类 prompt（`hf2-ir-0187/0190/...`、`hf3-ir-...`），其 teacher IR 是 `intent=boundary`（“告知无法访问/读取文件”）；这是**正确的边界路由标签**，不是 code/memory 中的拒绝泄漏。
- 若你看到的拒绝来自 **H3-Lite/旧模型生成**：`设备文件` 仅出现在 lf-id-zh-00018；H3 的 RAG 评测上下文确实检索到该 identity boundary 行（`results/llm/rag_eval_prompts_mid/identity_eval_rag.jsonl`），所以**非 identity 请求若被 RAG 注入该行，可能复述“不能访问设备文件”**——这是 RAG 上下文跨任务泄漏，不是 code/IR/memory 训练集污染。请给出 prompt/样本 id 以定位；H4 无 RAG/teacher，不受影响。
- **H4 全部使用在线合成 dataset**（key/value/dst 随机），不使用 teacher 文本、不使用 H3 cells，故不受该污染影响；`h4/data_audit.md` 记录扫描结果。

## 6. 复现
```bash
cd /ship-ai/Hydrogen/h4
/ship-ai/rongqing/shared/pyenv-vllm/bin/python h4_signpost.py --modes fixed,learned,random,none --steps 12000 --batch 256 --lr 0.003 --eval_batches 20 --out results/main_m16_t6_v2.json
/ship-ai/rongqing/shared/pyenv-vllm/bin/python h4_signpost.py --modes learned --steps 16000 --batch 256 --lr 0.003 --eval_batches 40 --out results/main_learned16k.json
/ship-ai/rongqing/shared/pyenv-vllm/bin/python h4_probe.py --ckpt results/model_learned.pt --out results/probe_m8_16_32.json
```

## 7. H4-v2（本次“变得完美”增量）

- 详见 [H4_V2.md](H4_V2.md) 记录多 seed 学习型内容寻址、R1 式 pairing-map-in-context、规模/消融。
- **learned match（去掉硬相等 key）**：3 seeds **89.23% ± 0.11pp**（89.19/89.15/89.36）；hard 88.49%；random match 3.96%；context-off 1.37%；M=8/16/32 **94.80/89.48/79.24%**。
- **R1-style pair-map-in-context**：N=64/M=16/T=6，3 seeds **99.96% ± 0.06pp**；context-off 1.54%；match-random 8.69%；route-random 37.81%；route-none 1.31%（chance 1.56%）；**无 fixed pair、无 hidden map、无 KV**。
- **规模**：N=128/M=32/T=7 → **78.70%**（params 105,863；state 32KB）；probe M=16/32/64 = 89.21/79.46/62.85% → M 越大越难，规模不是免费的。
- 结论：生成路牌 + 数据集上下文可以让 R1 式配对表在 context 中达到 ~100%，但 **pair-map 的 map 是显式 context，不是 Tesseract hidden pair**；M=64/语言/代码仍未解决。

## 8. Transformer 对比 / 稳定性 / 实际性能 / APK（本机 CPU + Android）

- 算力机 192.168.2.198 当前离线（No route）；Transformer 基线、host latency、APK 均在本地 i5-10210U / MX250（CPU-only；MX250 的 sm_61 不被本机 torch 支持）完成。详见 [COMPARE.md](COMPARE.md)。
- **Transformer-R**（2 层行 cross-attention，d=64，4 heads，ffn=128，80,320 params；KV cache 16,384 B @M=16；6000 步，3 seeds）：pair-map **100.00% ± 0.00**；KV duplicate **89.22% ± 0.58**；KV unique **100.00% ± 0.00**。
- **H4-v2**：pair-map **99.96% ± 0.06**；KV duplicate **89.23% ± 0.11**；KV unique **99.5%**（demo）；M=32/64 79.2%/62.9%。
- **结论：H4 没有超过 Transformer**。pair-map 打平，unique KV 略低，duplicate KV 均值相同（Transformer 方差更大）；Transformer 参数更少（80,320 vs 97,286），host batch=1 快 ~4.2×（0.93 ms vs 3.94–4.40 ms）。H4 的“无 KV”在 M=16 时 state 与 Transformer KV 同为 16 KB；M≥32 才有 state 优势，但 H4 精度已下降。
- **H4 仍成立的事**：生成路牌/数据集上下文/无 attention/KV 的机制真实；random route 37.81%、route-none 1.31%、match-random 8.69%、context-off 1.54% 说明控制成立；3 seeds 稳定（std 0.06/0.11pp）；APK 可运行。
- **APK**：`android/dist/hydrogen-h4-debug.apk`（817 KB；sha256 **94333e14759dd60c23b7c50665cc6ffc29ac848ba545185b7479d5ef76eea37c**；`org.hydrogen.h4` / `1.0-h4`；零权限、无 INTERNET；纯 Java 推理；97,286 params；16 KB state；无 KV）。Android-34 离线模拟器：pair-map **50/50**（62.3 ms/局）、unique-key KV **50/50**（70.5 ms/局）；截图 `android/evidence_pairmap50.png`、`android/evidence_kv50.png`。
- **提醒**：当前结果**不足以**支撑“H4 优于 Transformer”的 NMI 投稿主张；NMI cover letter 应改写为机制/负结果探索，或等 scale/延迟改进后再投。APK 是 H4 demo，不含 Transformer 对照。

## 9. 文件
- v1 pilot：`h4_signpost.py`、`h4_probe.py`、`results/main_*.json`、`results/model_learned.pt`/`model_fixed.pt`。
- v2：`h4_match.py`（learned match）、`h4_pairmap.py`（R1-style map-in-context）、`h4_probe2.py`、`h4_pairmap_probe.py`、`results/match_*.json`、`results/pairmap_*.json`、`results/probe2_*.json`、`results/probe_pairmap.json`、`verify_h4_v2.json`。
- 文档：`H4_V2.md`、`data_audit.md`、`DESIGN_H4.md`、`README.md`。