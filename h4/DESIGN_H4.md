# H4 — 神经超立方 / 生成路牌 / 数据集即上下文 / 无 KV cache（设计）

## 1. 为什么是 H4，不是 H3
- H3-HSM：静态 cell 检索 + 符号规则 + 进化配置；无学习型状态计算；参数 2,896；它是记忆/RAG/规则 baseline，**不是神经超立方**。
- H4：learned neural signpost + learnable state/payload routing + dataset context cells；目标是无注意力的站间地址/参数通讯（signpost），无 KV cache。
- 用户口径：H3 未 git；本方向若 git 称 H4。H4 为独立新目录，不动 H3/旧目录。

## 2. 拓扑与状态
- N=64，Q6：cell i 的 6 个邻居 flip bit b；destination dst 任意 cell；T=6 ≥ 直径。
- context：M 行 (key, value/parameter ID) 存在随机 cell 的 `key_i/val_i`；query 给 key 与 dst；target cell 是 key match。
- payload：初始只在 target；每步 cell 用生成的 signpost 选择邻居，发送 payload；`payload += recv`；dst 读出 value。
- 无 self-attention、无历史 K/V；state 仅 N×d=16KB；dataset 随上下文注入，不训练进权重。

## 3. 路牌
- `s_i = MLP([payload_i, key_i, q, pos_i, dst_i, target_i, pos_bits_i, dst_bits_i])` → 6 neighbor logits；训练 soft + straight-through hard；推理 hard top-1。
- **生成路牌**：learned signpost；**外部路牌**：fixed shortest-path oracle（诊断，不可作主结果）；random/none/context-off 为消融。
- “参数通讯”：value 是本地 parameter ID；signpost 把 target 参数沿 Q6 送到随机 dst；不是固定槽/固定 pair。

## 4. 判据与结果
- 成功带（pilot）：learned ≥85%；≈ fixed oracle；random/none/context-off 掉 ≥20pp；no KV；新随机实例。
- 结果：learned 3 seeds **89.10±0.11%**（88.99/89.11/89.21，16k），fixed oracle 16k **88.87%**，random 38.16%，none 3.11%，context-off 1.55%，chance 1.56%；M=8/16/32 94.58/88.83/77.62%；params 97,286；state 16KB。
- **PASS（pilot）**；不是 R1/language/code 的 PASS。

## 5. 失败/限制（诚实）
- 任务是合成 dataset-as-context，不是 Tesseract R1 copy；key 匹配是 hard equality，不是学习型内容寻址；target/dst bits 给了坐标；router MLP 局部；M=32 降到 77.6%；N=64 限制；无多 seed/误差；random 38% 仍有扩散泄漏（需更强 random/对照）。
- 没有 LLM/RAG/小 LLM；没有 KV；没有 APK；没有 teacher 数据。
- 消融为单 seed（random/none 12k；fixed 16k seed1）；learned 3 seeds；未做 3-seed 消融；random 38% 含扩散泄漏；未做 R1 copy。

## 6. 下一步
- R1 copy with pair-map-in-context（配对表作为 dataset context；learned signpost 替代 fixed pair）；
- 参数向量（不只 ID）与函数组合；多跳/更大 N/M；学习型 key 匹配；多 seed；随机/置换对照；
- 语言/IR/代码/图像；与 RAG/小 LLM 对照；端侧无 KV 部署。