# Hydrogen H6 — 超立方主链规范（v0.1）

## 0. 原则
- **超立方是核心，LLM/Transformer 不是主链。** H6 可以保留 LLM，但只允许出现在 H6-R（路由/翻译）与离线教师；绝不允许 LLM 生成最终答案、绝不作为 fallback、绝不进入 H6-S 的状态计算。
- H6-S：真超立方状态核（无 attention、无 KV、无全连接）；H6-M：BM25/AST；H6-O：确定性模板/语法渲染；H6-R：允许 LLM/小 Transformer 路由（只输出任务/参数/IR，不输出答案）。
- 代码能力限定为：代码执行、程序状态、等价性、错误定位、修复验证；不做自由代码生成。
- 诚实弃答：无法验证/未知 = 弃答；不编造。

## 1. 层
| 层 | H6 组件 | 输入→输出 | 明确不是 |
|---|---|---|---|
| H6-S | 真超立方状态核 Q_d | 结构化任务/IR/代码状态 → 状态/答案 | 语言模型、attention、KV、答案生成 LLM |
| H6-R | 路由/翻译（可复用 H5-R；LLM 仅路由） | prompt/AST/符号 → task/IR | 答案生成器、RAG answer |
| H6-M | BM25 + AST | 代码/文档 → 候选/证据 | 答案；可复用 H5-M |
| H6-O | 确定性 formatter | 已验证状态 → 文本/代码片段 | LLM 解码器；H5-O LLM 不进入 H6 主链 |

## 2. H6-S 真超立方
- Q_d：N=2^d cells；每个 cell 的邻居是地址按位异或 2^k（k=0..d-1），每个 cell 恰好 d 个邻居；不是 ring，不是全连接。
- v0.1：N=128（Q7）或 256（Q8），cell state D=128，hid=256；更新只使用 self + d 邻居均值 + 输入 + cell 类型；无 attention/KV。
- 任务 cell 用地址子集/子立方体；保留 H5-S 的 count/register/IR verifier 与数据，先在 register/IR/count 上验证拓扑，再扩代码执行。
- 必须做同预算消融：O7 hypercube vs H5-S ring vs random graph；3 seeds；报告真实拓扑/邻居/直径/激活 cell。
- 真超立方必须代码里可验证：邻接表、每 cell 邻居数 d、直径 d、无 ring 边；测试落盘。

## 3. 代码能力路线
1. H6-S 先执行：算术/寄存器/栈/IR；2. Python 子集 AST：表达式→语句→循环→函数→栈/堆/异常；输入程序+输入值→状态/返回值/错误步；3. 错误定位与修复验证：候选编辑→H6-S 执行→测试验证；4. 35B 教师只离线生成程序/测试/轨迹，H6 不加载教师权重。

## 4. 评测
- 结构/状态：逐步状态 exactness、最终答案、OOD 深度/长度、3 seeds、消融。
- 代码执行：CRUXEval / 代码执行基准；不把 HumanEval 代码生成当 H6 目标；如需报告，只能标为“不适用/对照”。
- 全链 abstain/验证：误答率、覆盖率、弃答率。

## 5. 归档
- H5-Code LLM 分支已封存到 `H5/archive/H5-Code-LLM/`；不删除。
- H5-S 可复用；H5-R 仅作为 H6-R 路由基线；H5-M 可复用；H5-O LLM formatter 不进 H6 主链。
- 当前 H5 APK/EXE 保持原状；H6 完成后另建，不回退 LLM。
