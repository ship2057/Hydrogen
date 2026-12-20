# H5 v2 五问审计（2026-12-20）

> 结论：H5-S v2 的 3-seed 数据是真实的，但它的评测是**同生成器、新随机种子、按长度留出**的合成评测，不是独立标注基准；H5-S v2 的连接是**任务寻址的一维 ring**，不是超立方；59/59 是**构建者自测**，不是独立盲测；截图里的失败是真实的域外失败。**当前 H5-Chat v2 只能作为窄任务研究预览，不能当作通用聊天助手。**

## 0. 截图里的五次失败（先承认）

| 输入 | H5-R 路由 | 实际发生 | 应有行为 |
|---|---|---|---|
| `strrrrrrrrrrrrr有几个m` | `count_char|trrrrrrrrrrrr|m`（丢了开头 s） | `validCountRoute` 因 text 不是 prompt 子串而拒绝 → H5-S not run → state=chat → H5-O 安全提示 | 应数 m=0；H5-S 没跑是因为**路由闸门**，不是 H5-S 自身弃答 |
| `1+13有几个数字` | `count_char|1+|1` | 闸门通过；H5-S 数 `1+` 里的字符 `1`=1；H5-O 输出「1个“11里，数字 1 有 1 个。」 | 应数**数字字符**=3；H5-S/H5-R 根本没有数字计数任务 |
| `stobrrrrrrr有几个r` | `count_char|stobrrrrrrrobrr|r`（过拷贝） | 闸门拒绝 → state=chat；H5-O 仍输出「的值为 12。」 | 应数 r；H5-O 在 chat 状态产生了无状态依据的答案式句子 |
| `展示你的能力` | `register|init=0…|program=[0,0,0]` | 闸门拒绝 → state=chat；H5-O 输出「快走或慢跑…」 | 域外聊天应明确弃答，不应乱答 |
| `编写GO语言微服务` | `register|…` | 闸门拒绝 → state=chat；H5-O 输出「里，字母�你！」 | 域外应弃答；不是通用聊天/代码能力 |

原因拆开说：
- `H5-S: not run` 来自 `MainActivity.runPipeline()` 的 `pr.onDomain` 闸门（`validCountRoute` / `looksArithmetic`），不是 H5-S 的拒绝。闸门拒绝后走 `state=chat`。
- `H5-O` 在 `state=chat` 时不再只格式化 `[STATE]`，而是在用它的 636 对短句聊天库生成；这是与「H5-O 只格式化」原则的冲突点。当前输出守卫只检查空/重复循环，不检查「答非所问」，所以 `的值为 12。`、`快走或慢跑…`、`里，字母�你！` 都能漏出。
- 这些输入都不在 59 项自测里；它们也说明 H5-R 的路由在重复字符、数字计数、代码/通用中文上不可靠。

## 1. 消融 8–17% 的具体测法

代码：`h5s_v2_core.py` `_step()`（315–328）、`forward_char/reg/ir`（338–427）；`eval_h5s_v2.py`（78–109、123–130）。

| 名称 | 实际操作 | 含义 |
|---|---|---|
| `state_zero` | 不跑递推，直接把零状态送 readout head | 常值输出基线；char 17.38% 是 head 在零状态上预测 count=0 的占比（随机字符串 target 不出现的比例） |
| `init_zero` | 不写 `start_vec`/寄存器初始值 embedding，再正常递推 | char 8.20%；reg all-8 0.15%；IR 无初始值，所以不变 |
| `answer_zero` | 递推照常，**只在 readout 前把 h 置零** | 与 `state_zero` 一样是常值 head 基线；char 17.38%、reg 0、IR 17.53% |
| `input_zero` | 每步 `u=0`；char 同时不写 tape | 输入通道消融；char 11.18%、reg 0、IR 5.27% |
| `no_neighbor` | `_step` 中 `msg=0`，**不是打乱邻居** | 自状态+输入仍在；char 17.53%、reg K16 99.93%、IR K16 74.46%（seed1） |
| `tape_zero` | char 的 tape 写入置零 | count 仍是 100%：count 由 33 个 counter 单元完成，tape 是并行写出的字符状态，**不参与计数**；不是「字符直接写 tape 所以不泄露」 |

回答「17% 从哪里泄漏」：**没有答案标签泄漏**。17% 是常值预测 0 的多数类正确率（char 评测里约 17% 样本的 target 计数为 0），`state_zero` 与 `answer_zero` 完全相等也证明它是 bias/常值基线。`no_neighbor` 不是 shuffle；没有做 neighbor-shuffle 实验。差异 82–92pp 是模型学到的 **ring 邻居消息通路** 的贡献；`no_neighbor` 下仍有直接输入 `u`、自状态和共享 cell 嵌入，所以不是 0。register 中每个寄存器 unit 直接收到指令和 target flag，因此 no_neighbor 仍 99.93%；IR 的邻居贡献约 12.5pp。

> 之前的「8–17%」只是 char 的消融，不适用于 register/IR；这是摘要口径问题，应改成「char 降为常值基线 8–17%；reg 归零；IR 降为约 17% 常值/69.7–74.5% no-neighbor」。

## 2. 评测集与训练集的分界线

- **同生成器、按种子和长度分，不是按模板/来源分**：train `sample_char/reg/ir` 与 eval 用同一个生成函数；train seeds 20261219/20/21；eval seed 20261220（各 split 用 offset 101/102/200/300/400/500/600 等不同 RNG 流）。H5-S **没有** H5-R 那样的 train/eval 碰撞审计；没有独立标注。
- **char 100% 的评测字符串来自 `sample_char` 的四种模式**：balanced-count 40%、随机字符「natural」25%、低字母表 15%、block/repeat 20%。这里的「natural」是随机 ASCII 字符，不是英文自然语料；因此 100% 是**同分布合成泛化**，不是真实文本计数基准。
- **长度 21–32 是留出长度**（训练到 20），但仍是同一生成器；99.90% 是长度外推，不是新任务/新来源。
- **curated 27 条**（strawberry/mississippi/abracadabra/hello world 等）是人工挑选的展示集，不是独立盲测；它们全对只说明 27 条上可以，不改变主评测的合成性质。
- 结论：H5-S 的「char 100%」应表述为「同生成器、新 RNG、长度 4–20 的合成字符计数 2048 条全对」；不能当作独立自然文本的 100%。

## 3. 128 cell 的连接是什么

**不是超立方，也不是全连接；是实现为一维 ring 的任务寻址子图。**

- `H5S2.__init__`（245–285）：每个 task region 只连 `prev/next`，`_step`（318）用 `0.5*(prev+next)` 的均值；没有 128 节点的 hypercube 边表，没有全连接，没有 attention。
- 128 是分配 buffer；实际活动：char = 32 tape + 33 counter（计数只走 33 counter ring；tape 与 counter ring 隔离），reg = 8，IR = 4；其余 scratch 静默。
- 没有「超立方连接 vs 随机连接」消融；也没有邻居 shuffle。只做了 `no_neighbor`（把消息置零）。
- 因此「超立方」在当前 H5-S v2 中是**概念叙事/历史谱系**，不是实现事实；文档应改为「任务寻址局部 ring state core」。如果要主张超立方，必须实现真正的图并补 hypercube vs ring vs random 的同预算消融。

## 4. IR K16 失败是系统性还是随机

用 seed1 在 K16 上另抽 4096 条（同 `sample_ir` 分布；top=85.52%，与报告 86.33% 的 n=1024 一致；误差 593 条）做失败切片：

| 条件 | top 错误率 |
|---|---|
| 最后一步是 push | **0/1281 = 0.0%** |
| 最后一步 add / sub / xor | 28.7% / 24.9% / 24.7% |
| 最后一步 swap / pop / dup | 19.7% / 19.1% / 14.0% |
| 最终栈深 1 / 2 / 3 / 4 | 26.4% / 11.8% / 9.3% / 4.1% |
| 最大栈深 4 / 3 / 2 | 20.8% / 12.1% / 2.1% |
| 真值 top=0 vs 1–15 | 5.6% vs 约 11–21%（不集中于某个位宽/值） |
| **all4 全栈精确** | **49.6%**（top 85.5%） |

- 失败**不是均匀随机**：集中在「深层执行后又被 pop/二元运算压到浅栈、最终 top 需要保持/搬移」的样本；最终只是 push 的样本 0 错误。值是 4-bit 还是 16 值没有集中；不是某个 opcode 固定坏掉。
- 3 seeds K16 top：86.33 / 80.37 / 79.98（mean 82.23±3.56）；seed1 最好，seed2/3 没有「有救」。2.048M IR 轨迹/seed 已经很大，加上错误按栈深集中，**当前证据更像 4-cell 反复制/搬移的容量与机制瓶颈**，不是单纯种子/数据量运气。
- 但不能说「堆数据没用」：没有做 IR-only 4× 数据、full-stack 监督、d=256/显式栈转移的对照。下一步应做 IR-only data-scaling + top/all4 双指标 + 栈深分层；若 all4 不随数据上升，就是结构瓶颈。
- 还要注意报告里的 86.33% 是 **top-of-stack**；all4 只有约 49.6%，不能把 top 当「IR 会执行」。

## 5. 59/59 是谁设计的

- 由 **h5-apk-v2（APK 构建者）** 设计，`android_v2/scripts/v2_cases.json` 固定 16 个 pipeline 用例 + selfcheck + UI/parity/消融；lead 审阅并接受。**没有外部独立评测者**。
- 用例全部是作者在演示前/演示中选的：strawberry、mississippi、几句算术/寄存器、6 句 in-bank chat（你好/累/难过/自我介绍/笑话/How are you）、H5-S/H5-R/state_drop 消融、UI 输入和 7 项自检。没有 `strrr…`、`1+13有几个数字`、`stobrrrrrrr`、`展示你的能力`、`编写GO语言微服务` 这类陷阱；也没有由未看过系统输出的人独立构造、在演示前冻结的盲测集。
- 其中 7 项是模型自检，17 项是 host parity/消融/UI；59 项是 smoke + parity + ablation，不是 59 个独立 QA 样本。聊天 6/6 是 **in-bank 6/6**，不是开放聊天 6/6。
- H5-R 的 9 个 held-out split（unseen words/paraphrase/novel/distractor）同样是同生成器的合成 split；H5-S 的 curated 27 是作者选的。当前没有独立 human/source held-out。

## 6. 修正后的宣称与建议

**可保留的结论**：H5-S 在合成 count/register/IR 任务上，3 seeds 一致；state/answer/input/route 消融是因果的；H5-O 在 state 条件下能格式化；APK 离线、零权限、无 LLM 回退；H5-M 只在 host。

**必须撤回/降级**：
1. 不把 H5-Chat v2 叫通用聊天；APK 的 free-chat 域名外会乱答，H5-O 在 `state=chat` 下已不是纯 formatter。
2. 不把 H5-S 的 100% 叫独立基准；它是同生成器合成评测。
3. 不把 H5-S 叫超立方实现；它是任务寻址 1D ring，且缺 hypercube/random 对照。
4. 不把 59/59 叫泛化证据；它是构建者自测。
5. 不把 IR K16 86.33% 叫 IR 完全正确；all4 约 49.6%。

**建议的最小修复顺序**：
- APK：域外/闸门拒绝时 H5-S 和 H5-O 都应走 abstain；禁止 `state=chat` 时 H5-O 自由生成；若要保留聊天，只允许本地白名单、永不编造答案。
- H5-R：补数字计数与 IR route；对重复字符/过拷贝做约束；不要用 `looksArithmetic` 这类与 H5-O 无关的宽松线索掩盖路由错误。
- 评测：冻结一份独立陷阱集（先写、后跑、不参与调参），至少包含重复字符、数字字符、代码/通用问答、长文本、未加引号词；报告它，而不是只报 59/59。
- H5-S：实现真正拓扑再叫超立方；做 hypercube/ring/random 同预算消融；IR 做 top/all4 分层 + 数据 scaling；补 train/eval 碰撞审计。

