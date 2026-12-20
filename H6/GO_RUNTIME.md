# H6 Go 运行时评估与决定（2026-12-20）

## 结论
**PyTorch 只做离线训练；Go 做运行时/状态总线/边缘推理。不是二选一，是分层。**

| 问题 | 结论 |
|---|---|
| 训练（H6-S 权重） | 继续 PyTorch（autograd/GPU）；不要现在用 Go 重写训练 |
| 运行时（IR/状态总线/H6-S 推理） | Go 更合适：静态二进制、低内存、无 GIL、goroutines/channels、显式状态帧、无 KV |
| Win7 边缘 | Go 1.20 是最后支持 Win7 的 Go；本原型用 Go 1.22 Linux，Win7 构建/验证另做 |
| H6-R（可 LLM 路由） | 只路由；Go 侧通过受限接口/独立进程接入，不能答案生成/fallback |
| 无 KV 增长 | Go 运行时状态显式；模块 actor 间只传 StateFrame；没有 attention/KV |

## 为什么 Go 的并发适合 H6
- H6 是多个状态模块/子立方协作，不是单个全局 attention；模块 actor + 有界 channel 是自然映射。
- 每个模块拥有自己的 cell 状态；共享只通过显式 StateFrame；避免全局锁/全局 KV。
- 状态总线是有界 FIFO；队列满拒绝；帧 checksum；可顺序复现。
- Go 二进制可做端侧静态部署；不依赖 Python/JVM/PyTorch；H5Win 已有 Go 1.20 启动器经验。

## 本原型已实现（H6/go）
- `ir/`：H6-IR v0.1 严格校验 + 参考 VM + StateFrame checksum；
- `bus/`：channel 状态总线；FIFO/容量/篡改/并发生产者；
- `h6s/`：真 Q7 128-cell 拓扑（度 7、直径 7、XOR 邻接）；
- `cmd/h6demo`：producer → bus → consumer，output=41。
- 测试：`go test ./...` 全过；Python H6-IR 19 个 + Go 10 个测试。

## 还没做（下一步）
1. **H6-S 训练权重 → Go**：导出 Q7 权重/状态，Go 实现 H6-S cell update；同输入对 PyTorch 做数值 parity。
2. **真实 H6-S 状态传输**：两个 Go H6-S actor 通过 StateFrame 传 cell 状态，不是 IR 数值 demo。
3. **H6-R/H6-O**：H6-R 只产出通过校验的 IR；H6-O 只读状态输出补丁/答案；先代码修复/验证。
4. **Win7 构建**：Go 1.20 + 静态二进制；不用 PyTorch/Python/JVM；单独验证。
5. **H6-S 执行 IR**：把 H6-IR 作为 H6-S 训练目标/执行器；现在 IR VM 是参考语义，不是 H6-S 神经网络。

## 风险
- Go 没有 autograd/GPU；训练仍 PyTorch，H6-S 权重需要导出/量化；数值一致性要测。
- H6-R 若需小 LLM，Go 侧推理需 CGO/独立进程；不能让它变成答案主链。
- H6-S 目前只训练 count/register/IR 微基准；离代码修复任务还有距离。
- Go 原型是架构/并发验证，不是“H6 新范式已完成”。

## H6-S Go parity 已通过（第一步）
- Export: `H6/s/export_h6s_go.py` → `H6/go/h6s/model_reg.json`（9.0MB，来自 `h6s_snake_none_seed20261219.pt`，config: Q7, snake33, counter_pos none）。
- Go纯推理：`H6/go/h6s/reg.go` 的 `RegModel`，无 torch/Python；`H6/go/h6s/reg_test.go` 对比 PyTorch logits。
- 4 cases（len 15/15/14/2）：Go vs PyTorch max abs logit diff = 4.0e-6 / 5.0e-6 / 6.0e-6 / 4.5e-6；argmax 全部一致；`go test ./h6s -run TestRegParity -v` PASS。
- 结论：H6-S reg 路径已完成纯 Go 数值 parity；下一步是真实 H6-S actor 状态导出/传输。

## H6-S 真实状态传输（第二步）已通过
- `ForwardRegState` 返回 H6-S reg 的 8×128 cell 状态；Go vs PyTorch 状态最大差 **2.232e-6**。
- `h6s-state/0.1` StateFrame：`kind=h6s.state, n=8, dim=128, region=register, program_id, cells`；checksum 校验；bus channel 传输。
- 两个 Go actor（producer/consumer goroutine）经 StateBus 传输 8×128 状态；consumer 导入后逐元素一致；队列清空。checksum `2f47ae2f6bab78df0631d80097b2a845ce36c83cfd5fe382d6a72527a433d039`。
- 这不是传一个整数：传的是 H6-S 的真实内部 cell 状态；仍无 attention/KV/LLM。
- 限制：只覆盖 reg 任务活跃区（8 cell）；不是 128 全 cell；H6-S 仍未用 IR 执行；下一步做 H6-S IR 执行/多模块连续状态。

## H6-S 执行最小 H6-IR 子集（第三步）已通过
- 新增 `H6/go/h6s/ir_bridge.go`：`ExecuteRegIR(program, inputs)` 把受约束的 H6-IR reg 子集 lower 到 H6-S native reg task（set/add/xor/sub + immediate），由 Go H6-S 前向执行。
- 支持：`const`、常量 `copy`、`dst=dst op const` 的 `add/sub/xor`、`halt`；寄存器 r0..r7，值 0..15；输入必须 r0..r7。
- 语义保护：只接受中间值均在 0..15 的 H6-IR 程序，H6-S 的 mod-16 native 语义才与 H6-IR 一致；溢出/非子集 op（如 load）直接拒绝，不猜。
- 实测最小程序：`const r1=3; add r0 r0 r1; xor r2 r2 r1; sub r3 r3 r1; copy r4 r1; halt r0`，init r0=2,r2=1,r3=5；H6-S 预测 5，参考 5，match；regs [5,3,2,2,3,0,0,0]；native_ops=5。
- 限制：不是完整 H6-IR；无分支/栈/堆/load/store/send/recv/循环；H6-S 仍是训练得到的 reg 执行器，不是通用解释器。

## 最小端到端闭环（H6-R → H6-IR → H6-S → H6-O）
- H6-R 符号路由基线：`H6/go/router/reg_router.go`；只把结构化请求 `{kind:reg_exec, inputs, instructions}` 编译成通过校验的 H6-IR；不输出答案。
- H6-O 确定性解码：`H6/go/output/reg_decoder.go`；只从 H6-S 结果解码 JSON；verifier mismatch → abstain；不自由生成。
- H6-S 继续状态：`ForwardRegStateFrom` 从 producer 传来的 8×128 状态继续执行；4 cases 续跑 logits 差 ≤4.25e-6、state 差 ≤4.23e-6，argmax 全一致（PyTorch 对照）。
- e2e：`H6/go/e2e/e2e_test.go`；`go test ./e2e -run TestMinimalEndToEnd -v` → `{answer:5,status:ok,verified:true,registers:[5,3,2,2,3,0,0,0]}`。
- 这是最小 IR 子集的闭环，不是通用代码修复；H6-R 还是符号/结构化基线，不是 LLM；H6-S 还只执行受限 reg 子集。

## H6-IR 循环 + H6-S 执行（静态特化）已通过
- `H6/go/h6s/ir_loop_bridge.go`：`ExecuteRegIRLoop(program, inputs)` 由 H6-R 做常量控制流特化/展开（H6-IR jmp/jz/lt/eq 等），H6-S 执行数据 op；H6-IR 控制布尔量不进入 H6-S 数据寄存器。
- 循环程序：sum 0..n-1（`const r1=0,r2=0,r3=1; lt r4 r1 r0; jz; add r2 r2 r1; add r1 r1 r3; jmp; halt r2`）。
- H6-S 结果 vs H6-IR 参考：n=0/1/3/5 → 0/0/3/10，全部 match；n=5 时 regs=[5,5,10,1,...]，native_ops=13。
- 语义保护：H6-IR 中间/最终数据值超出 0..15 时拒绝（如 n=7 的 sum=21），不让 mod-16 H6-S 冒充 H6-IR 结果。
- 限制：控制流必须是 H6-R 可静态求值的；动态条件分支尚未训练/执行；H6-S 仍是 reg 数据执行器，不是通用解释器。

## 小代码源语言 → H6-IR → H6-S → H6-O 已打通
- `H6/go/router/code_router.go`：H6-R 符号编译器，支持极小寄存器语言：`rN = INT`、`rN += rM`、一个 `for rI in 0..rN:`、`return rN`；输出通过校验的 H6-IR。**只编译/路由，不算答案**。
- 示例：`r2=0; for r1 in 0..r0: r2 += r1; return r2`，输入 r0=5 → H6-IR → H6-S 静态特化循环 → H6-O：`{answer:10, registers:[5,5,10,0,0,0,0,1], status:ok, verified:true}`。
- 不支持：动态分支、多个循环、赋值 inside loop、`while`、自由 Python；这些不是靠猜，直接报错。
- H6-R 仍是确定性小语言编译器，不是自然语言/通用 Python 编译器，也不是 LLM；H6-S 只执行 reg 数据子集（0..15）。

## H6-R 小语言扩展到多循环/复合赋值
- `CompileTinyCode` 现在支持顺序多个 `for rI in 0..rN:`、`+=/-= /^=`，每个循环独立退出目标；仍只路由/编译，不算答案。
- TestTinyCodeTwoLoops：`r2+=r1` 与 `r3+=r4` 两个 n=5 循环 → H6-S 输出 r2=10、r3=10，H6-IR 参考一致；native_ops=26。
- 仍不支持动态分支、嵌套循环、free-form；H6-S 仍执行 0..15 reg 数据；H6-R 仍为确定性小语言编译器，不是通用 Python/LLM。

## H6-R 函数宏与单行条件
- `CompileTinyCode` 支持 `def name(): ... end`、`call name`（无参、无返回值、宏内联；不允许递归/嵌套定义）；`if rA op rB: stmt` 单行条件（op: == != < <= > >=；H6-R 生成 H6-IR eq/ne/lt/... + jz；H6-S 静态特化控制，仍要求条件可静态求值）。
- 示例：`def bump(): r2 += r1; end` + `for r1 in 0..r0: call bump` + `if r0 == 5: r2 += r4`；n=4 → 6，n=5 → 11，H6-S 与 H6-IR 参考一致。
- 限制：函数无参数/无返回值/内联到调用点；条件必须是 H6-S 可静态求值的（输入/循环变量/常量），动态分支仍不支持；H6-S 仍只执行 reg 数据子集。

## H6-S stack 任务 Go 纯推理 parity 已通过
- `H6/go/h6s/stack.go`：纯 Go `StackModel`，复现 H6-S `forward_ir`；4 个 IR stack cells（104,105,107,111），Q7 7 邻居均值，无 attention/KV；支持 push/pop/add/sub/xor/dup/swap。
- `H6/s/export_h6s_stack.py` → `H6/go/h6s/stack_model.json`（8.7MB，来自 h6s_snake_none_seed20261219.pt）。
- 4 个 PyTorch parity cases：logits 最大绝对差 6.247e-6，state 最大差 3.895e-6，argmax 全一致；覆盖全部 7 种 IR op；`go test ./h6s -run TestStack -v` PASS。
- 限制：这只是 H6-S Go 的 stack 任务执行；尚未和 H6-IR v0.1 的寄存器语义/状态总线/H6-O 端到端整合；H6-IR 仍以 reg 子集桥接执行。

## H6-S stack profile 端到端（H6-R 编译器 → H6-S stack → H6-O）
- 新版本化 profile：`H6/go/stackir` (`h6-stack-ir/0.1`)，与 H6-IR v0.1 寄存器语义分开；4-cell stack；H6-S 原生 ops push/pop/add/sub/xor/dup/swap。
- H6-R：`H6/go/router/stack_router.go` 把后缀表达式编译到 stack profile；只编译不答案。
- H6-O：`H6/go/output/stack_decoder.go`；顶部答案不一致则 abstain；**同时报告 all4_match**。
- e2e：`2 3 + 1 ^ dup swap halt` → H6-S 顶部答案 4（参考 4）；**all4_match=false**（H6-S 输出 [4,12,0,0]，参考 [4,4,0,0]）——H6-S stack 的 top 正确，但完整 4-cell 栈还不能宣称正确。
- stack 4×128 状态可经 StateFrame/StateBus 传输（checksum 落盘）；无 attention/KV/LLM。
- 限制：stack profile 与 H6-IR v0.1 寄存器语义尚未统一；H6-S stack all4 精度仍弱；动态分支/嵌套循环仍未训练。
