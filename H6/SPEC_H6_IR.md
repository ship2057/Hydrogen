# H6-IR / State Bus 规范 v0.1

## 0. 目标
- 给 H6-S 一个**稳定、可验证、可序列化**的 IR 和状态传输协议。
- 不允许 LLM 直接生成答案；H6-R 只能返回通过校验的 IR；H6-O 只能从显式状态解码。
- 无 attention、无 KV、无隐式全局状态；状态只在显式寄存器/栈/堆/总线帧里。

## 1. 版本与稳定性
- `ir_version = h6-ir/0.1`；`state_schema = h6-state/0.1`；H6-S cell 快照 `h6s-state/0.1`。
- 未知版本、未知 op、未知字段一律拒绝；不做隐式类型转换。
- IR 常量/寄存器只允许 JSON scalar：null、bool、int、str；IR 里禁止 float。
- 规范化 JSON：排序键、紧凑分隔、UTF-8、`allow_nan=False`；sha256 作为 digest。
- 任何不兼容变更必须升版本并提供迁移；v0.1 内只可增加向后兼容字段且需显式版本检查。

## 2. IR 结构
```json
{
  "ir_version": "h6-ir/0.1",
  "program_id": "example.add_two",
  "module_id": "main",
  "inputs": ["x", "y"],
  "metadata": {},"
  "code": [
    {"op": "add", "dst": "z", "a": "x", "b": "y"},
    {"op": "halt", "reg": "z"}
  ]
}
```
- `program_id`/`module_id` 非空字符串；`inputs` 是唯一合法寄存器名。
- `code` 非空，最多 10,000 条；jump target 必须在范围内。
- 每条指令的字段集合必须**恰好**等于该 op 的字段集；不允许多余字段。

## 3. v0.1 op 集
| op | 字段 | 语义 |
|---|---|---|
| const | dst,value | dst = scalar |
| copy | dst,src | dst = src |
| load | dst,base,index | 从堆读取 (base,index)，缺省 0 |
| store | base,index,src | 写入堆 (base,index) |
| add/sub/mul/xor | dst,a,b | int 运算；bool 不是 int |
| eq/ne | dst,a,b | 类型和值都相同才 eq |
| lt/le/gt/ge | dst,a,b | 仅 int |
| jmp | target | pc = target |
| jz/jnz | cond,target | cond 必须是 bool |
| push/pop | src / dst | 显式栈 |
| send | channel,src,dst | 发送 `{value: src}` 帧 |
| recv | channel,dst | 接收 `{value: ...}`；空队列 = blocked，可重试 |
| emit | src | 追加到输出列表 |
| halt | reg | 终止并返回该寄存器 |
| abstain | reason | 终止并返回弃答 |
| nop | — | 无操作 |

## 4. 执行语义
- 确定性单步；初始 PC=0；默认 max_steps=10000。
- 寄存器初始来自 inputs；其余寄存器必须由指令写入后才能读。
- 栈/堆显式；无 KV，无隐式历史。
- `recv` 空队列：状态 `blocked`，PC 回退，不消耗步数；总线投递后可重试。
- 类型错误/未定义寄存器/越界 PC 是运行时错误；不是猜测/补齐。
- 步数耗尽：状态 `step_limit`，不假装完成。

## 5. StateFrame 与总线
```json
{
  "state_schema": "h6-state/0.1",
  "frame_id": "...",
  "src": "producer", "dst": "consumer", "channel": "data",
  "step": 1, "payload": {"value": 41}, "checksum": "sha256..."
}
```
- `checksum = sha256(canonical_json(frame without checksum))`。
- 总线：显式 FIFO、有界队列、确定性顺序；无隐式 KV/全局 attention。
- 验证失败（schema/checksum/字段）拒绝；队列满拒绝；无路由拒绝。
- `H6SStateAdapter`：cell 快照 `[N][dim]` 作为 payload；shape 必须严格匹配；可跨模块传输。
- 当前 `dst` 必填（路由表接口保留；后续版本增加空 dst 路由）。

## 6. 组件边界
- **H6-R**：实现 `Router.route(request)`；只能返回 `accept_routed_program()` 通过的 IR；不能返回答案。
- **H6-S**：执行 IR/状态；当前 H6-S v0.1 尚未接这个 VM，先用适配器和参考 runtime 固定语义。
- **H6-M**：只提供候选/证据；不直接写答案。
- **H6-O**：实现 `Decoder.decode(state)`；只从状态/输出解码，不生成答案。

## 7. 当前实现与限制
- 代码：`H6/ir/{schema,runtime,bus,h6s_adapter,interfaces}.py`；19 个 unittest 全部通过。
- 这是 **参考语义 + 传输架子**，不是 H6-S 训练后的神经网络执行器；下一步把 H6-S cell 状态接到 `H6SStateAdapter`，再做 IR→H6-S 训练。
- 还没有 H6-R 具体编译器、H6-O 具体解码器、H6-M 注入；本版本只固定边界和协议。
- 不支持浮点常量、字典/列表 IR 值、模块内 call/ret、异步超时；这些后续显式升版本。
