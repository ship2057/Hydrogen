# H6-IR / State Bus（v0.1）

无 LLM、无 attention、无 KV 的 H6 状态执行与传输架子。

## 文件
- `schema.py`：IR/StateFrame schema、严格校验、canonical JSON、checksum/digest。
- `runtime.py`：确定性参考 IR VM（寄存器/栈/堆/显式 send/recv/abstain）。
- `bus.py`：有界 FIFO 状态总线；显式帧；checksum。
- `h6s_adapter.py`：H6-S `[N][dim]` cell 快照 ↔ StateFrame 序列化。
- `interfaces.py`：H6-R/H6-O 边界（Router 只返回 IR；Decoder 只读状态）。
- `examples/`、`tests/`。

## 运行测试
```bash
cd /home/ship-2057/项目-未知/Hydrogen/H6
python3 -m unittest discover -s ir/tests -v
```
当前 19/19 通过。

## 最小用法
```python
import json
from ir.runtime import Machine
from ir.bus import StateBus
p=json.load(open('ir/examples/send_value.json'))
c=json.load(open('ir/examples/recv_value.json'))
bus=StateBus(); bus.register('producer'); bus.register('consumer')
Machine(p, inputs={'x':41}, bus=bus).run()
r=Machine(c, bus=bus).run()   # status=halted, output=41
```

## 稳定性
- 版本：`h6-ir/0.1`、`h6-state/0.1`、`h6s-state/0.1`；未知版本/op/字段拒绝。
- 规范：`H6/SPEC_H6_IR.md`。任何不兼容变更必须升版本。
- 这不是 H6-S 神经网络执行器；是协议+参考 VM；H6-S 训练和代码执行任务另开，不在此混入 LLM。
