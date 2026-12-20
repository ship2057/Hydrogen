# Hydrogen H6 — 超立方主链

- 规范：[SPEC_H6.md](SPEC_H6.md)
- 当前：H6-S v0.1 真超立方 Q_d 开始实现；H6-R/H6-M/H6-O 设计见 spec。
- H5-Code LLM 已封存到 `H5/archive/H5-Code-LLM/`；H6 不继承任何 LLM 答案生成/Transfomer 主链。
- H6-S 可复用：H5-S 的任务生成/verifier/trainer/eval/export；H5-S 拓扑是 ring，**不复用其 ring 邻接**。
- H6-M 可复用 H5-M（BM25/AST）；H6-R 可复用 H5-R 仅作路由基线；H5-O LLM 不进 H6。
- H6-IR / State Bus v0.1：[SPEC_H6_IR.md](SPEC_H6_IR.md)、[ir/README.md](ir/README.md)；19/19 tests；H6-S 真超立方结果见 `s/` 与 204。
- Go runtime prototype: `H6/go/` (IR VM + channel state bus + Q7 topology; go test ./...). See `GO_RUNTIME.md`.
- H6-LM v0.1（语言模型分支，非沙箱）: `H6/lm/`；395k params / Q7 state 64KB / no attention/KV；Stage 1 val bits/byte 2.68 vs bigram 4.04；见 `lm/README.md`。
