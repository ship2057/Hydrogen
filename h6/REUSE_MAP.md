# H5 → H6 复用/归档映射

| 组件 | H6 处理 | 说明 |
|---|---|---|
| H5-S ring state core (`H5/s2`) | **复用框架，不复用邻接** | 数据/verifier/trainer/eval/export 可复用；H6-S 邻接换真 Q_d 超立方 |
| H5-R pointer-generator (`H5/r2`) | **仅作 H6-R 路由基线** | 只输出 task/参数/IR；不生成答案；LLM 只能路由 |
| H5-M BM25/AST (`H5/m2`) | **复用** | 只给候选/证据；不答案 |
| H5-O v3 LLM formatter (`H5/o3`) | **不进 H6 主链** | H5-O 是 LLM/Transformer 解码器；H6-O 用确定性模板/AST 渲染 |
| H5-Code LLM (`H5/code` / archive) | **封存** | v1/v2/v3 均负；不参与 H6；模型保留不删除 |
| H5 APK / Win EXE | **保留为 H5 交付** | 不回退 LLM；H6 完成后另建 |
| H5-Code data/bench/eval | **归档** | 负结果证据；不可当 H6 训练数据；可参考 CRUXEval 等评测方案 |

- 归档目录：本地 `H5/archive/H5-Code-LLM/`；repo `h5/archive/H5-Code-LLM/`；204 同步归档。
- 不删除：用户要求；需要腾空间请确认后处理 `H6/STORAGE_REPORT.md` 候选。
- H6 原则：超立方核心；LLM 只在 H6-R（路由）与离线教师；绝不 LLM 答案/回退/主链。
