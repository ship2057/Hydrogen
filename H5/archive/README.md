# H5 归档区

- `H5-Code-LLM/`：H5-Code v1/v2/v3 的完整实验目录（Qwen2.5-Coder 1.5B SFT、3B 评估尝试、数据、评测）。**已封存，不参与 H6 主链，未删除。**
- 2026-12-20 整理：本地 `models/`（约 6GB）与 `bench/data` 已删除；204 `/ship-ai/Hydrogen/h5/archive/H5-Code-LLM/` 保留完整副本（v1/v3 sha 已核对）。本地保留 README、README_v3、脚本、小数据、报告、manifest、日志。
- 结论仍为负：v1 68.29%、v2 59.76%、v3 57.32%（HumanEval）均低于 base 72.56%；v3 MBPP 60.20% vs base 56.40%（专用，不通用）。
- H6 不继承此目录的 LLM 答案生成/Transformer 主链；35B 教师仅可离线造数据/路由。
