# Hydrogen 当前目录（2026-12-20 整理）

## 当前主目录
`/home/ship-2057/项目-未知/Hydrogen` 同时是 git 仓库根（旧 repo 历史已移入）。

| 路径 | 内容 | 处理 |
|---|---|---|
| `H5/` | 当前 H5 资产：APK、Win7 EXE、H5-S/R/O/M、archive | 从 tai 移入；H5-Code LLM 在其 `archive/` |
| `H6/` | 当前 H6 规范、H6-S 真超立方、存储报告 | 从 tai 移入 |
| `h5/ h6/` | 旧 repo 里的小写文档/历史目录（git 跟踪） | 保留 |
| `h2/ h2-hotfixed*/ h4/` | git 历史中的 H2/H4 版本 | 保留 |
| `legacy/` | tai 的 H1/H2 旧工作目录与 H2 work 目录 | 保留为历史；不参与 H6 |
| `.git/` | 原 Hydrogen git 历史（含 H5/H6 提交） | 保留；未删除 |
| `../Hydrogen-old/` | 旧备份（H1/H2/H3 旧构建、h2-hotfixed*、部分重复 docs） | **暂留作旧备份，未删除** |
| `../` 其余 | Tesseract 论文等非 Hydrogen 项目 | **未动** |

## 本机已删除的重复/大文件（均先验证 204 有副本）
- `H5/archive/H5-Code-LLM/models`（本地约 6GB；204 `h5/archive/H5-Code-LLM` 已有，v1/v3 sha 已核对）
- `H5/archive/H5-Code-LLM/bench/data`（约 300MB；204 有 bench）
- `H5/o3/data`（607MB）、`H5/r2/data`（428MB）、`H5/win/{tools,dl,work}`（约 796MB）→ 已存 204 `/ship-ai/Hydrogen/archive/training-20261220/h5/` 后删本地
- 未删除 `Hydrogen-old`、未删除 H5/H6 代码/报告/deliverable、未删除任何非 Hydrogen 文件。

## 本机保留
- H5：APK/EXE、H5-S/R/M/O 代码与结果、H5-Code 报告/脚本/小数据；H5 约 1.2GB。
- H6：规范/H6-S 代码；H6 约 148KB（结果在 204）。
- 204：H5-Code 完整归档 21GB；训练大数据归档 `/ship-ai/Hydrogen/archive/training-20261220/`；H6-S `/ship-ai/Hydrogen/h6/s`。
