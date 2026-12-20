# H6 存储说明（2026-12-20 整理后）

## 现在
- 本机 `/` 可用约 **33GB**（整理前 23GB）。
- `/home/ship-2057/项目-未知/Hydrogen`：约 **3.0GB**（git repo + H5 1.2GB + H6 + legacy 小目录 + 文档）。
- `/home/ship-2057/项目-未知/Hydrogen-old`：约 **16GB**，**旧备份暂留、未删除**；含 H1/H2/H3 旧构建、h2-hotfixed*、备份、重复 docs。
- 非 Hydrogen（Tesseract 等）仍在 `/home/ship-2057/dsh-space/tai`，未动。

## 已移 204（本机已删，均已验证副本）
- `H5/o3/data` 607MB → `/ship-ai/Hydrogen/archive/training-20261220/h5/o3-data`
- `H5/r2/data` 428MB → `.../h5/r2-data`
- `H5/win/{tools,dl,work}` 796MB → `.../h5/win-build`
- `legacy/tai_h1` 774MB、`legacy/tai_h2` 1.0GB → `.../legacy/`
- H5-Code 本地 models（约 6GB）与 bench/data（约 300MB）：204 已有完整归档，v1/v3 sha 已核对；本地只留报告/脚本/小数据。
- 本机保留：APK/EXE、H5/H6 代码、报告、H5 小模型、git 历史。

## 仍需用户决定
1. `Hydrogen-old` 16GB：保留旧备份，还是把 H1/H2/H3 旧构建移到 204 后删除本机 old？**当前未删**。
2. 旧 H1/H2/H3 训练产物是否算“重要放本机”；当前按旧备份保留。
3. 204 归档：H5-Code 21GB + training 约 4GB；仍充足（free ~380GB）。
