# H6 存储说明（2026-12-20 更新）

## 整理后
- 本机 `/` 可用：约 **31GB**（整理前 23GB）。
- `/home/ship-2057/项目-未知/Hydrogen`：约 **3.5GB**（repo + H5 1.2GB + H6 + legacy + git）。
- `/home/ship-2057/项目-未知/Hydrogen-old`：约 **15GB** 旧备份，**未删除**（H1/H2/H3 旧构建、h2-hotfixed*、docs 重复）。
- 非 Hydrogen（Tesseract 等）仍在 `/home/ship-2057/dsh-space/tai`，未动。

## 已移 204（本机已删，均验证）
- `H5/o3/data` 607MB → `/ship-ai/Hydrogen/archive/training-20261220/h5/o3-data`
- `H5/r2/data` 428MB → `.../h5/r2-data`
- `H5/win/{tools,dl,work}` 796MB → `.../h5/win-build`
- H5-Code local models 6GB / bench data 300MB：204 已有完整归档（student-merged-v1/v3 sha 核对）；本机只留报告/脚本/小数据。
- 本机未删：APK/EXE、H5/H6 代码、报告、H5 小模型、git 历史。

## 仍需你决定
1. `Hydrogen-old` 15GB：保留还是删除/移到 204？其中可能有 H1/H3 旧构建唯一副本；建议先移 204 再删本机。
2. H1/H2/H3 旧训练大目录（本机 Hydrogen-old）是否属于“重要放本机”？当前按旧备份保留。
3. 204 归档占用：H5-Code 21GB + training 1.8GB；仍然充足（380GB free）。
