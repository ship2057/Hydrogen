# H6 开始前的本机存储说明（只报告，不删除）

- 当前：`/` 468G，已用 422G，可用 **23G**（95%）。
- H5 运行目录约 9.4GB；H5-Code LLM 已从 `H5/code` 移至 `H5/archive/H5-Code-LLM`（6.4GB，移动不释放空间）。repo `Hydrogen/h5` 约 1.1GB；204 上还有 base 3B/1.5B、7B partial 等，不占本机。
- 可能重复/可回收项（**均未删除，待确认**）：
  1. `H5/archive/H5-Code-LLM/models/student-merged-v1`（2.9GB）与 `student-merged-v3`（2.9GB）**sha 不同，不是重复**；对应 LoRA adapter 各 86MB。
  2. `H5/win` 约 1.0GB：`dist/H5Win-1.0.0-win7-x64.zip`（66MB）与 `dist/H5Win/`（190MB，解压内容）内容重复；`tools/go` 272MB、`dl` 173MB、`work` 353MB 是构建/下载缓存，不属于运行必需；合计可回收约 0.8GB（若确认）。
  3. `H5/win/dist/H5Win` 与 zip 重复；repo 的 `h5/win` 约 88MB（zip 66MB）与本地工作目录重复一份。
  4. `H5/o3` 764MB、`H5/r2` 481MB、`H5/android_v2` 262MB、`H5/android` 123MB、`H5/m` 114MB 为旧 H5 构建/训练目录，H6 只复用 H5-S/H5-M/H5-R 的代码与数据，不删除。
  5. `H5/win/README.md`/日志与 APK 证据的旧版本在 repo 与工作区各有一份（约 1.1GB repo 与 9.4GB 工作区重叠）；是否去重需确认。
- H6-S 新目录从零/复用 H5-S，新文件放 `H6/`；不再往 `H5/` 里乱放。
