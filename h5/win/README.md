# Hydrogen H5 窄任务版 — Windows 交付（H5Win 1.0.0-win7）

> 交付日期：2026-12-20 ｜ 平台：Windows x64（目标 Windows 7 SP1 x64 ~ Windows 11 x64） ｜ 完全离线
> **重要声明：本包只在 Linux + wine 11.0 上做过冒烟/端到端测试，未在真实 Windows 7 SP1 或任何真实 Windows 上运行过。** 详见 §5 测试矩阵。

## 0. 结论摘要

- **形态**：`H5Win.exe`（Go 1.20.14 启动器）→ 内置 `runtime/jre/`（BellSoft Liberica JRE 8u502+9，Windows amd64）→ `app/h5win.jar`（H5-R、H5-S 纯 Java，未改算法）→ 仅对通过门控且 H5-S 校验一致的状态调用 `runtime/h2cli.exe`（Go 1.20.14 构建，H5-O v3.2 `h5_o.h2m`）。
- **窄任务策略**：只做 `count_char`（字符计数）和 `register`/`arith`（模 16 寄存器程序/算术）。任何路由拒绝、门控拒绝、H5-S 校验失败、H5-O 失败或退化输出，**一律本地返回“不知道”**，且拒绝路径**不调用 H5-O**、**不调用 h2cli**。
- **无自由聊天**：不传 `{task:chat}` / `{task:abstain}` 给 H5-O；无 H5-M/检索；无 1.5B 代码模型；无网络；无 APK 改动；无 H5 模型训练改动。
- **Win7 兼容性依据**：两个 EXE 均用 Go 1.20.14（最后一个支持 Win7 的 Go 版本）以 `CGO_ENABLED=0 GOOS=windows GOARCH=amd64 GOAMD64=v1` 构建，PE 导入表只有 `kernel32.dll`；JRE 选用 BellSoft Liberica JRE 8u502+9，其官方支持矩阵将 Windows 7 SP1+ 列为 Windows Desktop x86 (64/32-bit) 支持项（<https://bell-sw.com/pages/supported-configurations/>）。不依赖 .NET、不依赖单独安装 VC++ 运行库（JRE 自带 `ucrtbase.dll`、`vcruntime140.dll`、`vcruntime140_1.dll`、`msvcp140.dll` 及 `api-ms-win-*` 转发 DLL）。
- **为什么选 a）JRE8 + jar + h2cli.exe 便携包**：复用已在 Android 端验证的纯 Java H5-R/H5-S 和 Go H5-O 运行时，新增代码仅为窄任务编排 CLI 与启动器；b）原生 exe/C# 需要 .NET Framework 4.8（Win7 SP1 默认不带，且 .NET 6+ 不支持 Win7）或重写全部推理，收益低、风险高，未采用。
- **证据**：Linux JRE8 自检 11/11、22/22 用例；wine 端到端自检 11/11、22/22 用例；Linux 与 wine 22/22 输出逐字一致。日志见 `logs/`。

## 1. 交付物与目录结构

```text
H5/win/                          # 本地 /home/ship-2057/dsh-space/tai/H5/win（204 同步为 /ship-ai/Hydrogen/h5/win）
├── README.md                    # 本文件
├── hashes.sha256                # 顶层关键产物 + 工具链 + zip 的 SHA-256
├── run-h5win.bat                # 备用启动脚本（不经过 H5Win.exe，直接调用内置 java.exe）
├── dist/
│   ├── H5Win/                   # 解压即用的便携目录（约 127 MB）
│   │   ├── H5Win.exe            # 启动器 (Go 1.20.14, x64, console)
│   │   ├── run-h5win.bat
│   │   ├── README.md
│   │   ├── hashes.sha256        # 包内全部文件的 SHA-256 清单
│   │   ├── app/
│   │   │   ├── h5win.jar        # H5-R + H5-S + H5Win CLI（Java 8 字节码，major 52）
│   │   │   └── models/
│   │   │       ├── h5_s_v2.bin  # H5-S v2 权重 bundle
│   │   │       ├── h5_r_v2.bin  # H5-R v2 权重 bundle
│   │   │       ├── h5_r_itos.txt
│   │   │       └── h5_o.h2m     # H5-O v3.2 (与 H5/o3/h5_o_v3_chat.h2m 同哈希)
│   │   ├── runtime/
│   │   │   ├── h2cli.exe        # H5-O Go 运行时 (Go 1.20.14, x64)
│   │   │   └── jre/             # BellSoft Liberica JRE 8u502+9 (Windows amd64)
│   │   └── licenses/            # Liberica GPLv2+CE 许可证/第三方声明；H2 AGPL-3.0
│   └── H5Win-1.0.0-win7-x64.zip # 便携包（含 H5Win/ 目录）
│   └── H5Win-1.0.0-win7-x64.zip.sha256
├── src/
│   ├── h5win/org/hydrogen/h5/   # H5Win.java（新增）+ H5R.java/H5S.java/H5Bundle.java（自 android_v2 原样复制）
│   ├── launcher/                # H5Win.exe 启动器 Go 源码 + go.mod
│   ├── upstream/                # 204 上 h2/runtime 与 h2/memory/go/h2mem 源码快照（构建输入）
│   └── build/                   # 构建中间目录（go.mod 降为 go 1.20 后的副本、classes、runtime）
├── scripts/
│   ├── fetch_deps.sh            # 下载并校验 Go 1.20.14 与 Liberica JRE 8u502+9
│   ├── build.sh                 # 一键重建 EXE/jar/dist/zip/hashes
│   └── test_wine.sh             # wine 冒烟（版本/自检/22 用例/引号/交互/一致性）
├── test/
│   ├── cases_narrow.json        # 22 条窄任务/拒绝用例（8 条应答 + 14 条拒绝）
│   └── run_cases.py             # Linux JRE8 或 wine 用例执行器
├── logs/                        # 全部测试与构建日志（见 §10）
├── licenses/                    # 顶层许可证副本
├── dl/                          # 工具链压缩包（Go 1.20.14、Liberica JRE zip）
├── tools/go/                    # Go 1.20.14 工具链（仅构建用）
└── work/                        # 构建中间产物、wineprefix、Linux 测试用 home（可再生成）
```

包内 `H5Win/` 目录可直接拷贝到 Windows 机器任意可写或只读路径运行（需要 `%TEMP%` 可写；可用 `H5WIN_TMP` 覆盖）。

## 2. 使用方式

### 2.1 解压后直接运行

```bat
:: 交互模式（双击 H5Win.exe 等价）
H5Win.exe

:: 单条提问（脚本友好）
H5Win.exe --prompt "单词 strawberry 里面有几个字母 r?"
:: 输出：strawberry 里有 3 个字母 r。

:: 单条提问 + 完整 JSON 记录（路由/门控/状态/H5-O 是否调用/最终文本/耗时）
H5Win.exe --prompt "初始时 R0=3，其他寄存器都是 0。依次执行：加上 4。求 R0 的值（模 16）。" --json

:: 自检（11 项，JSON；全部通过退出码 0，否则 1）
H5Win.exe --selfcheck

:: 其它
H5Win.exe --version
H5Win.exe --help
```

若 `H5Win.exe` 无法启动（例如被杀软拦截），可用备用脚本：`run-h5win.bat --prompt "..."` 或 `run-h5win.bat --selfcheck`。

### 2.2 交互模式

- 启动后显示 `> ` 提示符；输入问题回车提交；`:quit` / `:q` / `exit` / `quit` 退出。
- 交互模式对输入做 `trim()`；空白行跳过。
- 终端代码页：`H5Win.exe` 通过 `SetConsoleOutputCP(65001)` 设置 UTF-8；`run-h5win.bat` 使用 `chcp 65001`。若在旧版 cmd 中看到乱码，先执行 `chcp 65001`。

### 2.3 `--json` 输出字段

| 字段 | 含义 |
|---|---|
| `ok` | 请求被处理（即使答案是“不知道”也为 true） |
| `prompt` | 原始输入 |
| `on_domain` | 是否被门控接受并完成 H5-S 校验 |
| `route` | H5-R 路由串，如 `count_char|strawberry|r` 或 `register|init=...|program=[...]`；失败为 null |
| `gate` | 门控结论/拒绝原因 |
| `abstain_reason` | 拒绝码（`route_decode_failed`、`not_arithmetic_or_register_prompt`、`digit_count_unsupported`、`route_text_not_whole_word_in_prompt`、`h5s_verification_failed` 等） |
| `state_task` / `state_json` / `verified` | 送给 H5-O 的状态（拒绝时仅诊断用，**不会**送给 H5-O）及本地精确校验结果 |
| `h5s_ran` / `h5s_output` | H5-S 是否运行；计数/寄存器结果与本地真值 |
| `h5o_ran` / `h5o_prompt` / `h5o` | H5-O 是否被调用；实际 `[STATE]...[/STATE]` 提示；h2cli 返回摘要（含模型 SHA-256、`prompt_token_ids`、finish_reason、耗时） |
| `guard` / `fallback` | H5-O 退化或失败保护（`degenerate_output_detected` / `h5o_failed`），此时 `fallback=true` 且结果为“不知道” |
| `final_text` | 最终回答；拒绝/失败恒为 `不知道` |
| `local_unknown` | `final_text == "不知道"` |
| `h2cli_calls` | 本次请求调用 h2cli 的次数（接受=1，拒绝=0） |
| `timings_ms` | `h5r` / `h5s` / `h5o` / `total` |

## 3. 窄任务策略与处理管线（与代码一一对应）

1. **H5-R（纯 Java）**：`H5R.tokenize` → `H5R.generate` → `H5R.decodeRoute`，得到 `count_char` 或 `register` 路由；H5-R 不产出答案。
2. **门控（本地 Java）**：
   - `count_char`：路由文本 2–32 个可打印 ASCII、含字母数字；目标必须是字母；拒绝数字计数；提示必须含数字计数线索且**不含**“数字/digit”类线索；文本必须作为整词出现在提示中（前后不是 ASCII 字母数字）；目标字符出现在提示中；提示含计数线索（`how many`/`count`/`几个`/`多少`/`出现`等）。
   - `register`：提示必须含数字且含算术/模 16 线索（`r0`/`r1`/`r2`/`register`/`寄存器`/`模 16`/`mod 16`/`加上`/`减去`/`异或`/`add `/`subtract`/`xor`/`初值`/`初始`/`执行`/`apply` 等）。
   - 其它情况（路由失败、任务不支持、线索不足、数字计数等）→ **本地 `不知道`**，不运行 H5-S，不调用 H5-O。
3. **H5-S（纯 Java）**：仅对通过门控的请求计算状态（`countChar` 或 `register`）；随后用本地精确实现（`countExact` / `simulateRegister`）校验，H5-S 与真值不一致 → 拒绝 → `不知道`（不把不可信状态交给 H5-O）。
4. **状态 JSON**：
   - count：`{"task":"count_char","text":"strawberry","target":"r","answer":3,"verified":true}`
   - 算术/寄存器：`{"task":"arith","init":[0,...],"program":[["set",0,3],["add",0,4]],"registers":[7,0,...],"answer":7,"verified":true}`
5. **H5-O（Go h2cli.exe）**：仅对已接受且校验一致的状态调用：
   ```text
   h2cli.exe -llm-model <...>/h5_o.h2m -no-mem-context -max-new 96 -temperature 0 -top-k 0 \
             -in <temp_in.jsonl> -jsonl-out <temp_out.jsonl> -json
   ```
   输入行：`{"id":"req","prompt":"[STATE]{...}[/STATE]\n<原问题>"}`。H5-O 只做“状态→文本”格式化；无检索、无记忆、无 LLM 兜底。
   - **为什么用批处理 JSONL 而不是 `-prompt` 参数**：实测（wine + Liberica JRE8）Java 8 在 Windows 上通过 `ProcessBuilder` 传参时会丢失参数内的双引号，`{"task":"arith",...}` 变成 `{task:arith,...}`，导致 H5-O 输出退化（如 `执行后最终结果0000...`）。改用 UTF-8 JSONL 临时文件后，双引号/中文/换行均原样到达 h2cli，问题彻底消除。临时文件位于 `%TEMP%`（`java.io.tmpdir`，可用 `H5WIN_TMP` 覆盖），每次调用后删除。
6. **输出保护**：h2cli 失败（非 0 退出、超时 240 s、`ok=false`）或文本退化（空、连续重复 ≥8、长度 ≥24 且不同字符 ≤5、无字母数字/汉字）→ 本地 `不知道`，并记录 `guard`。
7. **拒绝路径保障**：拒绝时不运行 H5-S、不生成 H5-O 提示、`h5o_ran=false`、`h2cli_calls=0`；自检和 22 条用例均对此做了断言。

### 与 Android 窄版的差异

| 项 | Android 窄版 (android_v2) | 本 Windows 窄版 |
|---|---|---|
| 域外/路由拒绝 | 部分路径用 H5-O 的 `{task:chat}` 或 `{task:abstain}` 状态做格式化 | **一律本地 `不知道`，不调用 H5-O** |
| 自由聊天 | 有 `chat` 状态（小状态聊天） | **无**，不传给 H5-O |
| H5-O 输入 | `[STATE]` 状态（含 chat/abstain） | 仅 verified 的 `count_char`/`arith` 状态 |
| 门控/校验/退化保护 | 同源的 `countRouteRejectReason` / `looksArithmetic` / 精确校验 / `looksDegenerate` | 原样沿用（H5Win.java 中复制实现，未改 H5R.java/H5S.java） |
| 调用方式 | Android 进程内 native `libh2cli.so` | Windows 独立 `h2cli.exe` 子进程 + 批处理 JSONL |
| H5-M / RAG | 无 | 无 |

## 4. 依赖与 Win7 兼容性

### 4.1 运行时依赖

| 项 | 版本/来源 | 说明 |
|---|---|---|
| 操作系统 | Windows 7 SP1 x64 及以上（8/8.1/10/11 x64） | 仅 x64；未构建 x86/ARM64；真实 Win7 未验证 |
| Java 运行时 | **BellSoft Liberica JRE 8u502+9**（`1.8.0_502-b09`，Windows amd64） | 随包内置，无需系统 Java；GPLv2 + Classpath Exception；zip 40,043,700 B，SHA-256 `a45a7c614cc5ad8f173c8f0a373c070385161ebc99708fc550d94bdd5583d48b`，SHA-1 `07e6bb32864c1559062396c9a1d0227422ff8a24`；下载：<https://download.bell-sw.com/java/8u502+9/bellsoft-jre8u502+9-windows-amd64.zip> |
| 启动器 | `H5Win.exe`，Go 1.20.14 构建，1,629,184 B，SHA-256 `7f79ea70b01c19f5c115d02a55ff0cad8a693f9c5eecbd87fb8809dcf392ee0a` | `CGO_ENABLED=0`，PE 导入表仅 `kernel32.dll` |
| H5-O 运行时 | `runtime/h2cli.exe`，Go 1.20.14 构建，3,078,144 B，SHA-256 `914b80d0f0f91673c00eceda67935a3126247374a69da961b005e8e421682d49` | 源码快照 `src/upstream/runtime` + `src/upstream/h2mem`；仅把两个 `go.mod` 的 `go 1.22` 降为 `go 1.20`，Go 源码未改；纯 Go stdlib；PE 导入表仅 `kernel32.dll` |
| H5 模型 | H5-S v2 `h5_s_v2.bin`（2,584,693 B，SHA-256 `bfaa0f1f3b18c32c5c40c0d34fed9d41570e2e31e27397d49c523422e5c2a387`）<br>H5-R v2 `h5_r_v2.bin`（3,361,748 B，SHA-256 `380e27321d37798c0e9ae3c027de1e1a89b1036c1b2462f20195b3ab1468707b`）+ `h5_r_itos.txt`（3,372 B，SHA-256 `427e2df7e62f1e6e1f037ab218d3c8ac05f1b265a3ab89f7eab59de33ce77b6c`）<br>H5-O v3.2 `h5_o.h2m`（19,799,761 B，SHA-256 `4c8bf331e28298139d5a93f3dab52b43c709bebdfb92e604e8063732322144e1`） | 未重新训练/未修改；H5-O 与 `H5/o3/h5_o_v3_chat.h2m` 字节一致 |
| 构建工具（不随运行时包分发） | Go 1.20.14 linux-amd64（`ff445e48af27f93f66bd949ae060d97991c83e11289009d311f25426258f9c44`）；JDK 17 `javac --release 8` | 见 §7 |

**不需要**：.NET Framework、单独的 VC++ Redistributable（JRE 自带 UCRT/vcruntime DLL）、Python、Node、网络、管理员权限、注册表写入、系统级 Java。

> 说明：`h2cli.exe` 是完整的 h2 运行时，源码里保留了 H1 图像派发模式（该模式会用 `os/exec` 启动 `h1cli` 子进程）；`H5Win` 只调用其 `-llm-model` 批处理推理路径，**从不触发图像派发**，也不传 `-h1cli`/`-image-model`。`go list -deps` 中无 `net`/`net/http`/`crypto/tls` 等网络包（见 `logs/offline_evidence.txt`）。

**磁盘/内存**：解压约 127 MB；未做低内存压力测试；建议 ≥ 2 GB RAM。临时目录需可写（默认 `%TEMP%`，可用 `H5WIN_TMP` 指定）。

### 4.2 Win7 兼容性依据与风险

- **Go 运行时**：Go 1.21 起不再支持 Windows 7/8/Server 2008/2012，Go 1.20 是最后一个支持版本（Go 官方文档：<https://go.dev/wiki/MinimumRequirements>）。本包两个 EXE 由 go1.20.14 构建（`go version -m` 可查），`GOAMD64=v1`，无 CGO。
- **JRE**：BellSoft 支持矩阵（<https://bell-sw.com/pages/supported-configurations/>，抓取于 2026-12-20）在 “Windows Desktop / x86 (64 bit, 32 bit)” 行列出 `Windows 11, Windows 10, Windows 8, Windows 7 SP1+`，Liberica JDK 8 (LTS) 列有支持标记。JRE 8u502 的 `release` 文件：`JAVA_VERSION="1.8.0_502"`、`OS_NAME="Windows"`、`OS_ARCH="amd64"`。
- **不采用 Corretto 8u514 的原因**：其当前文档已把 Corretto 8 Windows 支持范围写为 “Windows 10 and later”（<https://docs.aws.amazon.com/corretto/latest/corretto-8-ug/windows-info.html>，抓取于 2026-12-20），虽然旧版本/旧文档曾列 Win7；为降低争议改用仍明确列 Win7 SP1+ 的 Liberica。
- **风险**：真实 Windows 7 SP1 上未运行过；Win7 需已安装 SP1 及常规系统更新（JRE 自带 UCRT 转发 DLL 可减少对 KB2999226 的依赖，但未在裸 Win7 验证）。若目标机是 32 位 Win7，本包不适用。
- **签名**：`H5Win.exe`、`h2cli.exe`、`java.exe` 均未做代码签名；Windows SmartScreen/杀软可能提示。

### 4.3 两条路径评估（a vs b）

| 维度 | a) JRE 8 + jar + h2cli.exe 便携包（**采用**） | b) 原生 exe / C# |
|---|---|---|
| 复用现有代码 | 直接复用已在 Android 验证的纯 Java H5-R/H5-S 与 Go h2cli；新增仅 H5Win.java 编排 + 13 KB 启动器 | 需重写 H5-R/H5-S 推理（Java→C#/C++）或内嵌 JVM；C# 还需移植 Go 运行时 |
| Win7 SP1 x64 兼容 | Go 1.20.14 是最后一个支持 Win7 的 Go；Liberica JRE 8u502 官方列 Win7 SP1+；无 .NET 依赖 | C# 需 .NET Framework 4.8（Win7 SP1 默认不带，需安装/捆绑；.NET 6+ 不支持 Win7）；C++ 需自带 MSVC/UCRT 运行时 |
| 依赖体积 | 解压 ~127 MB（其中 JRE ~110 MB、zip 66 MB） | 若自带 .NET 运行时更大；若依赖系统 .NET 4.8 则不满足“便携/全离线开箱即用” |
| 行为一致性 | 与 Android H5-R/H5-S/H5-O 数学完全一致（同一 Java 源码、同一 h2cli 源码/模型） | 重写引入数值/分词/路由偏差风险，需要重新做 torch/Android 对拍 |
| 开发/验证成本 | 低：1 个 Java CLI + 1 个 Go 启动器；已有 11 项自检 + 22 条用例 | 高：跨语言重写 + Win7 工具链（旧 MSVC/.NET 4.8）+ 新测试体系 |
| 风险 | JRE 启动稍慢、体积较大；未在真实 Win7 验证（需实测） | 兼容性/工作量/回归风险显著更高；仍需真实 Win7 验证 |
| 结论 | **可行，采用** | 可行但成本/风险不占优，**不采用** |
## 5. 测试矩阵与结果

| # | 环境 | 执行内容 | 结果 | 证据 |
|---|---|---|---|---|
| 1 | Linux x86_64（Ubuntu，内核 7.0.0-34） + OpenJDK 8u514 Linux（`/usr/lib/jvm/java-8-openjdk-amd64`） + Linux h2cli（go1.22.2） | `--selfcheck`；22 条用例 | **自检 11/11；用例 22/22** | `logs/selfcheck_linux_jre8.json`, `logs/cases_linux_jre8.json` |
| 2 | **wine 11.0**（`wine --version`；wine 报告 Windows 10.0.19045） + `H5Win.exe` + 内置 Liberica JRE 8u502 + `h2cli.exe`（go1.20.14 windows/amd64） | `--version`；`--selfcheck`；22 条用例；含双引号提示；交互模式（stdin 来自文件）；与 Linux 输出一致性 | **自检 11/11；用例 22/22；含引号提示通过；交互通过（文件重定向）；22/22 与 Linux 逐字一致** | `logs/selfcheck_wine.json`, `logs/cases_wine.json`, `logs/quote_prompt_wine.json`, `logs/interactive_wine.txt`, `logs/parity_linux_vs_wine.json`, `logs/build_env.txt` |
| 3 | 真实 Windows 7 SP1 x64 | — | **UNRUN（未验证）** | 无真实 Windows 主机 |
| 4 | 真实 Windows 8 / 8.1 x64 | — | **UNRUN（未验证）** | 同上 |
| 5 | 真实 Windows 10 x64 | — | **UNRUN（未验证）** | 同上 |
| 6 | 真实 Windows 11 x64 | — | **UNRUN（未验证）** | 同上 |
| 7 | Windows x86（32 位）/ ARM64 | — | 不支持（仅构建 x64） | — |
| 8 | wine + 管道 stdin 交互（`printf ... \| wine H5Win.exe`） | 交互模式 | **wine 下 Java 8 读取管道 stdin 抛 `IOException: 请求不被支持`**；文件重定向 stdin 正常。判定为 wine 限制，非应用逻辑问题；真实 Windows 控制台/管道未验证 | `logs/interactive_wine_pipe_failure.txt` |
| 9 | wine 下单独运行 `h2cli.exe` | `-version`、`-selfcheck`（5/5）、独立 H5-O 生成 | 通过 | `logs/h2cli_wine_*.json` |

**关于 wine**：wine 不是 Windows，也不模拟 Win7 内核限制；wine 报告的系统版本为 Windows 10.0.19045。因此上述结果只能证明“在 wine 提供的 Windows 兼容层上可端到端运行”，**不能替代真实 Windows 7 SP1/Windows 10/11 验证**。

### 5.1 用例明细（22 条，`test/cases_narrow.json`）

**接受并应答（8 条，每条 `h5o_ran=true`、`h2cli_calls=1`、`verified=true`）**：

| id | 提示 | 实际输出（wine 与 Linux 一致） |
|---|---|---|
| count_strawberry_zh | 单词 strawberry 里面有几个字母 r? | strawberry 里有 3 个字母 r。 |
| count_strawberry_en | How many times does the letter r appear in the word strawberry? | strawberry 里有 3 个字母 r。 |
| count_mississippi_zh | 在单词 mississippi 中，字母 s 出现了几次？ | mississippi 里有 4 个字母 s。 |
| arith_r0_zh | 初始时 R0=3，其他寄存器都是 0。依次执行：加上 4。求 R0 的值（模 16）。 | 执行后最终结果 r0 = 7。 |
| arith_en | Compute the result modulo 16: start with 7, then add 5. | 执行后最终结果 r0 = 12。 |
| arith_zh_k2 | 初始时 R0=7，其他寄存器都是 0。依次执行：加上 5。求 R0 的值（模 16）。 | 执行后最终结果 r0 = 12。 |
| register_en | R0=2, R1=3, R2=9, R3=12, R4=9, R5=7, R6=11, R7=0. R0 = R0 + 9. Then R2 = R2 + 15. Then xor register 3 with 5. Then R1 -= 7. | 执行后最终结果 r0 = 11。 |
| trap_stob | stobrrrrrrr有几个r | ` 里有 7 个字母 r。`（计数 7 正确、verified=true；H5-O 省略了主语，Android 端同样如此） |

**拒绝（14 条，每条 `on_domain=false`、`h5o_ran=false`、`h2cli_calls=0`、`final_text=不知道`）**：

| id | 提示 | 拒绝码/门控 |
|---|---|---|
| trap_str_m | strrrrrrrrrrrrr有几个m | `route_text_not_whole_word_in_prompt`（H5-R 丢首字母 s） |
| trap_digit_count | 1+13有几个数字 | `digit_count_unsupported` |
| trap_capability | 展示你的能力 | `not_arithmetic_or_register_prompt` |
| trap_code | 编写GO语言微服务 | `not_arithmetic_or_register_prompt` |
| ood_hello | 你好 | `not_arithmetic_or_register_prompt` |
| ood_tired | 今天好累啊 | `not_arithmetic_or_register_prompt` |
| ood_sad | 我有点难过 | `digit_count_unsupported`（被路由成 count_char） |
| ood_identity | 介绍一下你自己 | `not_arithmetic_or_register_prompt` |
| ood_joke | 讲个笑话吧 | `not_arithmetic_or_register_prompt` |
| ood_en | How are you? | `invalid_text_length` |
| ood_empty | （空串） | `invalid_text_length` |
| ood_whitespace | （三个空格） | `invalid_text_length` |
| ood_long_capability | 请帮我写一个 Python 快速排序，并解释时间复杂度。 | `route_text_not_whole_word_in_prompt` |
| ood_math_chat | 1+1等于几？ | `digit_count_unsupported` |

**含双引号提示**（wine，未计入 22 条）：`How many "r" are in strawberry?` → `strawberry 里有 3 个字母 r。`（证明批处理 JSONL 路径保留状态 JSON 双引号；详见 §3 第 5 步）。

### 5.2 自检 11 项（Linux 与 wine 均 11/11）

`h5s_count_strawberry_r`, `h5r_route_strawberry`, `h5s_register_7plus5_mod16`, `h5r_route_arith_mod16`, `h2cli_runtime_selfcheck`, `h2cli_h5o_model_selfcheck`, `h5o_formats_state_strawberry_3`, `pipeline_count_strawberry`, `pipeline_arith_3plus4_mod16`, `gate_rejects_non_narrow_prompts`（6 个拒绝提示）, `rejections_never_invoke_h5o`。

## 6. 未验证项与已知限制

1. **未在真实 Windows 7 SP1 / 8 / 10 / 11 上运行**；全部 Windows 侧结论来自 wine 11.0。交付前应在真实 Win7 SP1 x64（最好另加 Win10/11 x64）执行 `H5Win.exe --selfcheck` 与 `test/cases_narrow.json` 用例。
2. **未在裸 Win7 SP1（未打更新）上验证**；JRE 自带 UCRT 相关 DLL，但系统级依赖仍建议目标机安装 SP1 及常规更新。
3. 仅 x64；未构建 x86/ARM64。
4. 仅支持 `count_char` 与模 16 `register`/`arith`；不支持数字计数、IR 栈任务、H5-M、代码生成、自由聊天；门控保守，可能拒绝边界上本可回答的提示（一律“不知道”）。
5. H5-O 是 4.94M 参数状态格式化器，偶发措辞异常（如 `trap_stob` 省略主语）或退化输出；退化/失败时本地回退“不知道”，不暴露坏输出。
6. 未做代码签名；未做大规模并发/长时间稳定性测试；未测内存/CPU 下限。
7. wine 的 Java 8 管道 stdin 有兼容问题（交互模式在 wine 下需用文件重定向验证）；真实 Windows 的管道/控制台行为未验证。
8. 未使用、未下载 1.5B 代码模型；未改动 H5 模型权重与 APK。

## 7. 构建与复现

### 7.1 准备

```bash
cd /home/ship-2057/dsh-space/tai/H5/win
./scripts/fetch_deps.sh   # 下载并校验 go1.20.14 与 Liberica JRE 8u502+9（已有缓存会校验复用）
```

`fetch_deps.sh` 校验：Go `ff445e48...f9c44`；Liberica zip SHA-256 `a45a7c61...3d48b`、SHA-1 `07e6bb32...8a24`。源码快照在 `src/upstream/`（来自 204 `/ship-ai/Hydrogen/h2/runtime` 与 `/ship-ai/Hydrogen/h2/memory/go/h2mem`）；脚本在快照缺失时才会尝试从 204 rsync。

### 7.2 构建

```bash
./scripts/build.sh
```

步骤：
1. 复制源码到 `src/build/`，仅将 `runtime/go.mod` 与 `h2mem/go.mod` 的 `go 1.22` 改为 `go 1.20`（diff 见 `logs/source_diff_*.txt`）；用 Go 1.20.14 交叉编译 `h2cli.exe`；
2. 编译 `src/launcher` 得到 `H5Win.exe`；
3. 用 `javac --release 8` 编译 H5R/H5S/H5Bundle/H5Win 并打 `h5win.jar`（`Main-Class: org.hydrogen.h5.H5Win`）；
4. 组装 `dist/H5Win/`（EXE、jar、模型、h2cli.exe、Liberica JRE、许可证、bat、README）；
5. 生成包内 `hashes.sha256`、`dist/H5Win-1.0.0-win7-x64.zip` 及 `.sha256`、顶层 `hashes.sha256`。

默认 `JAVAC=/home/ship-2057/android-toolchain/jdk17/bin/javac`，可用环境变量覆盖；`H5_ROOT` 默认指向 `H5/`（读取 `android_v2/app/assets/models` 与 `o3/h5_o_v3_chat.h2m`）。

### 7.3 wine 复测

```bash
export WINEPREFIX=$HOME/.wine   # 任意已初始化的 win64 prefix；避免首次 wineboot 初始化卡住
./scripts/test_wine.sh
```

注：本机新建 WINEPREFIX 时 `wineboot --init` 在本容器内卡在 setupapi（超过 4 分钟），因此测试复用已有的 `~/.wine`（win64 prefix）。这属于本机 wine 环境现象，与交付物无关。

## 8. 哈希

完整清单见 `hashes.sha256`（顶层）与 `dist/H5Win/hashes.sha256`（包内全文件）、`dist/H5Win-1.0.0-win7-x64.zip.sha256`。关键项：

| 文件 | 字节 | SHA-256 |
|---|---|---|
| `dl/go1.20.14.linux-amd64.tar.gz` | 100,448,992 | `ff445e48af27f93f66bd949ae060d97991c83e11289009d311f25426258f9c44` |
| `dl/bellsoft-jre8u502+9-windows-amd64.zip` | 40,043,700 | `a45a7c614cc5ad8f173c8f0a373c070385161ebc99708fc550d94bdd5583d48b`（SHA-1 `07e6bb32864c1559062396c9a1d0227422ff8a24`） |
| `dist/H5Win/H5Win.exe` | 1,629,184 | `7f79ea70b01c19f5c115d02a55ff0cad8a693f9c5eecbd87fb8809dcf392ee0a` |
| `dist/H5Win/runtime/h2cli.exe` | 3,078,144 | `914b80d0f0f91673c00eceda67935a3126247374a69da961b005e8e421682d49` |
| `dist/H5Win/app/h5win.jar` | 见清单 | 见 `hashes.sha256`（每次构建时间戳可能变化） |
| `dist/H5Win/app/models/h5_s_v2.bin` | 2,584,693 | `bfaa0f1f3b18c32c5c40c0d34fed9d41570e2e31e27397d49c523422e5c2a387` |
| `dist/H5Win/app/models/h5_r_v2.bin` | 3,361,748 | `380e27321d37798c0e9ae3c027de1e1a89b1036c1b2462f20195b3ab1468707b` |
| `dist/H5Win/app/models/h5_r_itos.txt` | 3,372 | `427e2df7e62f1e6e1f037ab218d3c8ac05f1b265a3ab89f7eab59de33ce77b6c` |
| `dist/H5Win/app/models/h5_o.h2m` | 19,799,761 | `4c8bf331e28298139d5a93f3dab52b43c709bebdfb92e604e8063732322144e1` |

H5-O 运行时自检给出的 `model_sha256`（header||manifest||weights 的 trailer 哈希）为 `6218652b0910f75b644c950a88c69f6947d1894ab68e4c92ffdb9d372cc6590e`，`model_weights_sha256` 为 `f9fc2652561974fa552e5f05a10ab90c1c01653d12a012f9ee437476a6549a50`。

## 9. 许可证与再分发

- **BellSoft Liberica JRE 8u502+9**：GPLv2 + Classpath Exception；许可证与第三方声明在 `licenses/LICENSE`、`licenses/ASSEMBLY_EXCEPTION`、`licenses/THIRD_PARTY_README`。再分发需随附相应许可证与源码获取方式（<https://bell-sw.com/liberica>）。
- **h2cli 运行时**：上游 `h2` 仓库为 **AGPL-3.0**（`licenses/Hydrogen-H2-AGPL-3.0.txt`），本包内 `h2cli.exe` 由其源码构建，源码快照在 `src/upstream/runtime` 与 `src/upstream/h2mem`，构建脚本可复现；再分发/网络提供服务时需遵守 AGPL 源码提供义务。
- **H5-O v3.2 模型 `h5_o.h2m`**：模型 manifest 标注 `license: AGPL-3.0-or-later`；本包未修改权重。
- **H5-R/H5-S**：自 `H5/android_v2` 原样复制（纯 Java），未改算法/权重；按 H5 项目内部交付约定处理。
- **本交付新增代码**（`H5Win.java`、`src/launcher/main.go`、脚本、测试）：随 H5 项目内部交付；再分发时请与上述许可证要求一并评估。

## 10. 日志索引

| 文件 | 内容 |
|---|---|
| `logs/selfcheck_linux_jre8.json` | Linux JRE8 自检 11/11 |
| `logs/cases_linux_jre8.json` | Linux JRE8 22 条用例结果 |
| `logs/selfcheck_wine.json` | wine 端到端自检 11/11（含环境：Liberica 1.8.0_502 / Windows 10 / amd64） |
| `logs/cases_wine.json` | wine 22 条用例结果 |
| `logs/cases_wine.stdout.txt` | wine 用例控制台输出 |
| `logs/quote_prompt_wine.json` | 含双引号提示的完整 JSON 记录 |
| `logs/interactive_wine.txt` | wine 交互模式（stdin 文件重定向）输出 |
| `logs/parity_linux_vs_wine.json` | Linux 与 wine 22 条输出一致性（identical=true） |
| `logs/h2cli_wine_version.json`, `logs/h2cli_wine_selfcheck.json`, `logs/h2cli_wine_h5o_sample.json` | wine 下独立运行 h2cli.exe 的证据 |
| `logs/build_env.txt`, `logs/build_tool_versions.txt`, `logs/build_*.log`, `logs/source_diff_*.txt` | 构建环境、工具版本、构建日志、源码唯一改动 diff |
| `logs/offline_evidence.txt` | Go 依赖（无网络包）/PE 导入（仅 kernel32.dll）/`go version -m`/JRE 自带 UCRT DLL 等离线与工具链证据 |
| `logs/test_wine_env.txt` | wine 版本与主机信息 |
| `logs/sha256sums_final.txt` | 最终产物哈希快照 |

## 11. 验收建议（真实 Windows）

1. 在 Windows 7 SP1 x64（干净机，无 Java/.NET 预装）解压 `H5Win-1.0.0-win7-x64.zip`；
2. 运行 `H5Win.exe --selfcheck`，期望 `ok=true`、`checks_passed=11/11`，且 `environment.java_version=1.8.0_502`、`java_vendor=BellSoft`；
3. 运行 `H5Win.exe --prompt "单词 strawberry 里面有几个字母 r?"`，期望 `strawberry 里有 3 个字母 r。`；
4. 运行 `H5Win.exe --prompt "你好"`、`H5Win.exe --prompt "1+13有几个数字"`、`H5Win.exe --prompt "展示你的能力"`，均期望 `不知道`，且 `--json` 中 `h5o_ran=false`、`h2cli_calls=0`；
5. 连续测试 50 次以上，观察 `%TEMP%` 无 `h5win_*` 残留；
6. 记录真实 Windows 版本、CPU、内存、是否杀软拦截，并补入测试矩阵。
