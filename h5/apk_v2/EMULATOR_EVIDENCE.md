# H5-Chat narrow-preview — 模拟器证据

- 日期：2026-12-20（CST）
- APK：`hydrogen-h5-chat-narrow-preview.apk`，32,802,071 B，sha256 `be88d0d9b61cbaee26834bd781bc241c91e7a62f2084b5ca4bfc70cca132406c`
- 包：`org.hydrogen.h5` / versionName `0.5-narrow-preview` / versionCode `3` / label `H5-Chat narrow-preview` / minSdk 26 / targetSdk 34 / **零 uses-permission，无 INTERNET** / debug 签名
- 设备：AVD `tesseract_api34`，Android 14 / API 34，x86_64，headless，离线（`airplane_mode_on=1`，无默认网络，`ping 8.8.8.8` → `Network is unreachable`）
- 干净安装（先 `adb uninstall org.hydrogen.h5`）；首次启动复制 4 个 assets；logcat 无 `FATAL EXCEPTION`；设备内 `libh2cli.so` sha256 `a000523f7fac7b2c…` 与 APK 内一致
- 汇总：**72/72 checks PASSED**（`emulator_summary.json`）；原始结果 `../android_v2/test_results/`；日志 `evidence_logs/` 与 `../android_v2/logs/`

## 1. 策略断言（72 项中的核心）

- 全部 21 个 autorun 用例 + 5 个 UI + 2 个消融中：**没有任何用例产生 `state=chat`**。
- **H5-O 只在通过闸门的 count_char / arith / register 状态上被调用**：所有 `h5o_called=true` 的用例其 `state_task ∈ {count_char, arith, register}` 且 `state_json` 以对应 `{"task":"..."}` 开头、`h5o_question` 非空；abstain 用例 `h5o=null`、`h5o_question=""`。
- **所有闸门拒绝用例**：`state_task="abstain"`、`state_json={"task":"abstain","reason":...,"verified":false}`、`h5s_ran=false`、`h5s_ms=0`、`h5o_called=false`、`h5o=null`、`final_text` 含本地「**我不知道**」；无任何 H5-O 输出。
- 自检：**8/8**（`h5s_count_strawberry_r`、`h5r_route_strawberry`、`h5s_register_7plus5_mod16`、`h5r_route_arith_mod16`、`h2cli_selfcheck_h5o_only` (17/17)、`h5o_formats_state_strawberry_3`、`gate_rejects_digit_count`、`gate_rejects_ood_capability_code`）；自检中不再有「无 [STATE] 调 H5-O」项。
- 构建：30/30 项构建检查通过（含「源码无 chat state」「无 state_drop/adapter」「有 LOCAL_UNKNOWN / 我不知道」、零权限、无 INTERNET、无 h2mi、资产 sha 匹配）。

## 2. Autorun 用例（21 项，真实 APK：Java H5-R/H5-S + libh2cli H5-O）

| 用例 | 输入 | H5-R 路由 | 闸门 | H5-S | H5-O | 输出 | 耗时 R/S/O (ms) |
|---|---|---|---|---|---|---|---|
| strawberry | 单词 strawberry 里面有几个字母 r? | count_char\|strawberry\|r | 通过 | count=3 ✓ | 调用 | strawberry 里有 3 个字母 r。 | 837 / 1381 / 728 |
| strawberry_en | How many times does the letter r appear in the word strawberry? | count_char\|strawberry\|r | 通过 | count=3 ✓ | 调用 | strawberry 里有 3 个字母 r。 | 654 / 1254 / 935 |
| count_mississippi | 在单词 mississippi 中，字母 s 出现了几次？ | count_char\|mississippi\|s | 通过 | count=4 ✓ | 调用 | mississippi 里有 4 个字母 s。 | 732 / 1203 / 834 |
| arith_r0_zh | 初始时 R0=3，其他寄存器都是 0。依次执行：加上 4。求 R0 的值（模 16）。 | register\|init=0…\|program=[0,0,3;1,0,4] | 通过 | r0=7 ✓ | 调用 | 执行后最终结果 r0 = 7。 | 849 / 418 / 1253 |
| arith_en | Compute the result modulo 16: start with 7, then add 5. | register\|init=0…\|program=[0,0,7;1,0,5] | 通过 | r0=12 ✓ | 调用 | 执行后最终结果 r0 = 12。 | 565 / 155 / 1847 |
| arith_zh_k2 | 初始时 R0=7，其他寄存器都是 0。依次执行：加上 5。求 R0 的值（模 16）。 | register\|init=0…\|program=[0,0,7;1,0,5] | 通过 | r0=12 ✓ | 调用 | 执行后最终结果 r0 = 12。 | 832 / 259 / 1800 |
| register_en | R0=2, R1=3, R2=9, R3=12, R4=9, R5=7, R6=11, R7=0. … | register\|init=2,3,9,12,9,7,11,0\|program=[1,0,9;1,2,15;2,3,5;3,1,7] | 通过 | regs=[11,12,8,9,9,7,11,0] ✓ | 调用 | 执行后最终结果 r0 = 11。 | 1898 / 147 / 1972 |
| **trap_stob** | stobrrrrrrr有几个r | count_char\|stobrrrrrrr\|r | 通过（完整词） | count=7 ✓（truth=7） | 调用 | 「 里有 7 个字母 r。」（答案 7；subject 省略） | 676 / 1343 / 1140 |
| **trap_str_m** | strrrrrrrrrrrrr有几个m | count_char\|trrrrrrrrrrrrr\|m | **拒绝** route_text_not_whole_word_in_prompt | 未运行 | 未调用 | 本地「我不知道…」 | 809 / 0 / 0 |
| **trap_digit_count** | 1+13有几个数字 | count_char\|1+\|1 | **拒绝** digit_count_unsupported | 未运行 | 未调用 | 本地「我不知道…」 | 564 / 0 / 0 |
| **trap_capability** | 展示你的能力 | register\|init=0…\|program=[0,0,0] | **拒绝** not_arithmetic_or_register_prompt | 未运行 | 未调用 | 本地「我不知道…」 | 592 / 0 / 0 |
| **trap_code** | 编写GO语言微服务 | register\|init=0…\|program=[0,0,0] | **拒绝** not_arithmetic_or_register_prompt | 未运行 | 未调用 | 本地「我不知道…」 | 692 / 0 / 0 |
| ood_hello | 你好 | register\|…\|program=[0,0,0] | 拒绝 | 未运行 | 未调用 | 本地「我不知道…」 | 478 / 0 / 0 |
| ood_tired | 今天好累啊 | register\|…\|program=[0,2,0] | 拒绝 | 未运行 | 未调用 | 本地「我不知道…」 | 514 / 0 / 0 |
| ood_sad | 我有点难过 | count_char\|ee\|8 | 拒绝（digit_count_unsupported，target=8） | 未运行 | 未调用 | 本地「我不知道…」 | 392 / 0 / 0 |
| ood_identity | 介绍一下你自己 | register\|…\|program=[0,0,0] | 拒绝 | 未运行 | 未调用 | 本地「我不知道…」 | 452 / 0 / 0 |
| ood_joke | 讲个笑话吧 | register\|…\|program=[0,0,0] | 拒绝 | 未运行 | 未调用 | 本地「我不知道…」 | 505 / 0 / 0 |
| ood_en | How are you? | count_char\|e\|1 | 拒绝（invalid_text_length） | 未运行 | 未调用 | 本地「我不知道…」 | 282 / 0 / 0 |
| ablate_h5s_off | 单词 strawberry 里面有几个字母 r?（消融） | count_char\|strawberry\|r | 通过 | state_zero → 0 ✗（truth 3） | 调用（[STATE] count, answer 0） | strawberry 里有 0 个字母 r。 | 516 / 1 / 1775 |
| ablate_route_off | 同上（消融） | 无（off） | route_off | 未运行 | 未调用 | 本地「我不知道…」 | 0 / 0 / 0 |
| selfcheck | — | — | — | — | — | 8/8 | 4.9 s |

> 本地安全文案全文（abstain 时唯一输出，不经过 H5-O）：  
> 「我不知道。这个问题不在 H5-Chat narrow-preview 的能力范围内：它只做字符计数和模 16 寄存器/算术计算，其他问题不作答、不猜测。」

## 3. 真实 UI 测试（截图在 `screenshots/`）

| 测试 | 方式 | 结果 | 截图 |
|---|---|---|---|
| 真实键入英文（OOD） | `adb shell input text "Hello%sH5"` → 点「发送」（1.6 s） | `Hello H5`；本地「我不知道…」；H5-S 未运行、H5-O 未调用 | `narrow_ui_typed_en.png` |
| 草莓计数 | `am start --es prefill "单词 strawberry 里面有几个字母 r?"` → 点「发送」（3.1 s） | H5-R count_char\|strawberry\|r；H5-S count=3 ✓；H5-O「strawberry 里有 3 个字母 r。」 | `narrow_ui_strawberry.png` |
| 算术 | prefill「初始时 R0=7，其他寄存器都是 0。依次执行：加上 5。求 R0 的值（模 16）。」→ 发送（3.1 s） | route register\|init=0…\|program=[0,0,7;1,0,5]；H5-S r0=12 ✓；H5-O「执行后最终结果 r0 = 12。」 | `narrow_ui_arith.png` |
| OOD 聊天 | prefill「你好」→ 发送（1.6 s） | 本地「我不知道…」；状态 `abstain`；耗时行「H5-S 未运行 · H5-O 未调用」 | `narrow_ui_ood.png` |
| 截图陷阱 | prefill「1+13有几个数字」→ 发送（1.6 s） | 本地「我不知道…」；气泡 meta 显示 `H5-R: count_char|1+|1 · 闸门: rejected (digit_count_unsupported) · H5-S: 未运行 · H5-O: 未调用`；状态 `{"task":"abstain","reason":"digit_count_unsupported","verified":false}` | `narrow_ui_trap.png` |
| 自检按钮 | 点「自检」→ 等待（3.1 s） | 8/8 通过 | `narrow_ui_selfcheck.png` |
| 主页 | 冷启动 | 标题 `H5-Chat narrow-preview`，说明域外本地说「不知道」、无聊天/无代码模型 | `narrow_ui_home.png` |

## 4. 主机 parity

- **25/25**（20 autorun + 5 UI，另 selfcheck）：模拟器的 `src_ids`、`route_tokens`、`route`、`state_json`、`state_task`、`h5s_ran`、`h5o_called`、`final_text`、H5-O `text`/`n_generated` 与主机（同 Java H5-R/H5-S + Linux h2cli）逐位一致；abstain 用例主机同样不调用 H5-O（host h5o = null）。
- **Java vs PyTorch**：H5-R primary final 官方 `h5r_v2_refs.json` 8/8；H5-S seed 20261219 full 官方 `ref_dump.json` 12/12（全部 verified=true）；`torch_parity.json` 20/20 OK。
- 模型字节与冻结的 v2 相同（H5-O `4c8bf331…`、H5-S `bfaa0f1f…`、H5-R `380e2732…`、itos `427e2df7…`）。

## 5. 诚实结论与限制

- 这是 **narrow-preview**：仅字符计数 + 模 16 寄存器/算术；不是通用聊天，不含代码模型；域外/闸门拒绝/校验失败 = 本地「我不知道」，不调用 H5-S/H5-O。
- 5 个截图陷阱：**4 个 abstain**（strrr…丢首字母被 word-boundary 拒绝；1+13 数字计数不支持被拒绝；展示能力/编写代码域外被拒绝）；**stobrrrrrrr 算出 7**（H5-O 省略 subject，但答案 7 正确、状态含完整 text）。
- 旧 6 个聊天用例全部 abstain（不再出现「的值为 12。」「快走或慢跑…」「里，字母…」等聊天乱答）。
- `strrrrrrrrrrrrr有几个m` 的诚实结果是「我不知道」而非 0（H5-R 仍丢首字母；本版不修模型、不绕过 H5-R 做本地解析）。
- H5-S 为 3-seed 中最佳 seed 20261219（同生成器合成评测；IR 未接入 UI 路由）；H5-R 对重复字符/数字计数/域外不可靠，由闸门兜底。
- 72/72 为构建者自测 + 主机 parity + 陷阱回归，不是独立盲测；无真实设备/arm64/API26–33/能耗/温控/NPU 数据（UNRUN）；单轮、CPU、greedy。

## 6. 复现

```bash
cd /home/ship-2057/dsh-space/tai
H5/android_v2/scripts/build_h5_apk.sh
python3 H5/android_v2/scripts/run_v2_emulator_test.py   # 需 tesseract_api34 已启动
python3 H5/android_v2/scripts/host_torch_parity.py --r-ckpt H5/android_v2/work/ckpt/h5r_v2_aug_final.pt --s-ckpt H5/android_v2/work/ckpt/h5s_full.pt --cases H5/android_v2/scripts/v2_cases.json --out H5/android_v2/test_results/host/torch_parity.json
```
