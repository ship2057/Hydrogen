# Hydrogen H2-hotfixed v0.2.1 (Experimental, PARTIAL PASS)

> 这是 H2-hotfixed 修复轮实验发布：PARTIAL PASS；**不是 strict identity 已达标**。

## 验证结论

- **PARTIAL PASS**（独立 verifier；14 gates；**0 个未披露阻塞 FAIL**）。
- **strict identity（eval-agent 官方 held-out 268，max_new=96）**：hc **76.87%**、base **73.51%**、hc_rand **82.46%**、nomem 61.19%；H2 对照 25.37/29.10/20.90%。**strict 下仅 hc_rand 过 80；hc/base 未达**。
- 宽松/llm harness（仅敏感性，不作官方）：hc 85.45%、base 86.57%、hc_rand 82.84%；loose keyword base/hc 84.70%；runtime Go h2cli（max_new=64）hc **79.85%**。**strict 未过 80 的问题未修复，禁止写成 strict 达标。**
- 原因：refusal/boundary 长回答重复循环，96-token 截断导致拒绝召回下降；max_new=160 与 loose/llm harness 才过 80。

## 已成立

- RAG/记忆/压缩消融成立：hc RAG-off identity 32.46%、random 66.42%、summary 78.73%、broken 66.79%；RAG 因果（nomem 61.19 vs hc 76.87 strict）；记忆检索 ALL hit@1/5/10 66.39/86.99/91.50%，MRR 74.82，泄漏 19/19 PASS；canonical index 3,445 docs / 2,620,491 B sha 9c46cb9e…。
- 代码 prompt-heldout 单测 >0（H2 0%）：PH pass-all hc 18.5% / base 17.0% / hc_rand 21.0%；**function-disjoint 0%**；**IR 退化**（hc valid 95.53% 但 intent 57.54%、field 56.97%，H2 hc 65.92/67.55）；**memory_eval LLM 0%**。
- 46 行真实并行试吃（32 LLM + 14 image；44 completed + 2 early_stop）；OOM 11 条归档；hotfixed 最佳 t16_mix_small_ref val 3.102；全表最低 g3_cro_0046 2.600（base-data）；图像 trial 均 < H2 r2（canonical 仍 H2 r2 18.2107）。
- 端侧：APK 106,063,264 B sha 0d130c18… 零权限/无 INTERNET；模拟器 7/7 与 host 一致；Orange Pi AIPro aarch64 实机 selfcheck 25/25；H1 图像 PNG 一致；NPU 因无 CANN **UNRUN**；无 Python/PyTorch；0.75GB 内。
- 教师数据 2,438 行（identity 1,514，含 boundary 233 + refusal 100；IR 376；code 400；memory 120；long 28）+ lead 49 + synth 1,587 + eval 669 + code_eval 350 = 5,093 行；**主数据 2,438 < 5k–7k 目标**；6 条 eval prompt 嵌入 12 条 data_raw train prompt（无精确重复）；4+3 重复已删除。

## UNRUN

100k+ 数据、350 t/s、MTP、>2048 ctx、真实 Android 手机/arm64-v8a/API26–33、Orange Pi NPU 卸载、能耗/热/长稳、人工盲评、图像 trial 的 LPIPS/CLIP、完整 host runtime code、教师全量 refs、通用聊天/代码 SOTA。

## 资产与许可证

- 代码/文档：本仓库 `h2-hotfixed/`；APK（Release 资产，**尚未上传**）：`/home/ship-2057/项目-未知/Hydrogen/h2-hotfixed/android/dist/hydrogen-h2-hotfixed-debug.apk`（106,063,264 B，sha 0d130c18…）。
- **AGPL-3.0**；闭源商用需商业授权。教师 Qwen4-35B 仅作数据源，权重不打包/不微调；端侧无 PyTorch/Python/在线 API。

## 发布状态

- `main` 已 push，tag `v0.2.1-h2-hotfixed` 已 push。
- **GitHub Release/Prerelease 未创建**：当前环境无 `gh`、无 `GITHUB_TOKEN`、无 HTTPS 凭据；未认证 API POST 返回 401。需维护者在 GitHub 网页用本文件正文创建 Pre-release 并上传 APK（或提供 token 后重试）。
