# H2-hotfixed3 — 环境与发布状态（env/REPORT.md）

- 工作区 `/ship-ai/Hydrogen/h2-hotfixed3/`（hotfixed2 基线 2.6G + 归档 data/teacher_baseline_hotfixed2、memory/index_baseline_hotfixed2、results/baseline_hotfixed2）；不覆盖 H1/H2/H2-hotfixed/H2-hotfixed2。
- 教师机 `192.168.2.198`（ship；仅运行；密码不入库/日志）；教师重启 PID 621857 用于数据；数据冻结 08:00:38Z 后停止（08:01Z）；无新教师 refs；eval 复用缓存 120。
- 新数据 7,708（train 6,647/val 552/test 509）：identity 2,661 不补、dialogue 443、IR 1,773、code 1,604、memory 957、long 270（timebox），lead 47、code_fd 850、synth 1,587；containment 0；新索引 h2_hotfixed3_rag_raw 7,814,388 B sha fe6ab3c1…（8,648 docs）；summary f7840f8c、broken 0a8e864c；h2mem df675162 未变。
- Balanced=hc 08c9401a；预注册 composite hc .610136 > base .596998 > hc_rand .590104；+exec .617939/.602398/.597907；lead-bucket hc .70412；rules_agree=true；nomem 排除；评分 bug（PH pass_all 0→test_pass_rate；Memory None→0）与 copy hc→base→hc 已披露。
- 结果：IR 97.21/93.85 > H2；PH 98.5/98.5；FD raw 0→exec 8.67%；dialogue 62.50 FAIL（v3 回退 h3 72.32/old 75.0）；memory RAG-on 0 FAIL（nomem JSON 100/sel 50.9%/answer 9.1%，RAG-off 反升）；identity 独立 v4 87.69；Balanced identity 86.94 separate。
- 试吃 222（122 旧 + 100 新；0 evo）；APK 106,886,570 B sha 9238366f（org.hydrogen.h2.hotfix3；内嵌 hc+fe6ab3c1+h1；零权限）；emulator 7/7；Go hc 86.94/base 87.31；Orange Pi PASS（28.20ms/t4、43.41/t1；NPU UNRUN）；真机 Android/NPU/能耗/盲评 UNRUN。
- 独立 verify：verify/REPORT.md 37,303 B sha 20eb3dee…；final_hashes_hotfixed3 9954567a…；PARTIAL PASS；protected h2hf2/h2hf1/H2/teacher/shared 未改。
- **GitHub**：H2-hotfixed2 已 push main `9613e8e`+docs `789fcb2`，tag `v0.2.2-h2-hotfixed2`→`9613e8e`；**Release/Pre-release 未创建**（无 gh/token；POST 401；GET tag release 404；APK 未上传）。H2-hotfixed3 **未 push GitHub**（本轮仅本地/远程交付）。
