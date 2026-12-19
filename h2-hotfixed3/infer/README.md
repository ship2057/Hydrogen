# Hydrogen H2-hotfixed — Go end-side runtime (h2cli)

> **H2-hotfixed 更新（本目录）**：在 H2 运行时基础上增加 hotfixed 模型 + RAG 索引 + 检索消融：
> - 模型：models/tinyllm_hotfix_{hc,base,hc_rand,nomem}.h2m（21.37M backbone / +86.5K refiner；max_seq=1024，manifest 驱动；W(u) IR；tokenizer 来自 manifest）。
> - RAG 索引：memory/index/h2_rag_raw_llm.h2mi（训练-only；K=3, C=600；template 默认）。RAG 默认开启：传 -mem-index 即检索+注入；-no-mem-context 关闭（no_memory 消融）；-mem-mode random 随机检索消融；compressed/broken 索引用于压缩消融。
> - RAG 注入以 llm_train/rag.py 为契约（与 Go mem.Result.Context 字节一致）：template "Context:\\n[context]\\n\\nQuestion: {prompt}\\nAnswer:"；per-hit "[i] <path> — <symbol>: <snippet>"（symbol 为空则无前缀）；used 按字节累计、超 C 时按 rune 截断、"[i] " 前缀不计入；hits 为空则退化为 plain prompt。
> - 新增脚本：scripts/hotfix_parity.py（RAG on/off parity vs infer_ref.py，含 RAG prompt 参考对比）、scripts/rag_prompt_parity.py、scripts/hotfix_eval.py（identity/IR/code/dialogue；rag_on/off/random/summary/broken/nomem）、scripts/run_hotfix_evals.sh、scripts/orange_pi_run.py + pi_time.py（Orange Pi AIPro 真机）、scripts/gen_arm64_readme.py、scripts/collect_hotfix_evidence.py（聚合 results/runtime）；eval_lib/ 为 h2_base 评分 rubric。
> - 新增产物：bin/h2cli-linux-arm64（静态 aarch64，Orange Pi）、bin/h1cli-linux-arm64（H1 引擎 arm64，用于 Orange Pi 图像派发）；bin/h2cli-android-x86_64/arm64；android/ 下新 APK org.hydrogen.h2.hotfix（hydrogen-h2-hotfixed-debug.apk，零权限，内嵌 tinyllm_hotfix_hc.h2m + h2_rag_raw_llm.h2mi + h1_128.h1m）。
> - max_seq：截断预算 = max_seq - 128；生成长度上限 = min(max_new, max_seq - len(prompt_ids))；1024 时预算 896。
> - 证据：results/runtime/**（host/emulator/eval/parity）与 results/arm64/**（Orange Pi）；UNRUN：真机 Android、arm64 Android 运行时、API26-33、NPU offload（Orange Pi 310B4 无 CANN/torch/go）、能耗/温控、非 greedy 逐位一致、MediaStore。

# Hydrogen H2 — Go end-side runtime (h2cli)

纯 Go stdlib（go 1.22）实现的 H2 端侧运行时：H2M1 tiny-LLM 推理（含 hypercube refiner）、h2mem 检索（in-process）、
H1 图像派发（复用 H1 引擎/模型，H2 keeps H1 images）。**运行时无 Python/PyTorch、无网络、无监听端口**；CPU only
（NPU/GPU 未实现）。模块：`hydrogen_h2/runtime`（`go.mod` 中 `require hydrogen_h2/mem v0.0.0` +
`replace hydrogen_h2/mem => ../memory/go/h2mem`，即 memory-agent 的纯 Go 包）。

## 目录

- `cmd/h2cli/main.go` — CLI（selfcheck / LLM 生成 / 检索 / 检索增强生成 / H1 图像派发 / 批量 jsonl / bench）
- `internal/h2m` — H2M1 解析与校验（64B header + manifest JSON + f32 weights + 32B sha256 trailer；tensor offset 字节）
- `internal/llm` — byte_bpe tokenizer、causal MHA/RoPE/SwiGLU、hypercube refiner（causal prefix aggregation）
- `internal/mem` — in-process 调用 `hydrogen_h2/mem`（.h2mi）；另含本地 BM25/AST 回退（.jsonl/.h2local）与 h2mem CLI 回退
- `internal/h1img` — H1 图像派发（子进程调用 h1cli + H1 model；解析 PNG/sha/info）
- `scripts/` — build_linux.sh / build_android.sh / offline_evidence.sh / parity.py / collect_evidence.py /
  gen_readme_runtime.py / truncation_test.py
- `bin/` — h2cli-linux-amd64（静态 CGO=0）、h2cli-android-x86_64（NDK cgo PIE）、h2cli-android-arm64（CGO=0 PIE）、
  h1cli-linux-amd64（H1 现成引擎，字节=H1 交付）

## 构建

```bash
./scripts/build_linux.sh      # CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o bin/h2cli-linux-amd64 ./cmd/h2cli
./scripts/build_android.sh    # arm64: CGO=0 -buildmode=pie; x86_64: CGO=1 + NDK r26d clang -buildmode=pie
./scripts/offline_evidence.sh # go list -deps / strace -e trace=network / ldd / readelf
```

Android 构建需要本机 NDK r26d（`ANDROID_NDK_HOME` 可覆盖路径）；linux 构建只需 Go 1.22。h2mem 包位于
`../memory/go/h2mem`（同仓库布局），无需联网下载模块。

## CLI 契约

通用：`-json` 输出单行 JSON；`-dump <file>` 另写文件；错误时 `ok=false` 且 `error` 非空（exit 1）。

```bash
h2cli -selfcheck -json
h2cli -llm-model <tinyllm.h2m> -prompt "<text>" -max-new 128 -json [-threads N] [-temperature T] [-top-k K] [-seed S] [-logits] [-logits-all]
h2cli -llm-model <tinyllm.h2m> -in prompts.jsonl -jsonl-out out.jsonl -max-new 128 [-logits] [-logits-all] [-batch-summary sum.json]
h2cli -llm-model <tinyllm.h2m> -bench [-reps 5] [-warmup 1] [-bench-tokens 32] [-threads 1] -json
h2cli -mem-index <index.h2mi|index.jsonl|corpus_dir> -query "<text>" -topk 5 -json [-mem-mode auto|bm25|ast|hybrid] [-summarize]
h2cli -llm-model <tinyllm.h2m> -mem-index <index> -prompt "<text>" -json     # 检索增强（默认模板，-context-hits 5 -context-chars 1200；-no-mem-context 关闭）
h2cli -image-model <h1_128.h1m> -prompt "<text>" -out <png> -json [-h1cli <h1cli>]           # H1 图像派发
h2cli -in prompts.jsonl -image-model <h1_128.h1m> -image-out-dir <dir> -jsonl-out out.jsonl   # 批量图像派发（rows: {id,prompt,out?}）
h2cli -llm-model <m> -image-model <h1_128.h1m> -prompt "<text>" -out <png> -json [-image-route auto|always|never]  # 组合；auto 按图像 cue
h2cli -mem-build <corpus_dir|corpus.jsonl> -mem-out <out.h2mi|out.h2local> -json   # .h2mi 用 h2mem.Build；否则本地索引
h2cli -version | -list-vocab -llm-model <m> -json
```

### LLM JSON（单条）

`ok, prompt, text, tokens`（= 生成长度内的 greedy/采样 token id 列表，不含 eos）, `token_texts`,
`prompt_token_ids`（= [BOS]+encode，若超长按 SPEC §7 截断）, `n_prompt, n_generated, finish_reason`（`eos`|`max_new`）,
`max_new, temperature, top_k, seed, ms_prefill, ms_decode, ms_total, ms_wall`,
`model`（绝对路径）, `model_file_sha256`（整文件）, `model_sha256`（= sha256(header||manifest||weights) = trailer 内容哈希）,
`model_weights_sha256`（= manifest.weights_sha256）, `model_bytes, params, params_declared, tensors_total,
model_name, variant, family, license, num_layers, d_model, n_heads, n_kv_heads, head_dim, ffn_dim, vocab_size, max_seq,
rope_theta, rope_style, swiglu, norm_eps, tie_embeddings, bos_id, eos_id, pad_id, unk_id, tokenizer, merges`,
`threads, gomaxprocs, vm_hwm_kb, vm_rss_kb`, `refiner`/`refiner_applied`（hypercube 变体：nodes/dim/steps/routing/tau/alpha）,
`augmented_prompt`（检索增强时）, `retrieval`（hits/symbols/routing/latency…）,
`logits_last` + `logits_last_top5`（`-logits`）, `prompt_logits` + `step_logits`（`-logits-all`）,
`error`（失败时）。

### 模型与 tokenizer 约定（与 llm-agent SPEC 一致）

- H2M1：64B header（magic `H2M1`, version=1, manifest_len, weights_len, total_len, dtype=0 f32, reserved 40B）+
  manifest JSON + weights（f32 LE row-major，2D 权重 [out,in]，y=W·x）+ 32B trailer=sha256(header||manifest||weights)。
- 架构：tok_emb[V,d]（tied，无 lm_head）→ N×[RMSNorm→causal MHA(RoPE half-split, theta=10000, scale=1/sqrt(hd))→residual→
  RMSNorm→SwiGLU(gate_up)]→final RMSNorm→logits=h·tok_emb^T；norm 无 bias/无均值。
- Hypercube refiner（`hc`/`hc_rand`）：在 final norm 后按因果前缀聚合（`cum_p/cum_pv`），content=softmax((h·w_r^T)/tau) 或
  random=`rand_route[pos]`；`agg=cum_pv/cum_p`；`s=node_init+agg·w_a^T`；T 步 `m=mean_{nbr} s`，
  `g=silu(s·w_g^T+m·w_m^T)`，`s+=g·w_up^T`；`corr=Σ p_n·s_n`；`h+=alpha·(corr·w_o^T)`；邻居 = xor 2^b（Q_3）。
- Tokenizer byte_bpe：0=pad,1=bos,2=eos,3=unk；4+b=byte b；merge i → 260+i；encode=全局最小 rank、最左优先、每次合并一处（无 pretokenize）；
  decode=展开 merge 后 UTF-8。prompt ids=`[1]+encode(utf8)`。
- **截断（SPEC §7）**：若 prompt ids 长度 > max_seq-128（=384），保留 `[BOS]+最后 383 个 token`（丢头部）；生成长度
  上限 = `min(max_new, max_seq - len(prompt_ids))`。`scripts/truncation_test.py` 对照验证（Go vs infer_ref）。
- 采样：`-temperature 0`（默认）或 `-top-k 1` → greedy argmax（并列取最小 id）；非贪心用 SplitMix64（可复现，但**不与 torch 逐位一致**）；
  greedy 与 infer_ref.py 逐位一致（parity 见 results/runtime/parity_*；实测 max|Δlogit| ~1e-5 @ 512 维 CPU fp32）。

### 检索 JSON

`ok, query, topk, mode, routing{mode,signals}, hits[{doc_id,path,lang,kind,symbol,symbols,snippet,score}], symbols[{name,kind,doc_id,path,line,score}],
latency_ms`（in-process search only）, `ms_total`（整进程 wall）, `index_bytes, index_sha256, engine`（`h2mem_inprocess`）,
`error`。`.h2mi`（文件或含 index.h2mi 的目录）→ in-process `h2mem.Open/Search`；`.jsonl`/语料目录/`.h2local` → 本地 BM25/AST 回退。
`-h2mem` 可指定 h2mem CLI 作回退。

### 图像派发 JSON

`ok, engine:"h1_dispatch", prompt, out, png_path, png_bytes, png_sha256, png_info{width,height,bit_depth,color_type,color_mode,iend_ok},
model, model_sha256, model_file_sha256, h1cli, h1cli_sha256, ms_generate, ms_total, ms_wall, peak_rss_kb, image{{…}},
h1{{h1cli 原始 JSON}}, note`。H2 不重实现 H1 图像数学：子进程调用 `h1cli -model h1_128.h1m -prompt … -out … -json`；
PNG 与直接运行 H1 CLI 字节一致（见 results/runtime/image_dispatch_summary.json / emulator 证据）。`-h1cli` 未指定时按
`H1CLI` 环境变量 / 同目录 h1cli-linux-amd64 / PATH 查找；Android 上 MainActivity 传 `-h1cli <nativeLibraryDir>/libh1cli.so`。

### selfcheck JSON

`ok, app, version, schema, platform, go_version, gomaxprocs, threads, checks[{name,ok,detail}], checks_passed, checks_total,
offline{no_external_modules,network_imports:false,outbound_network_code:false,listener:false,note}, deps, model/mem/image{{…}},
process_ms, vm_hwm_kb, vm_rss_kb`。带 `-llm-model/-mem-index/-image-model` 时追加相应检查（header/trailer/权重 sha/有限性/参数计数/
config/tokenizer/engine/refiner/h2mem open+search probe/h1cli+h1 selfcheck）。offline 声明由 `go list -deps` 与 `strace` 证据支撑
（results/runtime/offline_evidence.txt）。

## 证据与复现

- 最终证据在 `../results/runtime/`（README.md、runtime_summary.csv、parity_*、bench_*、search_*、h2_image_preds/、emulator*、offline_evidence.txt）。
- 重采集：`python3 scripts/collect_evidence.py && python3 scripts/gen_readme_runtime.py`（自动发现 models/tinyllm_{base,hc,hc_rand}.h2m、
  memory/index/h2_index_raw.h2mi、h1_ref/h1_128.h1m；parity 自动使用带 torch 的 Python（`--python` 可指定））。
- 对齐：`python3 scripts/parity.py --h2cli bin/h2cli-linux-amd64 --models ../models/tinyllm_base.h2m,../models/tinyllm_hc.h2m,../models/tinyllm_hc_rand.h2m
  --ref-dir ../llm_from_scratch --out-dir ../results/runtime --max-new 32 --tolerance 1e-2`。

## Android APK

见 `../android/README.md`（org.hydrogen.h2，零权限，无 Gradle；libh2cli.so + libh1cli.so 从 nativeLibraryDir 执行；
models/index 为 assets；模拟器离线证据在 `../results/runtime/emulator*`）。

## UNRUN（如实声明）

- 真机 Android、arm64-v8a 运行时、Android API 26–33、NPU/GPU、能耗/温控、长时间稳定性、非 greedy 采样与 torch 逐位一致：**UNRUN**。
- 对齐验证仅覆盖 greedy argmax（prompt ids / 生成 ids / 逐位置 logits）；测过的模型/索引/二进制哈希以 results/runtime/README.md 为准。
