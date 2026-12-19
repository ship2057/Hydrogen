# infer_go — Hydrogen H1 离线推理壳（纯 Go，无 net）

H1 的端侧推理实现：`h1cli` 读取自描述模型 `.h1m`，执行 tokenizer → 文本编码器 → 内容寻址记忆检索/配对/canvas 融合 → 压缩（或 raw 上下文）→ 超立方体执行 → patch 解码 → PNG。纯 Go 标准库，无 CGO（Linux/arm64）、无 `net/*`、无 PyTorch/Python 运行时。

## 1. 布局

- `h1/model.go`：`.h1m` header/manifest/vocab/权重加载与严格校验；tokenizer（与 `train_export/vocab.py` 逐规则一致）；selfcheck 基础。
- `h1/forward.go`：float32 前向（文本 Transformer、检索/配对/canvas、压缩/raw、超立方体同步执行、解码）、所有消融干预、debug 输出。
- `cmd/h1cli/main.go`：CLI（生成/selfcheck/bench/list-vocab/debug）。
- `scripts/build.sh`：构建 Linux amd64 静态、Android arm64 PIE（CGO=0）、Android x86_64 PIE（NDK r26d cgo）；末尾 `go list -deps` 检查无 `net/*`。
- `models/h1_128.h1m`、`models/h1_256.h1m`、`models/manifest.json`：冻结模型 + 资产清单（`file_sha256`/`content_sha256`/bytes/params）。
- `bin/`：`h1cli-linux-amd64`、`h1cli-android-arm64`、`h1cli-android-x86_64`。

## 2. 模型配置（冻结）

| 项 | 128 | 256 |
|---|---:|---:|
| res / cells / patch | 128 / 16×16 / 8 | 256 / 32×32 / 8 |
| D / T / d_h | 8 / 4 / 48 | 10 / 4 / 48 |
| active local dims | {0,1,4,5} | {0,1,5,6} |
| d_model / layers / heads / ffn | 128 / 4 / 4 / 256 | 同左 |
| d_key / z_dim / raw_dim | 64 / 256 / 4096 | 同左 |
| slots / queries / topk | 48 / 8 / 2 | 同左 |
| params (full) | 1,920,485 | 同量级 |

状态字节：memory=61,440 B；compressed=z 1,024 + canvas 2,816 = 3,840 B；raw=4,096×4 + 2,816 = 19,200 B。

## 3. 构建

```bash
cd hydrogen_h1/infer_go
bash scripts/build.sh
# 等价：CGO_ENABLED=0 go build -trimpath -ldflags='-s -w' -o bin/h1cli-linux-amd64 ./cmd/h1cli
```

Android arm64：`CGO_ENABLED=0 GOOS=android GOARCH=arm64 go build -buildmode=pie -trimpath -ldflags='-s -w'`。
Android x86_64：`CGO_ENABLED=1 GOOS=android GOARCH=amd64 CC=$NDK/.../x86_64-linux-android26-clang go build -buildmode=pie ...`。

## 4. CLI

```bash
./bin/h1cli-linux-amd64 -model models/h1_128.h1m -prompt "红色圆形在蓝色背景上" -out out.png -json
./bin/h1cli-linux-amd64 -model models/h1_256.h1m -prompt "two blue stars" -out out256.png -json -debug
./bin/h1cli-linux-amd64 -model models/h1_128.h1m -selfcheck -json
./bin/h1cli-linux-amd64 -model models/h1_128.h1m -prompt "红色圆形" -bench -reps 20 -warmup 3 -json
./bin/h1cli-linux-amd64 -model models/h1_128.h1m -list-vocab -json
```

参数：`-model`（必填）、`-prompt`、`-out`（默认 `h1_<res>.png`）、`-json`、`-debug`、`-selfcheck`、`-bench`（`-reps` 默认 20、`-warmup` 默认 3；prompt 默认 `红色圆形`）、`-seed`（默认 0，仅消融 RNG）、`-ablate`（默认 none）、`-list-vocab`。

### 4.1 错误与边界

- 空/空白 prompt、词表外内容（无 shape 词，如 猫/hello）、仅有颜色无形状、未知 ablate、坏模型 → `{"ok":false,"error":"..."}` exit 1，不写 PNG。
- 词表内概念词任意短组合/同义词可用（中英）；prompt >16 token 截断；复杂句/未见概念能力有限，失败如实报。
- 生成对 `(model, prompt, ablate, seed)` 确定；`-debug` 不改变 PNG/数值。

### 4.2 生成 JSON 字段

`ok, prompt, tokens:[{id,text,kind}], size, res, variant, ablate, seed, model_sha256 (content/trailer), model_file_sha256 (whole file), model_bytes, params, state:{memory_bytes,compressed_bytes,raw_bytes,z_dim,canvas_floats,raw_floats,tokens,queries}, ms_generate, ms_forward, ms_clamp, ms_png, ms_total, png_bytes, out, peak_rss_kb, vm_rss_kb, threads, gomaxprocs, process_ms`。

`-debug` 追加：
- `retrieval:{queries:[{qi,token_index,token,q:[64],top:[{slot,cosine,weight},...]}], count}`：仅实际 Q 个内容查询；`q` 为 q_proj 输出（余弦用 L2 归一化）；`top` 为 top-2；`weight=softmax(cos/0.1)`（top-2 上）。
- `pairing:[{token_index,token,obj_slot,obj_prob:[2],is_bg,bg_prob:[2]}]`：模型预测（非消融后的有效分配；消融见 `ablate`）。
- `layout:{class:int,name:"center"|"left"|"right"|"pair"|"two",probs:[5]}`：布局头预测（由 `c`）；用于 canvas 放置（left dx=-1；right dx=+2；pair obj0 -1 / obj1 +2；two 复制 obj0 到 -1/+2）。
- `routing:{steps:[{t,dim_weights:[D],rot_weights:[D],effective:[D],active:[2]}]}`：effective 为 q/r 循环卷积后的有效邻域权重；active 为 effective 的 top-2 维。
- `canvas:[704]`（planar：ch0..2 obj0 RGB、ch3 obj0 mask、ch4..6 obj1 RGB、ch7 mask、ch8..10 bg RGB，各 8×8 行主序）；`canvas_sha256` = 该 704 个 float32 小端字节的 SHA256。

### 4.3 selfcheck / bench

- `-selfcheck`：`{ok, model:{path,file_sha256,content_sha256,model_sha256,model_file_sha256,bytes,model_bytes,params,variant,res,vocab_sha256,weights_sha256,tensors,config}, checks:[{name,ok,detail}...], offline:{network_imports:false,outbound_network_code:false,listener:false}, memory:{mem_available_kb,vm_rss_kb,vm_hwm_kb}, threads, gomaxprocs, go_version, platform, process_ms}`；任一检查失败 exit 1。
- `-bench`：`{ok,prompt,size,reps,warmup,cold_first_ms,gen_ms:{median,p95,mean,min,max},forward_ms:{...},total_ms:{...},peak_rss_kb,threads,gomaxprocs,model_sha256,model_file_sha256,model_bytes,params,png_bytes,state}`。`gen_ms` = tokenize+forward+clamp；`forward_ms` = Forward 内部（tokenize+网络+解码+clamp）；`total_ms` = gen+PNG 编码。

## 5. 数值与训练一致性（重要）

- **同步超立方体更新**：每步所有单元从 `X_t` 读取、写入 `X_{t+1}`（先复制 oldX 再聚合）；禁止原地顺序更新。
- **8 查询槽证据**：raw 上下文固定 8 槽；实际内容查询占前 Q 个；未用槽（qi≥Q）使用 token 位置 0 的隐藏态 `H[0]` 做同样的 top-2 检索并填入证据（与 PyTorch 训练一致）；canvas/配对/debug 仅实际 Q 个查询。
- **planar canvas 融合**：`wv` 为 [mask,R,G,B] planar（各 8×8）；颜色平均按 `c[kc*64+x]`，不是 interleaved。
- 与 PyTorch 参考的像素差目标：≤2/255，>99.9% 像素 ≤1 LSB（见 verify/REPORT.md）。

## 6. 消融干预（Go 参考实现；`-ablate`）

| ablate | 行为 |
|---|---|
| `none` | 正常 |
| `no_exec` | 跳过超立方体执行循环，直接解码 X0 |
| `random_routing` | 每步用 `SplitMix64(seed ^ 0xBADF00D ^ (t*7919+17))` 在 local_dims 上生成指数随机 q/r（softmax 归一） |
| `fixed_routing` | q=onehot(local_dims[t mod 4])，r=onehot(local_dims[0]) → effective onehot(local_dims[t mod 4]) |
| `sparse` | effective 保留 top-2 维并重归一（全模型为 dense 权重；若已 one-hot 则等价） |
| `no_memory` | 跳过检索/配对/canvas（canvas=默认、证据=0） |
| `random_retrieval` | 每查询（含填充槽）用 `SplitMix64(seed ^ 0xA11CE ^ (qi*131+7))` 替换 2 个槽（`next()%48`），重算 cos 与 weights |
| `broken_compress` | ctx 置零（full: z=0；no_comp: raw=0） |
| `no_pair` | 所有内容 token → obj0、非背景 |
| `shuffled_pair` | 实际 Q 个查询的 obj/bg 分配循环右移 1 |
| `fixed_pair` | 形状按序→obj0,obj1；颜色按序→obj0,obj1；永不为背景 |
| `permute_memory` | 键/值一致置换：`SplitMix64(seed ^ 0x5EED1234)` Fisher-Yates，`new[i]=old[perm[i]]` |

训练变体（`variant` in manifest）：`full`、`no_mem`（无检索/canvas/配对，仅文本条件+超立方体）、`no_comp`（raw 直读，无 z 瓶颈）、`mlp_only`（无超立方体消息，T 步逐单元 MLP）。

## 7. 离线与自检

- 依赖图无 `net`/`net/http`；CLI 无 socket/listen/connect 代码；strace 证据见 `results/offline/` 与 Android 证据。
- selfcheck 校验 trailer/文件双 hash、tensor 布局、全部权重有限、参数计数、config/vocab、内存/线程/离线声明。
- Android APK 零权限、无 INTERNET；原生库从同一 Go 源码构建，见 `android/README.md`。
