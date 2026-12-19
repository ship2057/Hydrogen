# train_export — Hydrogen H1 训练 / 数据 / 导出（开发机侧；不进 APK）

本目录只用于开发机训练与导出；端侧只交付 `infer_go/` 的 Go 二进制与 `.h1m` 模型，**不打包 PyTorch/Python**。

## 1. 文件

- `vocab.py`：词表（145 token）与确定性 tokenizer；`infer_go/h1/model.go` 逐规则复现；`data/vocab.json` 为副本。
- `datagen.py`：程序化场景/中英 prompt/128+256 目标生成（6000 train / 300 val / 300 test scenes；12000/600/600 prompts）；26 个 held-out (shape,color) 组合；held-out 模板仅 test；图像 `data/images{128,256}/`；场景 `data/scenes_*.jsonl`。
- `model.py`：H1-MemHyper PyTorch 参考（文本编码器、记忆、配对/layout 头、压缩/raw、超立方体同步执行、patch 解码）。
- `train.py`：训练（full/no_mem/no_comp/mlp_only；128/256；checkpoint/CSV/日志到 `results/runs/` 与 `train_export/checkpoints/`）。
- `export.py`：checkpoint → `.h1m`（64B header + manifest + vocab + float32 weights + trailer；双 hash）+ `infer_go/models/manifest.json`。
- `gen_preds.py`：调用 Go CLI 在 test split 上批量生成 `results/preds/<tag>/` 与 `results/debug/<tag>/`。
- `archive_v0_cells8/`：早期 8×8 单元初版（弃用，仅存档，不交付）。

## 2. 复现命令

```bash
cd hydrogen_h1
# 1) 数据（图像已生成；--no-images 只重写 JSONL；完整重建约 15 min）
cd train_export
python3 datagen.py --out ../data --train-n 6000 --val-n 300 --test-n 300 --workers 6
# 2) 128 主模型（2000 步；CPU ~16 min）
python3 train.py --size 128 --variant full --tag h1_128_full --steps 2000 --batch 32 --threads 6 --lr 1e-3 --min-lr 5e-5 --warmup 150 --val-every 250 --val-n 320 --val-batches 10 --log-every 25 --save-every 500 --seed 20261218
# 3) 256 迁移微调（从 128 best；步数见 runs/h1_256_full.log）
python3 train.py --size 256 --variant full --tag h1_256_full --init-from checkpoints/h1_128_full_best_final.pt --steps 150 --batch 24 --threads 4 --lr 5e-4 --min-lr 2.5e-5 --warmup 30 --val-every 75 --val-n 96 --val-batches 4 --log-every 25 --save-every 75 --seed 20261218  # 实际在 VAL75 后提前停止（75 步）
# 4) 消融训练变体（1000 步；与 full@1000 检查点同预算；可并发）
python3 train.py --size 128 --variant no_mem   --tag h1_128_no_mem   --steps 750 --batch 32 --threads 2 --lr 1e-3 --min-lr 5e-5 --warmup 80 --val-every 250 --val-n 160 --val-batches 5 --log-every 50 --save-every 250
python3 train.py --size 128 --variant no_comp  --tag h1_128_no_comp  --steps 750 --batch 32 --threads 2 --lr 1e-3 --min-lr 5e-5 --warmup 80 --val-every 250 --val-n 160 --val-batches 5 --log-every 50 --save-every 250
python3 train.py --size 128 --variant mlp_only --tag h1_128_mlp_only --steps 750 --batch 32 --threads 2 --lr 1e-3 --min-lr 5e-5 --warmup 80 --val-every 250 --val-n 160 --val-batches 5 --log-every 50 --save-every 250
# 5) 导出
python3 export.py --ckpt checkpoints/h1_128_full_best.pt --out ../infer_go/models/h1_128.h1m --name h1_128 --assets-manifest ../infer_go/models/manifest.json --merge
python3 export.py --ckpt checkpoints/h1_256_full_best.pt --out ../infer_go/models/h1_256.h1m --name h1_256 --assets-manifest ../infer_go/models/manifest.json --merge
# 变体/同预算检查点另导出到 ../infer_go/models/variants/（不覆盖主模型）
```

## 3. 训练配置（128 full，以实际日志为准）

- 数据：6000 train scenes × 2 prompts；batch 32；2000 steps（≈ 5.3 epochs）。
- 优化：AdamW(lr=1e-3, wd=0.01, β=(0.9,0.999))；warmup 150 + cosine 到 5e-5；grad clip 1.0；float32；CPU 6 线程；seed 20261218。
- 损失：MSE + 0.2·L1 + 0.2·retrieval CE + 0.2·(pair obj CE + pair bg CE) + 0.2·layout CE + 0.001·route entropy。
- 选择：val (320 held-out prompts) 图像 MSE+0.2·L1 最小。最终指标用 test（600 prompts）。
- 256：从 128 best 迁移所有同形状权重（除路由输出层因 D 8→10 重新初始化）；其余同架构；计划 150 步，因总时限在 VAL75（val mse 0.01077）后提前停止；步数/时间见 `results/runs/h1_256_full.log`。
- 变体：`no_mem`（无检索/canvas/配对；仅文本条件+执行）；`no_comp`（raw 上下文直读，无 z 瓶颈；模型 8,654,297 B / 2,159,242 参数）；`mlp_only`（无超立方体消息，T 步逐单元 MLP）；均从零训练 750 步，与 full_s750 同预算比较。

## 4. 与 Go 推理一致性

- Go 按 `model.py` 相同顺序/公式实现：同步超立方体更新、8 查询槽（未用槽取 H[0]）证据、planar canvas、layout 放置。
- 导出后请运行 `verify/` 的独立重放；目标 max|Δ|≤2/255、>99.9% 像素 ≤1 LSB。

## 5. 限制

- 训练/评测只在开发机 CPU 完成（MX250 GPU 与当前 torch CUDA 内核不兼容，未用 GPU）；不计能效。
- 模型为人工设计/合成数据的小型混合生成器，非通用文生图；开放短词=词表内概念词组合；复杂句/未见概念不保证。
- 256 为 128 迁移微调，非从零充分训练；消融变体 1000 步 ≠ 主模型 2500 步（另与 full@1000 同预算比较）。
