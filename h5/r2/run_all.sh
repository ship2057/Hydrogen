#!/bin/bash
# H5-R v2 reproduction (new pointer-generator seq2seq router; no H3/H4 weights).
# Host: 192.168.2.204, /ship-ai/Hydrogen/h5/r2, python /ship-ai/comfyui/venv/bin/python
set -euo pipefail
PY=${PY:-/ship-ai/comfyui/venv/bin/python}
cd "$(dirname "$0")"

# 0) tokenizer / template self-checks
$PY data_gen_v2.py --mode selfcheck

# 1) new data: 2,097,152 train routes (non-aug) + 2,097,152 augmented train routes + held-out eval
$PY data_gen_v2.py --mode gen_train --out_dir data     --total 2097152 --shards 16 --workers 16 --seed 20261220
$PY data_gen_v2.py --mode gen_train --out_dir data_aug --total 2097152 --shards 16 --workers 16 --seed 20261221 --augment
$PY data_gen_v2.py --mode gen_eval  --out_dir data     --n 4096 --seed 20261220
$PY audit_checks.py --data_dir data --aug_dir data_aug --out results/leakage_audit.json

# 2) train: d=128, 2 enc + 2 dec, nhead=4, ffn=256, pointer/copy head, 839,553 params
$PY train_h5r_v2.py --seed 20261219 --steps 4096 --batch 512 --lr 1.5e-3 --count_frac 0.30 \
   --k_curriculum_steps 1200 --dropout 0.05 --eval_every 512 --eval_n 192 --save_every 512 \
   --out results/h5r_v2_d128_seed20261219.pt
$PY train_h5r_v2.py --data_dir data_aug --seed 20261220 --steps 4096 --batch 512 --lr 1.5e-3 --count_frac 0.30 \
   --k_curriculum_steps 1200 --dropout 0.05 --eval_every 512 --eval_n 192 --save_every 512 \
   --out results/h5r_v2_d128_aug_seed20261220.pt

# 3) route-only evaluation (all 9 held-out splits; routes cached in results/pred_cache)
$PY eval_h5r_v2.py --ckpt results/h5r_v2_d128_seed20261219.pt --ckpt results/h5r_v2_d128_aug_seed20261220_step2048.pt \
   --eval_dir data --skip_e2e --batch 512 --out results/h5r_v2_route_eval.json

# 4) end-to-end H5-R -> H5-S v2 evaluation (replace H5S_CKPT with the newest 3-task checkpoint)
H5S_CKPT=${H5S_CKPT:-/ship-ai/Hydrogen/h5/s2/results/h5s_v2_seed20261219.pt}
$PY eval_h5r_v2.py --ckpt results/h5r_v2_d128_seed20261219.pt --ckpt results/h5r_v2_d128_aug_seed20261220_step2048.pt \
   --ckpt results/h5r_v2_d128_aug_seed20261220.pt --eval_dir data --batch 512 \
   --h5s_dir /ship-ai/Hydrogen/h5/s2 --h5s_ckpt "$H5S_CKPT" --out results/h5r_v2_e2e_final.json

# 5) export for Java/APK port
$PY export_weights.py --ckpt results/h5r_v2_d128_aug_seed20261220.pt --out_prefix results/h5r_v2 --device cpu

# 6) summary tables
$PY summarize_results.py > results/summary.txt