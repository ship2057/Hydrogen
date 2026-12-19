#!/usr/bin/env bash
# Wait for 256 VAL step 75, then stop 256 training and export h1_256 + append manifest.
set -uo pipefail
ROOT=/home/ship-2057/dsh-space/tai/hydrogen_h1
cd "$ROOT"
for i in $(seq 1 120); do
  if grep -q 'VAL step 75' results/runs/h1_256_full.log 2>/dev/null; then break; fi
  sleep 5
done
sleep 4
ps -eo pid,args | awk '$2=="python3" && $3=="train.py" && /h1_256_full/ {print $1}' | xargs -r kill
sleep 2
grep -E 'VAL|done' results/runs/h1_256_full.log | tail -3
ls -la train_export/checkpoints/ | grep 256
BEST=train_export/checkpoints/h1_256_full_best.pt
if [ ! -f "$BEST" ]; then BEST=train_export/checkpoints/h1_256_full_last.pt; fi
cd train_export
python3 export.py --ckpt "$BEST" --out ../infer_go/models/h1_256.h1m --name h1_256 --assets-manifest ../infer_go/models/manifest.json --merge 2>&1 | tail -2
cd ..
bash infer_go/scripts/build.sh > /tmp/build_final_bins.log 2>&1
./infer_go/bin/h1cli-linux-amd64 -model infer_go/models/h1_256.h1m -selfcheck -json | python3 -c "import sys,json; d=json.load(sys.stdin); print('256 selfcheck ok',d['ok'],'params',d['model']['params'],'sha',d['model']['model_sha256'])"
cat infer_go/models/manifest.json
echo FINISH_256_DONE
