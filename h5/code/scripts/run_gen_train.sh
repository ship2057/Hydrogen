#!/bin/bash
cd /ship-ai/Hydrogen/h5/code
exec venv/bin/python scripts/gen_teacher_tasks.py --split train --out data/train_teacher.jsonl --batches 400 --batch-size 2 --workers 3 --seed 10 --difficulty medium --max-tokens 2200 --temperature 0.7 --raw-log logs/gen_train_raw.jsonl
