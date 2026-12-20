#!/bin/bash
cd /ship-ai/Hydrogen/h5/code
exec venv/bin/python scripts/gen_unknown.py --out data/unknown_eval.jsonl --seed 99 --extra --workers 4 --max-tokens 160 --temperature 0.3
