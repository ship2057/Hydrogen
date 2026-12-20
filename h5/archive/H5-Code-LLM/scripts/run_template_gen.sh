#!/bin/bash
cd /ship-ai/Hydrogen/h5/code
exec venv/bin/python scripts/gen_template_tasks.py --out-dir data --workers 4 --max-tokens 750 --temperature 0.25
