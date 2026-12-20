#!/bin/bash
cd /ship-ai/Hydrogen/h5/code
exec venv/bin/python scripts/build_sft.py --data-dir data --bench-dir bench
