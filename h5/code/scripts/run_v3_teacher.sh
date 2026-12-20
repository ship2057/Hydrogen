#!/bin/bash
cd /ship-ai/Hydrogen/h5/code
exec venv/bin/python scripts/v3_mbpp_data.py --workers 4 --max-tokens 800 --temperature 0.2 --timeout 15
