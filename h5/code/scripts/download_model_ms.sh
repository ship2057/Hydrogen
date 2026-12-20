#!/bin/bash
cd /ship-ai/Hydrogen/h5/code
exec /ship-ai/venv/bin/python -m modelscope.cli.cli download --model Qwen/Qwen2.5-Coder-1.5B-Instruct --local_dir /ship-ai/Hydrogen/h5/code/models/Qwen2.5-Coder-1.5B-Instruct