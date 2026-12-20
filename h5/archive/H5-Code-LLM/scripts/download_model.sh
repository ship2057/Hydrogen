#!/bin/bash
cd /ship-ai/Hydrogen/h5/code
export HF_HUB_DISABLE_XET=1
export HF_ENDPOINT=https://hf-mirror.com
exec /ship-ai/comfyui/venv/bin/python -c "from huggingface_hub import snapshot_download; p=snapshot_download('Qwen/Qwen2.5-Coder-1.5B-Instruct', local_dir='/ship-ai/Hydrogen/h5/code/models/Qwen2.5-Coder-1.5B-Instruct'); print('DONE', p)"