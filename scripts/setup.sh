#!/bin/bash
set -e

echo "── Installing uv if not available ──"
if ! command -v uv &> /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    source $HOME/.local/bin/env
fi

echo "── Syncing environment (torch + flash-attn + rest) ──"
uv sync

echo "── Verifying installation ──"
uv run python - <<'EOF'
import torch
import transformers
import peft
import flash_attn

print(f"torch:        {torch.__version__}")
print(f"transformers: {transformers.__version__}")
print(f"peft:         {peft.__version__}")
print(f"flash_attn:   {flash_attn.__version__}")
print(f"CUDA:         {torch.version.cuda}")
print(f"GPU:          {torch.cuda.get_device_name(0)}")
EOF

echo ""
echo "uv run python train.py"
