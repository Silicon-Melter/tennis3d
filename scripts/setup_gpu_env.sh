#!/usr/bin/env bash
# Create ~/.venvs/tennis3d and install the packages for the depth baseline. Idempotent.
set -euo pipefail

ENV_DIR="$HOME/.venvs/tennis3d"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ENV_DIR/bin/python"

if [ ! -x "$PY" ]; then
    mkdir -p "$(dirname "$ENV_DIR")"
    rm -rf "$ENV_DIR"
    if ! python3 -m venv "$ENV_DIR"; then
        echo "python3 -m venv failed; falling back to conda" >&2
        rm -rf "$ENV_DIR"
        conda create -y -p "$ENV_DIR" python=3.12
    fi
fi

"$PY" -m pip install --upgrade pip
"$PY" -m pip install -r "$REPO/requirements.txt" -r "$REPO/requirements-gpu.txt"

"$PY" - <<'EOF'
import sys
import torch
print("torch", torch.__version__)
cuda = torch.cuda.is_available()
print("cuda available:", cuda)
if not cuda:
    print("CUDA is not available", file=sys.stderr)
    sys.exit(1)
print("gpu:", torch.cuda.get_device_name(0))
EOF
