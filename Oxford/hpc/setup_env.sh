#!/bin/bash
# Run once on the login node, from the project root: bash Oxford/hpc/setup_env.sh
# Installs packages and downloads the model only; no computation.
set -e
module load python/3.10.pytorch
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install "transformers==4.45.*" faiss-cpu scipy matplotlib
export HF_HOME="$PWD/.hf"
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("BAAI/bge-small-en-v1.5", allow_patterns=["*.json", "*.txt", "*.safetensors"])
PY
mkdir -p logs
echo "ready"
