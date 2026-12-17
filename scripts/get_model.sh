#!/usr/bin/env bash
# Download Gemma 4 E2B for LiteRT-LM into models/ (about 2.6 GB, not committed).
set -euo pipefail
mkdir -p models
pip install -q "huggingface_hub[cli]"
hf download litert-community/gemma-4-E2B-it-litert-lm gemma-4-E2B-it.litertlm --local-dir models
echo "Model saved to models/gemma-4-E2B-it.litertlm"
