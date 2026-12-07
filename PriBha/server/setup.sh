#!/usr/bin/env bash
# PriBha Server setup — created by Priyanshu Bhatia. © PriBha. All rights reserved.
# Usage:
#   ./setup.sh                 install + Wan2.1 T2V-1.3B (≈8 GB VRAM) + Real-ESRGAN
#   ./setup.sh t2v-14B i2v-14B flf2v-14B    add the big 14B models (need 24–80 GB VRAM)
#   ./setup.sh none            install code + Real-ESRGAN only
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python3}
if [ ! -d .venv ] && [ -z "${PRIBHA_NO_VENV:-}" ]; then $PY -m venv .venv; fi
[ -d .venv ] && source .venv/bin/activate
pip install --upgrade pip wheel

echo "==> Getting Wan2.1"
[ -d Wan2.1 ] || git clone --depth 1 https://github.com/Wan-Video/Wan2.1.git

echo "==> Installing PyTorch (CUDA 12.4 build; change CUDA_WHL to match your driver)"
python -c "import torch" 2>/dev/null || pip install torch torchvision --index-url ${CUDA_WHL:-https://download.pytorch.org/whl/cu124}

echo "==> Installing Wan2.1 requirements (flash-attn is optional)"
grep -viE '^(flash_attn|gradio|dashscope)' Wan2.1/requirements.txt > /tmp/wan-req.txt
pip install -r /tmp/wan-req.txt
pip install -r requirements.txt
pip install flash-attn --no-build-isolation 2>/dev/null || echo "   (flash-attn not installed — PriBha falls back to PyTorch attention)"

echo "==> Real-ESRGAN weights"
mkdir -p weights checkpoints
[ -f weights/RealESRGAN_x4plus.pth ] || curl -L -o weights/RealESRGAN_x4plus.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
[ -f weights/RealESRGAN_x2plus.pth ] || curl -L -o weights/RealESRGAN_x2plus.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth

MODELS=("$@"); [ ${#MODELS[@]} -eq 0 ] && MODELS=(t2v-1.3B)
for m in "${MODELS[@]}"; do
  case "$m" in
    none) continue ;;
    t2v-1.3B) repo=Wan-AI/Wan2.1-T2V-1.3B ;;
    t2v-14B|t2i-14B) repo=Wan-AI/Wan2.1-T2V-14B ;;
    i2v-14B) repo=Wan-AI/Wan2.1-I2V-14B-720P ;;
    flf2v-14B) repo=Wan-AI/Wan2.1-FLF2V-14B-720P ;;
    *) echo "Unknown model $m"; exit 1 ;;
  esac
  echo "==> Downloading $repo (large — be patient)"
  python - "$repo" <<'PYEOF'
import sys; from huggingface_hub import snapshot_download
r = sys.argv[1]; snapshot_download(r, local_dir=f"checkpoints/{r.split('/')[1]}")
PYEOF
done

echo
echo "Done. Start PriBha with:  source .venv/bin/activate && python app.py"
