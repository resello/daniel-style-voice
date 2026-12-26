#!/usr/bin/env bash
# One-time setup for the Daniel-style voiceover (Linux/macOS, CPU or NVIDIA GPU).
# Creates ./venv with Python 3.11 and everything voiceover.py needs.
set -e
cd "$(dirname "$0")"
if [ -x venv/bin/python ] && venv/bin/python -c "import qwen_tts, faster_whisper" 2>/dev/null; then
  echo "already set up"; exit 0
fi
command -v uv >/dev/null 2>&1 || pip install -q uv || python3 -m pip install -q --user uv
UV=$(command -v uv || echo "$HOME/.local/bin/uv")
rm -rf venv
"$UV" venv -q --python 3.11 --python-preference managed venv
TORCH_INDEX="https://download.pytorch.org/whl/cpu"
command -v nvidia-smi >/dev/null 2>&1 && TORCH_INDEX="https://download.pytorch.org/whl/cu124"
# torch from pytorch.org if reachable, else from PyPI
"$UV" pip install -q --python venv/bin/python torch==2.6.0 torchaudio==2.6.0 --index-url "$TORCH_INDEX" \
  || "$UV" pip install -q --python venv/bin/python torch==2.6.0 torchaudio==2.6.0
"$UV" pip install -q --python venv/bin/python "numpy<2" qwen-tts==0.1.1 faster-whisper==1.2.1 \
  soundfile imageio-ffmpeg torch==2.6.0 torchaudio==2.6.0
echo "setup ok"
