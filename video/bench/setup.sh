#!/usr/bin/env bash
# One-off: the benchmark's own environment on the laptop. Nothing here touches
# ACE-Step or the other tool venvs.
#   bash video/bench/setup.sh
set -euo pipefail
V=~/band/tools/videobench
mkdir -p "$V"
cd "$V"
[ -x .venv/bin/python ] || uv venv .venv --python 3.12
# cu126 wheels: the cu128+ builds have no Pascal (sm_61) kernels
uv pip install --python .venv/bin/python torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/bin/python diffusers==0.43.0 transformers==5.27.1 accelerate==1.16.0 \
  sentencepiece ftfy imageio imageio-ffmpeg pyyaml protobuf
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0)); x=torch.randn(512,512,device='cuda'); print('matmul ok', float((x@x).abs().mean()))"
