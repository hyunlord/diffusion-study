#!/usr/bin/env bash
# DGX Spark (ARM64 + CUDA 13.0, sm_121) 전용 torch/torchvision nightly 설치
#
# uv add / uv sync 실행 후 반드시 이 스크립트를 실행해야 합니다.
# torch nightly는 triton git hash 버전 때문에 uv resolver가 처리 불가.
#
# ⚠️  uv run python 은 실행 전 sync → torch 되돌아감. 사용 금지.
#     Jupyter 노트북(diffusion-study 커널)은 .venv/bin/python3 직접 사용 → 안전.
#
# 사용법:
#   bash scripts/install-torch.sh

set -e

INDEX_URL="https://download.pytorch.org/whl/nightly/cu130"
VENV_PYTHON="$(dirname "$0")/../.venv/bin/python"

echo "=== DGX Spark GPU 패키지 설치 ==="

# 1) torch nightly — 버전 명시 + reinstall 강제 (uv.lock의 CPU 버전 덮어쓰기)
uv pip install "torch==2.12.0.dev20260222+cu130" \
  --index-url "${INDEX_URL}" \
  --reinstall

# 2) torchvision nightly (torch nightly와 버전 맞춤)
uv pip install "torchvision" --index-url "${INDEX_URL}" --reinstall

# 3) nvshmem 최신 고정 (uv sync가 구버전으로 다운그레이드)
uv pip install "nvidia-nvshmem-cu13==3.5.19"

echo ""
echo "=== 설치 확인 ==="
"${VENV_PYTHON}" -c "
import torch, torchvision
print(f'torch       : {torch.__version__}')
print(f'torchvision : {torchvision.__version__}')
print(f'CUDA        : {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU         : {torch.cuda.get_device_name(0)}')
    tot  = torch.cuda.get_device_properties(0).total_memory / 1e9
    free = tot - torch.cuda.memory_allocated() / 1e9
    print(f'VRAM        : {tot:.1f} GB (가용: {free:.1f} GB)')
"
