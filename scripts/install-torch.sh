#!/usr/bin/env bash
# DGX Spark (ARM64 + CUDA 13.0, sm_121) 전용 torch nightly 설치
#
# uv sync 후 반드시 이 스크립트를 실행해야 합니다.
# torch nightly는 triton 등의 git hash 버전 때문에 uv resolver가 처리하지 못함.
#
# ⚠️  주의: uv run python 은 실행 전에 sync하여 torch를 되돌립니다.
#          torch nightly 설치 후에는 반드시 .venv/bin/python 을 사용하세요.
#          Jupyter 노트북은 .venv/bin/python3을 직접 사용하므로 안전합니다.
#
# 사용법:
#   bash scripts/install-torch.sh

set -e

TORCH_VERSION="torch==2.12.0.dev20260222+cu130"
INDEX_URL="https://download.pytorch.org/whl/nightly/cu130"
VENV_PYTHON="$(dirname "$0")/../.venv/bin/python"

echo "=== DGX Spark torch nightly 설치 ==="
echo "버전: ${TORCH_VERSION}"
echo ""

uv pip install "${TORCH_VERSION}" \
    --index-url "${INDEX_URL}"

# nvshmem도 nightly 버전으로 고정 (uv sync가 3.4.5로 다운그레이드할 수 있음)
uv pip install "nvidia-nvshmem-cu13==3.5.19"

echo ""
echo "=== 설치 확인 (uv run 아닌 .venv/bin/python 직접 사용) ==="
"${VENV_PYTHON}" -c "
import torch
print(f'torch   : {torch.__version__}')
print(f'CUDA    : {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU     : {torch.cuda.get_device_name(0)}')
    tot  = torch.cuda.get_device_properties(0).total_memory / 1e9
    free = tot - torch.cuda.memory_allocated() / 1e9
    print(f'VRAM    : {tot:.1f} GB (가용: {free:.1f} GB)')
"
