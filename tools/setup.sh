#!/usr/bin/env bash
# One-click Conda environment setup for SuperMimic (Tiangong3, Isaac Lab 3 kit-less + Newton / MuJoCo-Warp).
# Usage:
#   bash tools/setup.sh [ENV_NAME]
set -euo pipefail

ENV_NAME="${1:-supermimic}"
ISAACLAB_COMMIT="46d6cc3d7b115906fad12efd372fbf69f4e3d3ed"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if ! command -v conda >/dev/null 2>&1; then
  echo "error: conda not found in PATH. Please install Miniconda / Miniforge first." >&2
  exit 1
fi

eval "$(conda shell.bash hook)"

if conda env list | awk '{print $1}' | grep -Fxq "${ENV_NAME}"; then
  echo ">>> Conda environment '${ENV_NAME}' already exists; reusing it"
else
  echo ">>> Creating Conda environment: ${ENV_NAME} (Python 3.12)"
  conda create -y -n "${ENV_NAME}" python=3.12
fi

conda activate "${ENV_NAME}"

echo ">>> Installing uv into '${ENV_NAME}'"
python -m pip install --upgrade pip uv

echo ">>> Preparing Isaac Lab (pinned commit ${ISAACLAB_COMMIT})"
cd "${REPO_ROOT}"
if [ ! -d IsaacLab/.git ]; then
  git init IsaacLab
  git -C IsaacLab remote add origin https://github.com/isaac-sim/IsaacLab.git
  if git -C IsaacLab fetch --depth 1 origin "${ISAACLAB_COMMIT}"; then
    git -C IsaacLab checkout --detach FETCH_HEAD
  else
    rm -rf IsaacLab
    git clone https://github.com/isaac-sim/IsaacLab.git
    git -C IsaacLab checkout --detach "${ISAACLAB_COMMIT}"
  fi
elif [ "$(git -C IsaacLab rev-parse HEAD)" != "${ISAACLAB_COMMIT}" ]; then
  git -C IsaacLab fetch --depth 1 origin "${ISAACLAB_COMMIT}" || git -C IsaacLab fetch origin
  git -C IsaacLab checkout --detach "${ISAACLAB_COMMIT}"
fi

echo ">>> Syncing Isaac Lab + Newton + MuJoCo-Warp + PyTorch into '${ENV_NAME}'"
UV_PROJECT_ENVIRONMENT="${CONDA_PREFIX}" \
UV_PYTHON="${CONDA_PREFIX}/bin/python" \
UV_PYTHON_PREFERENCE=only-system \
UV_HTTP_TIMEOUT=600 \
uv sync --project "${REPO_ROOT}/IsaacLab" --frozen --inexact

echo ">>> Installing SuperMimic extra Python dependencies"
UV_HTTP_TIMEOUT=600 \
uv pip install --python "${CONDA_PREFIX}/bin/python" -r "${REPO_ROOT}/requirements.txt"

echo ">>> Verifying core imports"
python -c "import torch, warp, mujoco, mujoco_warp, newton, isaaclab, isaaclab_newton, onnx, onnxruntime, tensordict; print(f'OK: torch {torch.__version__} (cuda={torch.cuda.is_available()}), mujoco {mujoco.__version__}, warp {warp.__version__}')"

for bin in tmux ffmpeg; do
  if ! command -v "${bin}" >/dev/null 2>&1; then
    echo "note: '${bin}' not found in PATH (needed by sm_native.sh / tools/render.py)"
  fi
done

echo ">>> Done! Activate with: conda activate ${ENV_NAME}"
