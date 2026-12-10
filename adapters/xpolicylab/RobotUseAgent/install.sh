#!/bin/bash
# The policy environment of RobotUseAgent: XPolicyLab's server, our package, and SAM3.
# Run it inside the conda env the policy server will use (<policy_conda_env> of eval.sh),
# which needs a CUDA build of torch + torchvision first (this script keeps them as they are):
#
#   conda create -n rua python=3.11 -y && conda activate rua
#   pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
#   bash install.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REPO="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd)"
# the sam3 revision PyRUA-Lean measured its masks with
SAM3_SOURCE="${SAM3_SOURCE:-git+https://github.com/RLinf/sam3.git@c1f6b1e83967c912f675d8975d437ccdc41e17d8}"

python -c "import torch, torchvision" || { echo "[install] install torch + torchvision first" >&2; exit 1; }

# keep torch as it is; SAM3 needs numpy 1.x and the last OpenCV line that supports it
constraints="$(mktemp)"
trap 'rm -f "${constraints}"' EXIT
python - > "${constraints}" <<'PY'
import importlib.metadata as md
for name in ("torch", "torchvision"):
    print(f"{name}=={md.version(name)}")
print("numpy>=1.26,<2")
print("opencv-python-headless<4.12")
PY
pip_install() { python -m pip install -c "${constraints}" "$@"; }

pip_install -e "${XPL_ROOT}"          # the websocket policy server
pip_install -e "${REPO}"              # robot_use_agent
pip_install "sam3 @ ${SAM3_SOURCE}" einops pycocotools psutil

python - <<'PY'
import torch
from sam3.model_builder import build_sam3_image_model  # noqa: F401
import robot_use_agent.benchmarks.robodojo.robot  # noqa: F401
print(f"[install] torch {torch.__version__} (cuda {torch.cuda.is_available()}), sam3 and robot_use_agent import")
PY
echo "[install] done. SAM3 checkpoint: hf auth login, accept facebook/sam3's licence, then"
echo "          hf download facebook/sam3 sam3.pt --local-dir ${SCRIPT_DIR}/checkpoints"
