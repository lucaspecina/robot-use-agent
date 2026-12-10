#!/bin/bash
# Put our XPolicyLab policy folder where RoboDojo's XPolicyLab looks for policies.
# A symlink, so the benchmark checkout stays as published and our code stays here.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
XPL="${1:-${REPO}/third_party/robodojo/XPolicyLab}"
ln -sfn "${REPO}/adapters/xpolicylab/RobotUseAgent" "${XPL}/policy/RobotUseAgent"
echo "linked ${XPL}/policy/RobotUseAgent -> ${REPO}/adapters/xpolicylab/RobotUseAgent"
