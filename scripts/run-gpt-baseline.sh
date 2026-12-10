#!/usr/bin/env bash
# Run XPolicyLab's GPT_6_Astra_Direct_EEF baseline on one RoboDojo task, watched live
# with the Isaac Sim WebRTC Streaming Client (close and reopen the client for every run).
#
# Usage (on the VM):
#   PUBLIC_IP=<vm ip> ROBODOJO_ROOT=~/robodojo bash scripts/run-gpt-baseline.sh [task=stack_bowls] [episodes=1]
#
# Needs, outside git:
#   - ~/.rua-llm.env (chmod 600), or RUA_LLM_ENV=<path>, exporting OPENAI_API_KEY,
#     L4_INSPECT_BASE_URL, L4_INSPECT_API_KEY_ENV=OPENAI_API_KEY, L4_INSPECT_MODEL and
#     L4_INSPECT_TRACE_DIR (where the agent writes its transcript and camera frames).
#   - A policy-server folder whose .venv/bin/python runs XPolicyLab's server. The GPT agent
#     itself runs inside the simulator client; the server is a dummy. On the VM:
#       mkdir -p ~/xpl-server && ln -s ~/miniconda3/envs/demo-policy ~/xpl-server/.venv
#     The client env (RoboDojo) also needs openai and pillow.
set -euo pipefail

task="${1:-stack_bowls}"
episodes="${2:-1}"
repo="$(cd "$(dirname "$0")/.." && pwd)"
: "${PUBLIC_IP:?set PUBLIC_IP to the VM public IP}"

# shellcheck disable=SC1090
source "${RUA_LLM_ENV:-${HOME}/.rua-llm.env}"
export EVAL_NUM="${episodes}"
export L4_INSPECT_MAX_LLM_CALLS="${L4_INSPECT_MAX_LLM_CALLS:-30}"
# Azure accepts at most 50 images per request, and the agent keeps every image by default
# (3 cameras per turn), so episodes died at ~LLM call 18 with HTTP 400. Keep the last
# 15 observations (45 images).
export L4_INSPECT_KEEP_ALL_IMAGES=0 L4_INSPECT_IMAGE_HORIZON=15
# Keep the stream drawing while the model thinks; log the provider's full error messages.
export LIVE_EXTRA_EXEC="${repo}/tools/live_view/gpt_agent_hooks.py"

exec bash "${repo}/scripts/robodojo-live.sh" GPT_6_Astra_Direct_EEF "${task}" no-checkpoint joint \
  "${POLICY_SERVER_ENV:-${HOME}/xpl-server}" "${episodes}"
