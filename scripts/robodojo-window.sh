#!/usr/bin/env bash
# Run one RoboDojo episode with the Isaac Sim window open, to watch the robot live.
#
# RoboDojo's official launcher (scripts/eval_policy.sh) always passes --headless.
# This script starts the policy server the official way, then runs a copy of
# eval_policy.sh with only the --headless line removed. RoboDojo itself is not
# edited. Note: without --headless RoboDojo does not record the episode videos.
#
# Usage:
#   bash scripts/robodojo-window.sh <policy> <task> [ckpt] [action_type] [policy_env] [seed]
# Examples:
#   bash scripts/robodojo-window.sh demo_policy stack_bowls
#   bash scripts/robodojo-window.sh GPT_6_Astra_Direct_EEF stack_bowls no-checkpoint joint \
#        "$PWD/.policy-envs/xpl-server"
# Extra settings for a policy (API keys, L4_INSPECT_*) go in the environment.
set -euo pipefail

policy="${1:?policy name, e.g. demo_policy}"
task="${2:?task name, e.g. stack_bowls}"
ckpt="${3:-demo}"
action_type="${4:-joint}"
policy_env="${5:-demo-policy}"
seed="${6:-0}"
env_cfg="arx_x5"
gpu=0

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
rd="${ROBODOJO_ROOT:-${repo}/third_party/robodojo}"
policy_dir="${rd}/XPolicyLab/policy/${policy}"
[[ -d "${policy_dir}" ]] || { echo "no policy folder: ${policy_dir}" >&2; exit 1; }
export ROBODOJO_ROOT="${rd}"
export OMNI_KIT_ACCEPT_EULA=YES    # NVIDIA Omniverse licence, accepted by Lucas on 2026-12-09
export EVAL_NUM="${EVAL_NUM:-1}"   # episodes to run (RoboDojo's default is the task's full count)

source "$(conda info --base)/etc/profile.d/conda.sh"

port="$(bash "${rd}/XPolicyLab/utils/get_free_port.sh" | tail -1)"
additional_info="ckpt_name=${ckpt},action_type=${action_type}"

# 1. Policy server, started the official way (CWD = policy folder, as RoboDojo requires).
( cd "${policy_dir}" && setsid bash ./setup_eval_policy_server.sh \
    RoboDojo "${task}" "${ckpt}" "${env_cfg}" "${action_type}" "${seed}" "${gpu}" \
    "${policy_env}" "${port}" localhost ) &
server_pid=$!
trap 'kill -TERM -- -"${server_pid}" 2>/dev/null || kill "${server_pid}" 2>/dev/null || true' EXIT
bash "${rd}/XPolicyLab/utils/wait_for_policy_server.sh" localhost "${port}" "${server_pid}" "Policy server" 1200

# 2. Sim client: official eval_policy.sh minus --headless, run from a temp copy.
launcher="$(mktemp --suffix=-eval_policy.sh)"
sed -e "s|^PROJECT_ROOT=.*|PROJECT_ROOT=\"${rd}\"|" -e '/^[[:space:]]*--headless \\$/d' \
    "${rd}/scripts/eval_policy.sh" > "${launcher}"
if grep -q -- '--headless' "${launcher}"; then
  echo "eval_policy.sh changed upstream: could not remove --headless" >&2; exit 1
fi
conda activate RoboDojo
bash "${launcher}" \
  --task_name "${task}" --env_cfg_type "${env_cfg}" --policy_name "${policy}" \
  --host localhost --port "${port}" --protocol ws --root_dir "${rd}" \
  --device_id "${gpu}" --additional_info "${additional_info}" --seed "${seed}"
rm -f "${launcher}"
