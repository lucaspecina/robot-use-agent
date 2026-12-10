#!/usr/bin/env bash
# Run RoboDojo episodes on a remote VM and watch them live from Isaac Sim's WebRTC
# Streaming Client, with a clean view: env 0's head camera, no panels, and a box with
# task / episode / step / time / results (tools/live_view/live_view.py).
#
# Like the official launcher, but the sim client runs from a temp copy of eval_policy.sh
# whose kit args also load live_view.py. RoboDojo itself is not edited. Episode videos are
# still recorded (the run stays --headless; the stream is a separate output).
#
# Usage (on the VM):
#   PUBLIC_IP=<vm ip> bash scripts/robodojo-live.sh <policy> <task> [ckpt] [action_type] [policy_env] [eval_num] [seed]
# Example:
#   PUBLIC_IP=<vm ip> bash scripts/robodojo-live.sh demo_policy stack_bowls demo joint demo-policy 3
# LIVE_EXTRA_EXEC=/path/script.py loads one more script into Isaac Sim (e.g. a debug hook).
# Extra settings for a policy (API keys, L4_INSPECT_*) go in the environment.
# Then connect the WebRTC Streaming Client to the VM's public IP (ports TCP 49100, UDP 47998).
set -euo pipefail

policy="${1:?policy name, e.g. demo_policy}"
task="${2:?task name, e.g. stack_bowls}"
ckpt="${3:-demo}"
action_type="${4:-joint}"
policy_env="${5:-demo-policy}"
export EVAL_NUM="${6:-3}"
seed="${7:-0}"
env_cfg="arx_x5"
gpu=0

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
rd="${ROBODOJO_ROOT:-${repo}/third_party/robodojo}"
live_view="${LIVE_VIEW_SCRIPT:-${repo}/tools/live_view/live_view.py}"
policy_dir="${rd}/XPolicyLab/policy/${policy}"
[[ -d "${policy_dir}" ]] || { echo "no policy folder: ${policy_dir}" >&2; exit 1; }
[[ -f "${live_view}" ]] || { echo "no live view script: ${live_view}" >&2; exit 1; }
[[ "${live_view}" != *" "* ]] || { echo "live view path must not contain spaces" >&2; exit 1; }
export ROBODOJO_ROOT="${rd}"
export OMNI_KIT_ACCEPT_EULA=YES    # NVIDIA Omniverse licence, accepted by Lucas on 2026-12-09
export LIVESTREAM=1                # Isaac Lab: WebRTC stream to a public IP
# The stream needs the address the client connects to; Azure's metadata service does not
# report a Standard public IP, so it has to be given.
[[ -n "${PUBLIC_IP:-}" ]] || { echo "set PUBLIC_IP to this machine's public IP" >&2; exit 1; }
export PUBLIC_IP

conda_base="$(conda info --base 2>/dev/null || echo "${HOME}/miniconda3")"
source "${conda_base}/etc/profile.d/conda.sh"
port="$(bash "${rd}/XPolicyLab/utils/get_free_port.sh" | tail -1)"
additional_info="ckpt_name=${ckpt},action_type=${action_type}"

# 1. Policy server, started the official way (CWD = policy folder, as RoboDojo requires).
( cd "${policy_dir}" && setsid bash ./setup_eval_policy_server.sh \
    RoboDojo "${task}" "${ckpt}" "${env_cfg}" "${action_type}" "${seed}" "${gpu}" \
    "${policy_env}" "${port}" localhost ) &
server_pid=$!
trap 'kill -TERM -- -"${server_pid}" 2>/dev/null || kill "${server_pid}" 2>/dev/null || true' EXIT
bash "${rd}/XPolicyLab/utils/wait_for_policy_server.sh" localhost "${port}" "${server_pid}" "Policy server" 1200

# 2. Sim client: official eval_policy.sh, with live_view.py added to its kit args.
launcher="$(mktemp --suffix=-eval_policy.sh)"
sed -e "s|^PROJECT_ROOT=.*|PROJECT_ROOT=\"${rd}\"|" \
    -e "s|^KIT_ARGS=\"\"$|KIT_ARGS=\" --exec ${live_view}${LIVE_EXTRA_EXEC:+ --exec ${LIVE_EXTRA_EXEC}}\"|" \
    "${rd}/scripts/eval_policy.sh" > "${launcher}"
grep -q -- "--exec ${live_view}" "${launcher}" || { echo "eval_policy.sh changed upstream: could not add live view" >&2; exit 1; }
conda activate RoboDojo
echo "[live] stream at ${PUBLIC_IP} (WebRTC Streaming Client)"
bash "${launcher}" \
  --task_name "${task}" --env_cfg_type "${env_cfg}" --policy_name "${policy}" \
  --host localhost --port "${port}" --protocol ws --root_dir "${rd}" \
  --device_id "${gpu}" --additional_info "${additional_info}" --seed "${seed}"
rm -f "${launcher}"
