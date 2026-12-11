#!/usr/bin/env bash
# Fetch a recorded episode from the RoboDojo VM and build its viewer page, in one command.
#
#   bash scripts/view-episode.sh                 # the newest episode on the VM
#   bash scripts/view-episode.sh <run-name>      # e.g. 2026-12-09_23-39-42_39833, from the VM
#   bash scripts/view-episode.sh <local-folder>  # an episode already on this machine (no VM needed)
#
# The VM part reads vm.env at the repo root (gitignored; this repo is public), e.g.:
#   VM_RG=<resource group>
#   VM_NAME=<vm name>
#   VM_USER=azureuser
# and looks up the VM's address with `az` (needs `az login`). VM_HOST=<user@ip> skips the lookup.
#
# Episodes land in logs/robodojo-vm/traces/<run>/ (the agent writes them to ~/l4-traces on the VM).
# Output, from tools/episode_viewer/build_viewer.py:
#   logs/episode-viewer/<run>.html  one self-contained file: open it with a double click
#   logs/episode-viewer/<run>/      the same page as a folder, for publishing as an artifact
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
traces="${repo}/logs/robodojo-vm/traces"
arg="${1:-latest}"

if [[ -d "${arg}" ]]; then
  trace="$(cd "${arg}" && pwd)"
else
  [[ -f "${repo}/vm.env" ]] && source "${repo}/vm.env"
  if [[ -z "${VM_HOST:-}" ]]; then
    : "${VM_RG:?set VM_RG and VM_NAME in vm.env (or VM_HOST=user@ip)}" "${VM_NAME:?set VM_NAME in vm.env}"
    IFS=$'\t' read -r state ip < <(az vm show -d -g "${VM_RG}" -n "${VM_NAME}" --query "[powerState, publicIps]" -o tsv | paste -s -d '\t')
    [[ "${state}" == "VM running" ]] || {
      echo "the VM is not running (${state:-unknown}). Start it, or pass a local folder." >&2; exit 1; }
    VM_HOST="${VM_USER:-azureuser}@${ip}"
  fi
  ssh=(ssh -o ConnectTimeout=15 -o BatchMode=yes "${VM_HOST}")
  if [[ "${arg}" == latest ]]; then
    arg="$("${ssh[@]}" 'ls -t ~/l4-traces | head -1')"
    [[ -n "${arg}" ]] || { echo "no episodes in ~/l4-traces on the VM" >&2; exit 1; }
  fi
  echo "fetching ${arg} from the VM"
  mkdir -p "${traces}"
  rsync -a "${VM_HOST}:l4-traces/${arg}" "${traces}/"
  trace="${traces}/${arg}"
fi

out="${repo}/logs/episode-viewer/$(basename "${trace}")"
"${repo}/.venv/bin/python" "${repo}/tools/episode_viewer/build_viewer.py" "${trace}" "${out}"

if [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]] && command -v xdg-open >/dev/null; then
  xdg-open "${out}.html" >/dev/null 2>&1 &
fi
