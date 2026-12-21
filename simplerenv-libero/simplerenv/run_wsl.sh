#!/usr/bin/env bash
# Runs a script from this folder with the WSL Linux venv (sapien 2.2.2 has no win_amd64 wheel).
# Usage (from Windows): wsl.exe -d Ubuntu --exec bash "/mnt/c/.../simplerenv/run_wsl.sh" script.py [args]
set -euo pipefail
source /mnt<data>/envs/vla-sims-simpler/tools/wsl_env.sh
export DISPLAY=
# Only lavapipe (CPU Vulkan) is usable inside this WSL2 distro; pin it so SAPIEN does not probe other ICDs.
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
cd "$(dirname "$0")"
exec "$VENV/bin/python" -I "$@"
