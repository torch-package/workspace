#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${WORKSPACE_PROFILE_PYTHON:-}" ]]; then
  environments_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
  exec "$environments_dir/_common/install.sh" s2s_bicodec "$@"
fi

: "${WORKSPACE_PROFILE_PYTHON:?common installer must set WORKSPACE_PROFILE_PYTHON}"

# flash-attn imports Torch and psutil while selecting its matching prebuilt wheel.
"$WORKSPACE_PROFILE_PYTHON" -m pip install --no-build-isolation "psutil>=5.9"
"$WORKSPACE_PROFILE_PYTHON" -m pip install --no-build-isolation "flash-attn==2.8.3"
