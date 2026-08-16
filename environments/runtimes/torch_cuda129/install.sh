#!/usr/bin/env bash
set -euo pipefail

: "${WORKSPACE_RUNTIME_PYTHON:?common installer must set WORKSPACE_RUNTIME_PYTHON}"

# flash-attn imports Torch and psutil while selecting its matching prebuilt wheel.
"$WORKSPACE_RUNTIME_PYTHON" -m pip install \
  --no-build-isolation "psutil>=5.9"
"$WORKSPACE_RUNTIME_PYTHON" -m pip install \
  --no-build-isolation "flash-attn==2.8.3"
