#!/usr/bin/env bash
set -euo pipefail

: "${WORKSPACE_RUNTIME_PYTHON:?common installer must set WORKSPACE_RUNTIME_PYTHON}"
: "${PIP_CONSTRAINT:?common installer must export the runtime constraint}"

install_source() {
  local package="$1"
  local attempt
  for attempt in 1 2 3; do
    if "$WORKSPACE_RUNTIME_PYTHON" -m pip install "$package"; then
      return
    fi
    echo "retrying constrained source package $package ($attempt/3)" >&2
  done
  return 1
}

# Resolve each pinned source archive independently so a transient GitHub
# download does not restart the complete runtime dependency solve.
for package in longcat-audio-codec qwen-tts spark-tts; do
  install_source "$package"
done

# flash-attn imports Torch and psutil while selecting its matching prebuilt wheel.
"$WORKSPACE_RUNTIME_PYTHON" -m pip install \
  --no-build-isolation "psutil>=5.9"
"$WORKSPACE_RUNTIME_PYTHON" -m pip install \
  --no-build-isolation "flash-attn==2.8.3"
