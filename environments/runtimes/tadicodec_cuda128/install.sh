#!/usr/bin/env bash
set -euo pipefail

: "${WORKSPACE_RUNTIME_PYTHON:?common installer must set WORKSPACE_RUNTIME_PYTHON}"
: "${TADICODEC_SOURCE_ROOT:?set TADICODEC_SOURCE_ROOT to the pinned checkout}"

if [[ "$TADICODEC_SOURCE_ROOT" != /* ]]; then
  echo "TADICODEC_SOURCE_ROOT must be an absolute path: $TADICODEC_SOURCE_ROOT" >&2
  exit 2
fi

source_root="$(cd -- "$TADICODEC_SOURCE_ROOT" && pwd -P)"
if [[ ! -f "$source_root/models/tts/tadicodec/inference_tadicodec.py" ]]; then
  echo "TADICODEC_SOURCE_ROOT is not a TaDiCodec checkout: $source_root" >&2
  exit 2
fi

site_packages="$($WORKSPACE_RUNTIME_PYTHON -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
printf '%s\n' "$source_root" >"$site_packages/workspace_tadicodec.pth"
