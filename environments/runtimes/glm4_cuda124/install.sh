#!/usr/bin/env bash
set -euo pipefail

: "${WORKSPACE_RUNTIME_PYTHON:?common installer must set WORKSPACE_RUNTIME_PYTHON}"
: "${GLM4_VOICE_SOURCE_ROOT:?set GLM4_VOICE_SOURCE_ROOT to the pinned GLM-4-Voice checkout}"

if [[ ! -f "$GLM4_VOICE_SOURCE_ROOT/speech_tokenizer/modeling_whisper.py" ]]; then
  echo "GLM4_VOICE_SOURCE_ROOT is not a GLM-4-Voice source tree: $GLM4_VOICE_SOURCE_ROOT" >&2
  exit 2
fi
