#!/usr/bin/env bash
set -euo pipefail

if [[ "${WORKSPACE_ENV_INITIALIZED:-}" == 1 ]]; then
  if [[ -n "${WORKSPACE_PROFILE_ID:-}" ]]; then
    if [[ -z "${WORKSPACE_ACTIVE_PROFILE_ID:-}" ]]; then
      "$WORKSPACE_PYTHON" \
        "$WORKSPACE_ROOT/environments/_common/activate.py" \
        "$WORKSPACE_PROFILE_ID" || {
          status=$?
          return "$status" 2>/dev/null || exit "$status"
        }
      export WORKSPACE_ACTIVE_PROFILE_ID="$WORKSPACE_PROFILE_ID"
    elif [[ "$WORKSPACE_PROFILE_ID" != "$WORKSPACE_ACTIVE_PROFILE_ID" ]]; then
      echo "WORKSPACE_PROFILE_ID=$WORKSPACE_PROFILE_ID conflicts with active profile $WORKSPACE_ACTIVE_PROFILE_ID" >&2
      return 2 2>/dev/null || exit 2
    fi
  fi
  return 0 2>/dev/null || exit 0
fi

WORKSPACE_JOBS_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
unset WORKSPACE_LOCATION_EXPLICIT
if [[ -n "${LOCATION+x}" ]]; then
  workspace_location_explicit=1
else
  workspace_location_explicit=0
fi
if [[ -n "${WORKSPACE_ROOT+x}" ]]; then
  WORKSPACE_ROOT_EXPLICIT=1
else
  WORKSPACE_ROOT_EXPLICIT=0
fi
if [[ -n "${REPOS_ROOT+x}" ]]; then
  REPOS_ROOT_EXPLICIT=1
else
  REPOS_ROOT_EXPLICIT=0
fi
export WORKSPACE_ROOT="${WORKSPACE_ROOT:-$(cd -- "$WORKSPACE_JOBS_DIR/.." && pwd)}"
export REPOS_ROOT="${REPOS_ROOT:-$(cd -- "$WORKSPACE_ROOT/.." && pwd)}"

source "$WORKSPACE_JOBS_DIR/_locations/profile.sh"

WORKSPACE_SHARED_RUNTIME=0
WORKSPACE_RUNTIME_PYTHON=""
WORKSPACE_RUNTIME_PROFILE=""
if workspace_location_profile_select_runtime; then
  workspace_location_profile_configure_runtime
else
  export WORKSPACE_CONDA_ENV="${WORKSPACE_CONDA_ENV:-py312}"
fi

workspace_conda_activate() {
  if [[ "${CONDA_DEFAULT_ENV:-}" == "$WORKSPACE_CONDA_ENV" ]]; then
    return
  fi

  local restore_nounset=0
  if [[ $- == *u* ]]; then
    restore_nounset=1
    set +u
  fi

  if [[ -n "${CONDA_EXE:-}" ]]; then
    eval "$("$CONDA_EXE" shell.bash hook)"
  elif command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
  else
    if [[ "$restore_nounset" == 1 ]]; then
      set -u
    fi
    echo "conda is required to activate $WORKSPACE_CONDA_ENV" >&2
    return 1
  fi

  conda activate "$WORKSPACE_CONDA_ENV"
  local status=$?
  if [[ "$restore_nounset" == 1 ]]; then
    set -u
  fi
  return "$status"
}

if [[ -z "${WORKSPACE_SKIP_CONDA_ACTIVATE:-}" ]]; then
  workspace_conda_activate
fi

export WORKSPACE_PYTHON="${WORKSPACE_PYTHON:-${WORKSPACE_RUNTIME_PYTHON:-python}}"
export LOCATION="${LOCATION:-$("$WORKSPACE_JOBS_DIR/location.sh")}"

workspace_export_pythonpath() {
  WORKSPACE_PYTHONPATH="$WORKSPACE_ROOT/src:$REPOS_ROOT/third_party/anydataset/src:$REPOS_ROOT/third_party/anytrain/src"
  if [[ -d "$REPOS_ROOT/third_party/Spark-TTS/sparktts" ]]; then
    WORKSPACE_PYTHONPATH="$WORKSPACE_PYTHONPATH:$REPOS_ROOT/third_party/Spark-TTS"
  fi
  export PYTHONPATH="$WORKSPACE_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}"
}

workspace_export_pythonpath

eval "$("${WORKSPACE_PYTHON}" - <<'PY'
from __future__ import annotations

import shlex
import warnings

from zhuyin import env

with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    values = {
        env.LOCATION_ENV: env.location().value,
        env.STATIC_HOME_ENV: str(env.static_home()),
        env.DYNAMIC_HOME_ENV: str(env.dynamic_home()),
    }

for name, value in values.items():
    print(f"export {name}={shlex.quote(value)}")
PY
)"

workspace_location_profile_adjust_root

if [[ -n "${WORKSPACE_PROFILE_ID:-}" ]]; then
  "$WORKSPACE_PYTHON" \
    "$WORKSPACE_ROOT/environments/_common/activate.py" \
    "$WORKSPACE_PROFILE_ID"
  export WORKSPACE_ACTIVE_PROFILE_ID="$WORKSPACE_PROFILE_ID"
fi

export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTHONUNBUFFERED=1
if [[ -z "${WORKSPACE_ENV_HOME:-}" ]]; then
  if ! workspace_location_profile_export_runtime_home; then
    export WORKSPACE_ENV_HOME="${DYNAMIC_HOME}/envs/${WORKSPACE_CONDA_ENV}"
  fi
fi
export HF_HOME="${HF_HOME:-${WORKSPACE_ENV_HOME}/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export ANYDATASET_HOME="${ANYDATASET_HOME:-${STATIC_HOME}/anydataset}"
export ANYTRAIN_HOME="${ANYTRAIN_HOME:-${WORKSPACE_ENV_HOME}/anytrain}"
export TORCH_HOME="${TORCH_HOME:-${WORKSPACE_ENV_HOME}/torch}"

workspace_location_profile_export_defaults
export QWEN_TTS_DATASETS_HOME="${QWEN_TTS_DATASETS_HOME:-${STATIC_HOME}/datasets}"

if [[ -n "${QWEN_TTS_OFFSET+x}" || -n "${QWEN_TTS_LIMIT+x}" ]]; then
  echo "QWEN_TTS_OFFSET and QWEN_TTS_LIMIT are unsupported; use QWEN_TTS_SPEAKER_GRID_OFFSET and QWEN_TTS_SPEAKER_GRID_LIMIT" >&2
  return 2 2>/dev/null || exit 2
fi
export QWEN_TTS_SPEAKER_GRID_OFFSET="${QWEN_TTS_SPEAKER_GRID_OFFSET:-0}"
export QWEN_TTS_SPEAKER_GRID_LIMIT="${QWEN_TTS_SPEAKER_GRID_LIMIT:-10000}"
if [[ -z "${QWEN_TTS_SPEAKER_GRID_VARIANT:-}" ]]; then
  QWEN_TTS_SPEAKER_GRID_VARIANT="$(
    "$WORKSPACE_PYTHON" - \
      "$QWEN_TTS_SPEAKER_GRID_OFFSET" \
      "$QWEN_TTS_SPEAKER_GRID_LIMIT" \
      "${QWEN_TTS_SPEAKER_A:-vivian}" \
      "${QWEN_TTS_SPEAKER_B:-ryan}" <<'PY'
from __future__ import annotations

import sys

from zhuyin.datasets.wmt19._qwen_tts_resource import published_speaker_grid_variant

print(
    published_speaker_grid_variant(
        offset=int(sys.argv[1]),
        limit=int(sys.argv[2]),
        speaker_ids=(sys.argv[3], sys.argv[4]),
    )
)
PY
  )" || {
    status=$?
    echo "failed to derive QWEN_TTS_SPEAKER_GRID_VARIANT" >&2
    return "$status" 2>/dev/null || exit "$status"
  }
  if [[ -z "$QWEN_TTS_SPEAKER_GRID_VARIANT" ]]; then
    echo "derived QWEN_TTS_SPEAKER_GRID_VARIANT is empty" >&2
    return 2 2>/dev/null || exit 2
  fi
fi
export QWEN_TTS_SPEAKER_GRID_VARIANT
WORKSPACE_ENV_INITIALIZED=1
