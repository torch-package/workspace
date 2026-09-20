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
      export WORKSPACE_ACTIVE_RUNTIME_ID="$(
        "$WORKSPACE_PYTHON" \
          "$WORKSPACE_ROOT/environments/_common/registry.py" \
          "$WORKSPACE_PROFILE_ID" runtime
      )"
    elif [[ "$WORKSPACE_PROFILE_ID" != "$WORKSPACE_ACTIVE_PROFILE_ID" ]]; then
      requested_runtime_id="$(
        "$WORKSPACE_PYTHON" \
          "$WORKSPACE_ROOT/environments/_common/registry.py" \
          "$WORKSPACE_PROFILE_ID" runtime
      )" || {
        status=$?
        return "$status" 2>/dev/null || exit "$status"
      }
      active_runtime_id="${WORKSPACE_ACTIVE_RUNTIME_ID:-$(
        "$WORKSPACE_PYTHON" \
          "$WORKSPACE_ROOT/environments/_common/registry.py" \
          "$WORKSPACE_ACTIVE_PROFILE_ID" runtime
      )}" || {
        status=$?
        return "$status" 2>/dev/null || exit "$status"
      }
      if [[ "$requested_runtime_id" != "$active_runtime_id" ]]; then
        echo "WORKSPACE_PROFILE_ID=$WORKSPACE_PROFILE_ID uses runtime $requested_runtime_id, which conflicts with active runtime $active_runtime_id for profile $WORKSPACE_ACTIVE_PROFILE_ID" >&2
        return 2 2>/dev/null || exit 2
      fi
      "$WORKSPACE_PYTHON" \
        "$WORKSPACE_ROOT/environments/_common/activate.py" \
        "$WORKSPACE_PROFILE_ID" || {
          status=$?
          return "$status" 2>/dev/null || exit "$status"
        }
      export WORKSPACE_ACTIVE_PROFILE_ID="$WORKSPACE_PROFILE_ID"
      export WORKSPACE_ACTIVE_RUNTIME_ID="$requested_runtime_id"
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
export LOCATION="${LOCATION:-$("$WORKSPACE_JOBS_DIR/location.sh")}"

WORKSPACE_SHARED_RUNTIME=0
WORKSPACE_RUNTIME_INDEXED=0
WORKSPACE_RUNTIME_PYTHON=""
WORKSPACE_RUNTIME_PROFILE=""
if workspace_location_profile_select_runtime; then
  workspace_location_profile_configure_runtime || {
    status=$?
    return "$status" 2>/dev/null || exit "$status"
  }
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
  elif [[ -n "${WORKSPACE_RUNTIME_PYTHON:-}" && -x "$WORKSPACE_RUNTIME_PYTHON" ]]; then
    # Shared Fudan prefixes may be portable Conda envs without the base conda CLI.
    export WORKSPACE_SKIP_CONDA_ACTIVATE=1
    export WORKSPACE_PYTHON="$WORKSPACE_RUNTIME_PYTHON"
    return 0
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
if [[ -n "${WORKSPACE_SKIP_CONDA_ACTIVATE:-}" && "$WORKSPACE_PYTHON" == */* ]]; then
  workspace_runtime_bin="${WORKSPACE_PYTHON%/*}"
  case ":${PATH:-}:" in
    *":$workspace_runtime_bin:"*) ;;
    *) export PATH="$workspace_runtime_bin${PATH:+:$PATH}" ;;
  esac
fi

workspace_export_pythonpath() {
  WORKSPACE_PYTHONPATH="$WORKSPACE_ROOT/src:$REPOS_ROOT/third_party/anydataset/src:$REPOS_ROOT/third_party/anytrain/src"
  if [[ -d "$REPOS_ROOT/third_party/Spark-TTS/sparktts" ]]; then
    WORKSPACE_PYTHONPATH="$WORKSPACE_PYTHONPATH:$REPOS_ROOT/third_party/Spark-TTS"
  fi
  export PYTHONPATH="$WORKSPACE_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}"
}

workspace_export_pythonpath

workspace_resolved_env="$("${WORKSPACE_PYTHON}" - <<'PY'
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
)" || {
  echo "jobs/env.sh: cannot resolve homes for LOCATION=${LOCATION:-unset}; this location declares no homes, so set STATIC_HOME and DYNAMIC_HOME explicitly." >&2
  return 2 2>/dev/null || exit 2
}
eval "$workspace_resolved_env"
unset workspace_resolved_env

workspace_location_profile_adjust_root

if [[ -n "${WORKSPACE_PROFILE_ID:-}" ]]; then
  "$WORKSPACE_PYTHON" \
    "$WORKSPACE_ROOT/environments/_common/activate.py" \
    "$WORKSPACE_PROFILE_ID"
  export WORKSPACE_ACTIVE_PROFILE_ID="$WORKSPACE_PROFILE_ID"
  export WORKSPACE_ACTIVE_RUNTIME_ID="$(
    "$WORKSPACE_PYTHON" \
      "$WORKSPACE_ROOT/environments/_common/registry.py" \
      "$WORKSPACE_PROFILE_ID" runtime
  )"
fi

export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTHONUNBUFFERED=1
if [[ -z "${WORKSPACE_ENV_HOME:-}" ]]; then
  if ! workspace_location_profile_export_runtime_home; then
    export WORKSPACE_ENV_HOME="${DYNAMIC_HOME}/envs/${WORKSPACE_CONDA_ENV}"
  fi
fi
export HF_HOME="${HF_HOME:-${STATIC_HOME}/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export ANYDATASET_HOME="${ANYDATASET_HOME:-${STATIC_HOME}/anydataset}"
export ANYTRAIN_HOME="${ANYTRAIN_HOME:-${WORKSPACE_ENV_HOME}/anytrain}"
export TORCH_HOME="${TORCH_HOME:-${WORKSPACE_ENV_HOME}/torch}"

workspace_location_profile_export_defaults
WORKSPACE_ENV_INITIALIZED=1
