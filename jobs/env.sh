#!/usr/bin/env bash
set -euo pipefail

if [[ "${WORKSPACE_ENV_INITIALIZED:-}" == 1 ]]; then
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

workspace_uses_shared_fudan_runtime() {
  if [[ "$workspace_location_explicit" == 1 ]]; then
    [[ "$LOCATION" == "fudan" ]]
    return
  fi
  if [[ "${DYNAMIC_HOME:-}" == /mnt/* ]]; then
    return 0
  fi
  [[ -d /mnt/pami202/zhuyin/dynamic/envs ]]
}

WORKSPACE_SHARED_FUDAN_RUNTIME=0
if workspace_uses_shared_fudan_runtime; then
  WORKSPACE_SHARED_FUDAN_RUNTIME=1
  export LOCATION="${LOCATION:-fudan}"
  if [[ -z "${WORKSPACE_SKIP_CONDA_ACTIVATE:-}" ]]; then
    if [[ -z "${WORKSPACE_CONDA_ENV:-}" ]]; then
      echo "Fudan jobs require WORKSPACE_CONDA_ENV=/mnt/.../envs/<family>/conda, or an explicit shared WORKSPACE_PYTHON with WORKSPACE_SKIP_CONDA_ACTIVATE=1" >&2
      return 2 2>/dev/null || exit 2
    fi
    if [[ "$WORKSPACE_CONDA_ENV" != /mnt/*/envs/*/conda ]]; then
      echo "Fudan WORKSPACE_CONDA_ENV must be a shared /mnt/.../envs/<family>/conda prefix: $WORKSPACE_CONDA_ENV" >&2
      return 2 2>/dev/null || exit 2
    fi
    if [[ -n "${WORKSPACE_PYTHON:-}" ]]; then
      if [[ ! -x "$WORKSPACE_PYTHON" || "$WORKSPACE_PYTHON" != "$WORKSPACE_CONDA_ENV"/bin/python* ]]; then
        echo "Fudan WORKSPACE_PYTHON must use the selected shared Conda prefix: $WORKSPACE_CONDA_ENV/bin/python" >&2
        return 2 2>/dev/null || exit 2
      fi
    elif [[ ! -x "$WORKSPACE_CONDA_ENV/bin/python" ]]; then
      echo "Fudan shared Conda runtime has no executable Python: $WORKSPACE_CONDA_ENV/bin/python" >&2
      return 2 2>/dev/null || exit 2
    fi
  else
    if [[ -z "${WORKSPACE_PYTHON:-}" || ! -x "$WORKSPACE_PYTHON" ]] || {
      [[ "$WORKSPACE_PYTHON" != /mnt/*/envs/*/conda/bin/python* ]] &&
        [[ "$WORKSPACE_PYTHON" != /mnt/*/envs/*/venv/bin/python* ]]
    }; then
      echo "Fudan WORKSPACE_SKIP_CONDA_ACTIVATE requires WORKSPACE_PYTHON under /mnt/.../envs/<family>/{conda,venv}/bin" >&2
      return 2 2>/dev/null || exit 2
    fi
  fi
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

if [[ "$WORKSPACE_SHARED_FUDAN_RUNTIME" == 1 && -z "${WORKSPACE_SKIP_CONDA_ACTIVATE:-}" ]]; then
  export WORKSPACE_PYTHON="${WORKSPACE_PYTHON:-${WORKSPACE_CONDA_ENV}/bin/python}"
else
  export WORKSPACE_PYTHON="${WORKSPACE_PYTHON:-python}"
fi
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

if [[ "$WORKSPACE_SHARED_FUDAN_RUNTIME" == 1 ]]; then
  FUDAN_WORKSPACE_ROOT="${FUDAN_WORKSPACE_ROOT:-${DYNAMIC_HOME}/repos/workspace}"
  if [[ "$WORKSPACE_ROOT" != /mnt/* ]]; then
    if [[ "$WORKSPACE_ROOT_EXPLICIT" == 0 && -d "$FUDAN_WORKSPACE_ROOT/jobs" ]]; then
      export WORKSPACE_ROOT="$FUDAN_WORKSPACE_ROOT"
      if [[ "$REPOS_ROOT_EXPLICIT" == 0 ]]; then
        export REPOS_ROOT="$(cd -- "$WORKSPACE_ROOT/.." && pwd)"
      fi
      workspace_export_pythonpath
    else
      echo "warning: Fudan WORKSPACE_ROOT should be a shared /mnt checkout; current WORKSPACE_ROOT=$WORKSPACE_ROOT" >&2
    fi
  fi
fi

export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTHONUNBUFFERED=1
if [[ -z "${WORKSPACE_ENV_HOME:-}" ]]; then
  if [[ "$WORKSPACE_SHARED_FUDAN_RUNTIME" == 1 ]]; then
    if [[ -n "${WORKSPACE_SKIP_CONDA_ACTIVATE:-}" ]]; then
      WORKSPACE_RUNTIME_PREFIX="${WORKSPACE_PYTHON%/bin/python*}"
      export WORKSPACE_ENV_HOME="${WORKSPACE_RUNTIME_PREFIX%/*}"
    else
      export WORKSPACE_ENV_HOME="${WORKSPACE_CONDA_ENV%/conda}"
    fi
  else
    export WORKSPACE_ENV_HOME="${DYNAMIC_HOME}/envs/${WORKSPACE_CONDA_ENV}"
  fi
fi
export HF_HOME="${HF_HOME:-${WORKSPACE_ENV_HOME}/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export ANYDATASET_HOME="${ANYDATASET_HOME:-${STATIC_HOME}/anydataset}"
export ANYTRAIN_HOME="${ANYTRAIN_HOME:-${WORKSPACE_ENV_HOME}/anytrain}"
export TORCH_HOME="${TORCH_HOME:-${WORKSPACE_ENV_HOME}/torch}"

if [[ "$LOCATION" == "fudan" ]]; then
  export QWEN_TTS_DATASETS_HOME="${QWEN_TTS_DATASETS_HOME:-/mnt/pami201/zhuyin/datasets}"
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
else
  export QWEN_TTS_DATASETS_HOME="${QWEN_TTS_DATASETS_HOME:-${STATIC_HOME}/datasets}"
fi

export QWEN_TTS_SPEAKER_GRID_OFFSET="${QWEN_TTS_SPEAKER_GRID_OFFSET:-${QWEN_TTS_OFFSET:-0}}"
export QWEN_TTS_SPEAKER_GRID_LIMIT="${QWEN_TTS_SPEAKER_GRID_LIMIT:-${QWEN_TTS_LIMIT:-10000}}"
export QWEN_TTS_SPEAKER_GRID_VARIANT="${QWEN_TTS_SPEAKER_GRID_VARIANT:-train_${QWEN_TTS_SPEAKER_GRID_OFFSET}_${QWEN_TTS_SPEAKER_GRID_LIMIT}}"
WORKSPACE_ENV_INITIALIZED=1
