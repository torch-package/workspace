#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_JOBS_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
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
export WORKSPACE_CONDA_ENV="${WORKSPACE_CONDA_ENV:-py312}"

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
  elif [[ -x /home/zhuyin/anaconda3/bin/conda ]]; then
    eval "$(/home/zhuyin/anaconda3/bin/conda shell.bash hook)"
  elif [[ -x /home/zhuyin/miniconda3/bin/conda ]]; then
    eval "$(/home/zhuyin/miniconda3/bin/conda shell.bash hook)"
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

export WORKSPACE_PYTHON="${WORKSPACE_PYTHON:-python}"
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

if [[ "$LOCATION" == "fudan" ]]; then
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
export WORKSPACE_ENV_HOME="${WORKSPACE_ENV_HOME:-${DYNAMIC_HOME}/env/${WORKSPACE_CONDA_ENV}}"
export HF_HOME="${HF_HOME:-${WORKSPACE_ENV_HOME}/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export ANYDATASET_HOME="${ANYDATASET_HOME:-${STATIC_HOME}/anydataset}"
export ANYTRAIN_HOME="${ANYTRAIN_HOME:-${WORKSPACE_ENV_HOME}/anytrain}"
export TORCH_HOME="${TORCH_HOME:-${WORKSPACE_ENV_HOME}/torch}"

if [[ "$LOCATION" == "fudan" ]]; then
  export WMT19_TTS_CHUNKS_ROOT="${WMT19_TTS_CHUNKS_ROOT:-/mnt/pami201/zhuyin/datasets/wmt19_tts_chunks_500k}"
  export WMT19_QWEN_TTS_DATASETS_HOME="${WMT19_QWEN_TTS_DATASETS_HOME:-/mnt/pami201/zhuyin/datasets}"
  export WMT19_TTS_PYTHON="${WMT19_TTS_PYTHON:-$WORKSPACE_PYTHON}"
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
else
  export WMT19_QWEN_TTS_DATASETS_HOME="${WMT19_QWEN_TTS_DATASETS_HOME:-${STATIC_HOME}/datasets}"
fi
