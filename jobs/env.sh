#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_JOBS_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export WORKSPACE_ROOT="${WORKSPACE_ROOT:-$(cd -- "$WORKSPACE_JOBS_DIR/.." && pwd)}"
export REPOS_ROOT="${REPOS_ROOT:-$(cd -- "$WORKSPACE_ROOT/.." && pwd)}"
export WORKSPACE_CONDA_ENV="${WORKSPACE_CONDA_ENV:-py312}"

workspace_conda_activate() {
  if [[ "${CONDA_DEFAULT_ENV:-}" == "$WORKSPACE_CONDA_ENV" ]]; then
    return
  fi

  if [[ -n "${CONDA_EXE:-}" ]]; then
    eval "$("$CONDA_EXE" shell.bash hook)"
  elif command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
  else
    echo "conda is required to activate $WORKSPACE_CONDA_ENV" >&2
    return 1
  fi

  conda activate "$WORKSPACE_CONDA_ENV"
}

if [[ -z "${WORKSPACE_SKIP_CONDA_ACTIVATE:-}" ]]; then
  workspace_conda_activate
fi

export WORKSPACE_PYTHON="${WORKSPACE_PYTHON:-python}"
export LOCATION="${LOCATION:-$("$WORKSPACE_JOBS_DIR/location.sh")}"

WORKSPACE_PYTHONPATH="$WORKSPACE_ROOT/src:$REPOS_ROOT/third_party/anydataset/src:$REPOS_ROOT/third_party/anytrain/src"
if [[ -d "$REPOS_ROOT/third_party/Spark-TTS/sparktts" ]]; then
  WORKSPACE_PYTHONPATH="$WORKSPACE_PYTHONPATH:$REPOS_ROOT/third_party/Spark-TTS"
fi
export PYTHONPATH="$WORKSPACE_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}"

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

export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-${STATIC_HOME}/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export ANYTRAIN_HOME="${ANYTRAIN_HOME:-${STATIC_HOME}/.anytrain}"

if [[ "$LOCATION" == "fudan" ]]; then
  export WMT19_TTS_CHUNKS_ROOT="${WMT19_TTS_CHUNKS_ROOT:-/mnt/pami201/zhuyin/datasets/wmt19_tts_chunks_500k}"
  export WMT19_TTS_PYTHON="${WMT19_TTS_PYTHON:-$WORKSPACE_PYTHON}"
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
fi
