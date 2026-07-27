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
FDU_DATA_ARGS=()

fdu_oracle_data_args() {
  FDU_DATA_ARGS=()
  if [[ -n "${SPEECH_TO_SPEECH_ORACLE_DATA_ROOT:-}" ]]; then
    FDU_DATA_ARGS=("codec_oracle.data.root=${SPEECH_TO_SPEECH_ORACLE_DATA_ROOT}")
  fi
}

fdu_p0_data_args() {
  local key="${1:-data.root}"
  FDU_DATA_ARGS=()
  if [[ -n "${SPEECH_TO_SPEECH_P0_DATA_ROOT:-}" ]]; then
    FDU_DATA_ARGS=("${key}=${SPEECH_TO_SPEECH_P0_DATA_ROOT}")
  fi
}

fdu_stage_data_args() {
  local key="$1"
  FDU_DATA_ARGS=()
  if [[ -n "${SPEECH_TO_SPEECH_STAGE_DATA_ROOT:-}" ]]; then
    FDU_DATA_ARGS=("${key}=${SPEECH_TO_SPEECH_STAGE_DATA_ROOT}")
  fi
}

fdu_qwen_root() {
  local env_name="${1:-SPEECH_TO_SPEECH_STAGE_QWEN_ROOT}"
  local override="${!env_name-}"
  local default_qwen_root="${HF_HUB_CACHE}/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
  if [[ -z "${override}" && -d "${default_qwen_root}" ]]; then
    printf '%s\n' "${default_qwen_root}"
  else
    printf '%s\n' "${override:-Qwen/Qwen3-0.6B}"
  fi
}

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

export SPEECH_TO_SPEECH_ROOT="${SPEECH_TO_SPEECH_ROOT:-${REPOS_ROOT}/speech-to-speech}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTHONUNBUFFERED=1
export SPEECH_TO_SPEECH_PYTHON="${SPEECH_TO_SPEECH_PYTHON:-$WORKSPACE_PYTHON}"
export HF_HOME="${HF_HOME:-${STATIC_HOME}/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export ANYTRAIN_HOME="${ANYTRAIN_HOME:-${STATIC_HOME}/.anytrain}"
export SPEECH_TO_SPEECH_TRAIN_ROOT="${SPEECH_TO_SPEECH_TRAIN_ROOT:-${DYNAMIC_HOME}/train/speech-to-speech}"
export SPEECH_TO_SPEECH_AUDIO_TOKENIZER="${SPEECH_TO_SPEECH_AUDIO_TOKENIZER:-${STATIC_HOME}/bpe/longcat/vocab_100k_minfreq_0_maxlen_none_codes_8192}"
SPEECH_TO_SPEECH_PYTHONPATH="$SPEECH_TO_SPEECH_ROOT/src:$REPOS_ROOT/semantic-acoustic-codec/src:$REPOS_ROOT/UniCodec:$REPOS_ROOT/third_party/LongCat-Audio-Codec:$REPOS_ROOT/third_party/length-based-batching-adapter/src"
export PYTHONPATH="$WORKSPACE_PYTHONPATH:$SPEECH_TO_SPEECH_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}"

if [[ "$LOCATION" == "fudan" ]]; then
  export WMT19_TTS_CHUNKS_ROOT="${WMT19_TTS_CHUNKS_ROOT:-/mnt/pami201/zhuyin/datasets/wmt19_tts_chunks_500k}"
  export WMT19_TTS_PYTHON="${WMT19_TTS_PYTHON:-$WORKSPACE_PYTHON}"
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,2}"
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
fi
