#!/usr/bin/env bash

# Fudan runtime, checkout and resource defaults for jobs/env.sh.

workspace_fudan_detect() {
  [[ -d /mnt ]]
}

workspace_fudan_uses_shared_runtime() {
  if [[ "$workspace_location_explicit" == 1 ]]; then
    [[ "${LOCATION:-}" == "fudan" ]]
    return
  fi
  if [[ "${DYNAMIC_HOME:-}" == /mnt/* ]]; then
    return 0
  fi
  [[ -d /mnt/pami202/zhuyin/dynamic/envs ]]
}

workspace_fudan_configure_runtime() {
  WORKSPACE_SHARED_RUNTIME=1
  export LOCATION="${LOCATION:-fudan}"

  if [[ -z "${WORKSPACE_SKIP_CONDA_ACTIVATE:-}" ]]; then
    if [[ -z "${WORKSPACE_CONDA_ENV:-}" ]]; then
      echo "Fudan jobs require WORKSPACE_CONDA_ENV=/mnt/.../envs/<family>/conda, or an explicit shared WORKSPACE_PYTHON with WORKSPACE_SKIP_CONDA_ACTIVATE=1" >&2
      return 2
    fi
    if [[ "$WORKSPACE_CONDA_ENV" != /mnt/*/envs/*/conda ]]; then
      echo "Fudan WORKSPACE_CONDA_ENV must be a shared /mnt/.../envs/<family>/conda prefix: $WORKSPACE_CONDA_ENV" >&2
      return 2
    fi
    if [[ -n "${WORKSPACE_PYTHON:-}" ]]; then
      if [[ ! -x "$WORKSPACE_PYTHON" || "$WORKSPACE_PYTHON" != "$WORKSPACE_CONDA_ENV"/bin/python* ]]; then
        echo "Fudan WORKSPACE_PYTHON must use the selected shared Conda prefix: $WORKSPACE_CONDA_ENV/bin/python" >&2
        return 2
      fi
    elif [[ ! -x "$WORKSPACE_CONDA_ENV/bin/python" ]]; then
      echo "Fudan shared Conda runtime has no executable Python: $WORKSPACE_CONDA_ENV/bin/python" >&2
      return 2
    fi
    WORKSPACE_RUNTIME_PYTHON="${WORKSPACE_CONDA_ENV}/bin/python"
    return
  fi

  if [[ -z "${WORKSPACE_PYTHON:-}" || ! -x "$WORKSPACE_PYTHON" ]] || {
    [[ "$WORKSPACE_PYTHON" != /mnt/*/envs/*/conda/bin/python* ]] &&
      [[ "$WORKSPACE_PYTHON" != /mnt/*/envs/*/venv/bin/python* ]]
  }; then
    echo "Fudan WORKSPACE_SKIP_CONDA_ACTIVATE requires WORKSPACE_PYTHON under /mnt/.../envs/<family>/{conda,venv}/bin" >&2
    return 2
  fi
}

workspace_fudan_adjust_root() {
  if [[ "$WORKSPACE_SHARED_RUNTIME" != 1 ]]; then
    return
  fi

  local profile_root="${FUDAN_WORKSPACE_ROOT:-${DYNAMIC_HOME}/repos/workspace}"
  if [[ "$WORKSPACE_ROOT" == /mnt/* ]]; then
    return
  fi
  if [[ "$WORKSPACE_ROOT_EXPLICIT" == 0 && -d "$profile_root/jobs" ]]; then
    export WORKSPACE_ROOT="$profile_root"
    if [[ "$REPOS_ROOT_EXPLICIT" == 0 ]]; then
      export REPOS_ROOT="$(cd -- "$WORKSPACE_ROOT/.." && pwd)"
    fi
    workspace_export_pythonpath
    return
  fi
  echo "warning: Fudan WORKSPACE_ROOT should be a shared /mnt checkout; current WORKSPACE_ROOT=$WORKSPACE_ROOT" >&2
}

workspace_fudan_export_runtime_home() {
  if [[ "$WORKSPACE_SHARED_RUNTIME" != 1 ]]; then
    return 1
  fi
  if [[ -n "${WORKSPACE_SKIP_CONDA_ACTIVATE:-}" ]]; then
    local runtime_prefix="${WORKSPACE_PYTHON%/bin/python*}"
    export WORKSPACE_ENV_HOME="${runtime_prefix%/*}"
  else
    export WORKSPACE_ENV_HOME="${WORKSPACE_CONDA_ENV%/conda}"
  fi
}

workspace_fudan_export_defaults() {
  export QWEN_TTS_DATASETS_HOME="${QWEN_TTS_DATASETS_HOME:-/mnt/pami201/zhuyin/datasets}"
  export WMT19_QWEN_SPEECH_LINEAGE="${WMT19_QWEN_SPEECH_LINEAGE:-cycle_v1}"
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
}
