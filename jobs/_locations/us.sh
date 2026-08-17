#!/usr/bin/env bash

# US runtime, checkout and resource defaults for jobs/env.sh.

workspace_us_detect() {
  [[ -d /share5_video ]]
}

workspace_us_uses_shared_runtime() {
  if [[ "$workspace_location_explicit" == 1 ]]; then
    [[ "${LOCATION:-}" == "us" ]]
    return
  fi
  workspace_us_detect
}

workspace_us_configure_runtime() {
  WORKSPACE_SHARED_RUNTIME=1
  export LOCATION="${LOCATION:-us}"

  if [[ -z "${WORKSPACE_CONDA_ENV:-}" && -z "${WORKSPACE_PYTHON:-}" && -n "${WORKSPACE_PROFILE_ID:-}" ]]; then
    workspace_us_configure_profile_runtime
  fi

  local runtime_root="${WORKSPACE_US_RUNTIME_ROOT:-${DYNAMIC_HOME:-/share5_video/users/yin.zhu}/envs/py312-cu129-torch/conda}"
  if [[ -z "${WORKSPACE_RUNTIME_INDEXED:-}" || "$WORKSPACE_RUNTIME_INDEXED" != 1 ]]; then
    export WORKSPACE_CONDA_ENV="${WORKSPACE_CONDA_ENV:-$runtime_root}"
  fi
  WORKSPACE_RUNTIME_PYTHON="${WORKSPACE_PYTHON:-${WORKSPACE_RUNTIME_PYTHON:-$WORKSPACE_CONDA_ENV/bin/python}}"
  if [[ ! -x "$WORKSPACE_RUNTIME_PYTHON" ]]; then
    echo "US runtime Python is not executable: $WORKSPACE_RUNTIME_PYTHON" >&2
    echo "Set WORKSPACE_PYTHON or WORKSPACE_US_RUNTIME_ROOT before sourcing jobs/env.sh." >&2
    return 2
  fi

  # Some US task nodes expose the shared prefix but not the conda client.
  # Keep those jobs usable through the absolute interpreter path.
  if [[ -z "${WORKSPACE_SKIP_CONDA_ACTIVATE:-}" ]] &&
    [[ -z "${CONDA_EXE:-}" ]] && ! command -v conda >/dev/null 2>&1; then
    export WORKSPACE_SKIP_CONDA_ACTIVATE=1
  fi
}

workspace_us_configure_profile_runtime() {
  local profile_id="$WORKSPACE_PROFILE_ID"
  if [[ ! "$profile_id" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    echo "invalid US WORKSPACE_PROFILE_ID for runtime lookup: $profile_id" >&2
    return 2
  fi

  local env_root="${US_WORKSPACE_ENV_ROOT:-/share5_video/users/yin.zhu/envs}"
  if [[ "$env_root" != /* ]]; then
    echo "US_WORKSPACE_ENV_ROOT must be an absolute path: $env_root" >&2
    return 2
  fi
  local entry="$env_root/by-profile/$profile_id"
  if [[ ! -L "$entry" ]]; then
    echo "US runtime index entry must be a symlink for WORKSPACE_PROFILE_ID=$profile_id: $entry" >&2
    return 2
  fi

  local runtime_prefix
  runtime_prefix="$(cd -P -- "$entry" 2>/dev/null && pwd)" || {
    echo "US runtime index entry is not a readable directory for WORKSPACE_PROFILE_ID=$profile_id: $entry" >&2
    return 2
  }
  if [[ ! -x "$runtime_prefix/bin/python" ]]; then
    echo "US runtime index entry has no executable Python for WORKSPACE_PROFILE_ID=$profile_id: $runtime_prefix/bin/python" >&2
    return 2
  fi

  if [[ -d "$runtime_prefix/conda-meta" && ! -f "$runtime_prefix/pyvenv.cfg" ]]; then
    WORKSPACE_RUNTIME_INDEXED=1
    export WORKSPACE_CONDA_ENV="$runtime_prefix"
    WORKSPACE_RUNTIME_PYTHON="$runtime_prefix/bin/python"
    return
  fi
  if [[ -f "$runtime_prefix/pyvenv.cfg" && ! -d "$runtime_prefix/conda-meta" ]]; then
    WORKSPACE_RUNTIME_INDEXED=1
    export WORKSPACE_SKIP_CONDA_ACTIVATE=1
    export WORKSPACE_PYTHON="$runtime_prefix/bin/python"
    WORKSPACE_RUNTIME_PYTHON="$runtime_prefix/bin/python"
    return
  fi

  echo "US runtime index entry must resolve to exactly one Conda or venv prefix for WORKSPACE_PROFILE_ID=$profile_id: $runtime_prefix" >&2
  return 2
}

workspace_us_adjust_root() {
  if [[ "$WORKSPACE_SHARED_RUNTIME" != 1 ]]; then
    return
  fi

  local profile_root="${US_WORKSPACE_ROOT:-${DYNAMIC_HOME}/repos/workspace}"
  if [[ "$WORKSPACE_ROOT" == /share5_video/* ]]; then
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
  echo "warning: US WORKSPACE_ROOT should be a shared /share5_video checkout; current WORKSPACE_ROOT=$WORKSPACE_ROOT" >&2
}

workspace_us_export_runtime_home() {
  if [[ "$WORKSPACE_SHARED_RUNTIME" != 1 ]]; then
    return 1
  fi
  if [[ -n "${WORKSPACE_ENV_HOME:-}" ]]; then
    return
  fi
  if [[ -n "${WORKSPACE_SKIP_CONDA_ACTIVATE:-}" && "$WORKSPACE_PYTHON" == */bin/python* ]]; then
    export WORKSPACE_ENV_HOME="${WORKSPACE_PYTHON%/bin/python*}"
  else
    export WORKSPACE_ENV_HOME="${WORKSPACE_CONDA_ENV}"
  fi
}
