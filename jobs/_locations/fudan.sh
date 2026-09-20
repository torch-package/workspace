#!/usr/bin/env bash

# Fudan runtime, checkout and mirror defaults for jobs/env.sh.

workspace_fudan_detect() {
  local marker
  marker="$(workspace_location_field fudan marker 2>/dev/null)" || return 1
  [[ -d "$marker" ]]
}

# The shared-mount prefix lives in fudan.yaml; the shell never restates it.
workspace_fudan_marker() {
  workspace_location_field fudan marker
}

workspace_fudan_uses_shared_runtime() {
  if [[ "$workspace_location_explicit" == 1 ]]; then
    [[ "${LOCATION:-}" == "fudan" ]]
    return
  fi
  local marker
  marker="$(workspace_fudan_marker 2>/dev/null)" || return 1
  if [[ "${DYNAMIC_HOME:-}" == "$marker"/* ]]; then
    return 0
  fi
  local fudan_dynamic
  fudan_dynamic="$(workspace_location_field fudan dynamic 2>/dev/null)" || return 1
  [[ -d "$fudan_dynamic/envs" ]]
}

workspace_fudan_configure_runtime() {
  WORKSPACE_SHARED_RUNTIME=1
  export LOCATION="${LOCATION:-fudan}"

  local marker
  marker="$(workspace_fudan_marker)" || return 2

  if [[ -z "${WORKSPACE_CONDA_ENV:-}" && -z "${WORKSPACE_PYTHON:-}" && -n "${WORKSPACE_PROFILE_ID:-}" ]]; then
    workspace_fudan_configure_profile_runtime
  fi

  if [[ -z "${WORKSPACE_SKIP_CONDA_ACTIVATE:-}" ]]; then
    if [[ -z "${WORKSPACE_CONDA_ENV:-}" ]]; then
      echo "Fudan jobs without WORKSPACE_PROFILE_ID require WORKSPACE_CONDA_ENV=<shared-root>/envs/<family>/conda, or an explicit shared WORKSPACE_PYTHON with WORKSPACE_SKIP_CONDA_ACTIVATE=1" >&2
      return 2
    fi
    if [[ "$WORKSPACE_RUNTIME_INDEXED" != 1 && "$WORKSPACE_CONDA_ENV" != "$marker"/*/envs/*/conda ]]; then
      echo "Fudan WORKSPACE_CONDA_ENV must be a shared <shared-root>/envs/<family>/conda prefix: $WORKSPACE_CONDA_ENV" >&2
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
    [[ "$WORKSPACE_RUNTIME_INDEXED" != 1 ]] &&
    [[ "$WORKSPACE_PYTHON" != "$marker"/*/envs/*/conda/bin/python* ]] &&
      [[ "$WORKSPACE_PYTHON" != "$marker"/*/envs/*/venv/bin/python* ]]
  }; then
    echo "Fudan WORKSPACE_SKIP_CONDA_ACTIVATE requires WORKSPACE_PYTHON under <shared-root>/envs/<family>/{conda,venv}/bin" >&2
    return 2
  fi
}

workspace_fudan_configure_profile_runtime() {
  local profile_id="$WORKSPACE_PROFILE_ID"
  if [[ ! "$profile_id" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    echo "invalid Fudan WORKSPACE_PROFILE_ID for runtime lookup: $profile_id" >&2
    return 2
  fi

  local fudan_dynamic
  fudan_dynamic="$(workspace_location_field fudan dynamic)" || return 2
  local env_root="${FUDAN_WORKSPACE_ENV_ROOT:-$fudan_dynamic/envs}"
  if [[ "$env_root" != /* ]]; then
    echo "FUDAN_WORKSPACE_ENV_ROOT must be an absolute path: $env_root" >&2
    return 2
  fi
  local entry="$env_root/by-profile/$profile_id"
  if [[ ! -L "$entry" ]]; then
    echo "Fudan runtime index entry must be a symlink for WORKSPACE_PROFILE_ID=$profile_id: $entry" >&2
    return 2
  fi

  local runtime_prefix
  runtime_prefix="$(cd -P -- "$entry" 2>/dev/null && pwd)" || {
    echo "Fudan runtime index entry is not a readable directory for WORKSPACE_PROFILE_ID=$profile_id: $entry" >&2
    return 2
  }
  if [[ ! -x "$runtime_prefix/bin/python" ]]; then
    echo "Fudan runtime index entry has no executable Python for WORKSPACE_PROFILE_ID=$profile_id: $runtime_prefix/bin/python" >&2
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
    return
  fi

  echo "Fudan runtime index entry must resolve to exactly one Conda or venv prefix for WORKSPACE_PROFILE_ID=$profile_id: $runtime_prefix" >&2
  return 2
}

workspace_fudan_adjust_root() {
  if [[ "$WORKSPACE_SHARED_RUNTIME" != 1 ]]; then
    return
  fi

  local profile_root="${FUDAN_WORKSPACE_ROOT:-${DYNAMIC_HOME}/repos/workspace}"
  local marker
  marker="$(workspace_fudan_marker 2>/dev/null)" || return 2
  if [[ "$WORKSPACE_ROOT" == "$marker"/* ]]; then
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
  echo "warning: Fudan WORKSPACE_ROOT should live on the shared mount; current WORKSPACE_ROOT=$WORKSPACE_ROOT" >&2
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
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
}
