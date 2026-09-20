#!/usr/bin/env bash

# Dispatch the private shell profile matching the runtime or logical location.

source "$WORKSPACE_JOBS_DIR/_locations/fudan.sh"
source "$WORKSPACE_JOBS_DIR/_locations/local.sh"

WORKSPACE_LOCATION_PROFILES=("fudan" "local")

# Read one top-level scalar from a location document.
#
# The YAML documents under ``src/zhuyin/_locations`` are the single source of
# truth for the homes and the detection marker, but location selection and
# runtime bootstrap run before any Python is available. This reads only the
# flat, unquoted ``key: value`` lines those documents keep at column 0 for
# exactly that purpose, so the shell never restates a physical path.
workspace_location_field() {
  local location="$1" field="$2"
  local file="$WORKSPACE_ROOT/src/zhuyin/_locations/${location}.yaml"
  local value
  if [[ ! -f "$file" ]]; then
    echo "workspace location document is missing: $file" >&2
    return 2
  fi
  value="$(sed -n "s/^${field}:[[:space:]]*//p" "$file" | head -n 1)"
  if [[ -z "$value" ]]; then
    echo "workspace location document $file does not declare '$field'" >&2
    return 2
  fi
  printf '%s\n' "$value"
}

workspace_location_detect() {
  local profile
  for profile in "${WORKSPACE_LOCATION_PROFILES[@]}"; do
    if "workspace_${profile}_detect"; then
      printf '%s\n' "$profile"
      return
    fi
  done
  printf '%s\n' "fudan"
}

workspace_location_profile_select_runtime() {
  local profile
  for profile in "${WORKSPACE_LOCATION_PROFILES[@]}"; do
    if "workspace_${profile}_uses_shared_runtime"; then
      WORKSPACE_RUNTIME_PROFILE="$profile"
      return
    fi
  done
  return 1
}

workspace_location_profile_configure_runtime() {
  "workspace_${WORKSPACE_RUNTIME_PROFILE}_configure_runtime"
}

workspace_location_profile_adjust_root() {
  if [[ -z "$WORKSPACE_RUNTIME_PROFILE" ]]; then
    return
  fi
  "workspace_${WORKSPACE_RUNTIME_PROFILE}_adjust_root"
}

workspace_location_profile_export_runtime_home() {
  if [[ -z "$WORKSPACE_RUNTIME_PROFILE" ]]; then
    return 1
  fi
  "workspace_${WORKSPACE_RUNTIME_PROFILE}_export_runtime_home"
}

workspace_location_profile_export_defaults() {
  local hook="workspace_${LOCATION}_export_defaults"
  if ! declare -F "$hook" >/dev/null; then
    return
  fi
  "$hook"
}
