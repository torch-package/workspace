#!/usr/bin/env bash

# Dispatch the private shell profile matching the runtime or logical location.

source "$WORKSPACE_JOBS_DIR/_locations/us.sh"
source "$WORKSPACE_JOBS_DIR/_locations/fudan.sh"

WORKSPACE_LOCATION_PROFILES=("us" "fudan")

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
