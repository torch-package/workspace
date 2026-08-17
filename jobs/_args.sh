#!/usr/bin/env bash

jobs_reject_options() {
  local launcher="$1"
  shift

  local -a options=()
  while [[ $# -gt 0 && "$1" != -- ]]; do
    options+=("$1")
    shift
  done
  if [[ $# -eq 0 ]]; then
    echo "$launcher: internal error: missing argument separator" >&2
    return 2
  fi
  shift

  local argument option
  for argument in "$@"; do
    for option in "${options[@]}"; do
      if [[ "$argument" == "$option" || "$argument" == "$option="* ]]; then
        echo "$launcher: $option is fixed by this launcher and cannot be overridden" >&2
        return 2
      fi
    done
  done
}

jobs_require_profile() {
  local launcher="$1"
  local profile="$2"
  if [[ -n "${WORKSPACE_PROFILE_ID:-}" && "$WORKSPACE_PROFILE_ID" != "$profile" ]]; then
    echo "$launcher: WORKSPACE_PROFILE_ID=$WORKSPACE_PROFILE_ID conflicts with required profile $profile" >&2
    return 2
  fi
  export WORKSPACE_PROFILE_ID="$profile"
}

jobs_option_value() {
  local launcher="$1"
  local option="$2"
  local value="$3"
  shift 3

  local argument expecting=0
  for argument in "$@"; do
    if [[ "$expecting" == 1 ]]; then
      value="$argument"
      expecting=0
    elif [[ "$argument" == "$option" ]]; then
      expecting=1
    elif [[ "$argument" == "$option="* ]]; then
      value="${argument#*=}"
    fi
  done
  if [[ "$expecting" == 1 ]]; then
    echo "$launcher: $option requires a value" >&2
    return 2
  fi
  printf '%s\n' "$value"
}
