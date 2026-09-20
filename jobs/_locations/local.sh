#!/usr/bin/env bash

# Local development location: its own homes and no shared runtime.

workspace_local_detect() {
  local marker
  marker="$(workspace_location_field local marker 2>/dev/null)" || return 1
  [[ -d "$marker" ]]
}

workspace_local_uses_shared_runtime() {
  return 1
}
