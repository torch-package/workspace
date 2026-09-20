#!/usr/bin/env bash
set -euo pipefail

if [[ "${EUID}" != 0 ]]; then
  printf 'ERROR: this maintenance task must run as root (uid 0)\n' >&2
  exit 1
fi

base=${DYNAMIC_HOME}/debug/uniss-probe
paths=(
  "$base/oracle-100-nearest/report.json"
  "$base/oracle-100-nearest-reconstructed/report.json"
)

umask 0000
mkdir -p "$base/oracle-100-nearest" "$base/oracle-100-nearest-reconstructed"
chmod 0755 "$base/oracle-100-nearest" "$base/oracle-100-nearest-reconstructed"

for path in "${paths[@]}"; do
  if [[ -e "$path" ]]; then
    chown 1030:1030 "$path"
    chmod 0644 "$path"
    stat -c 'mode=%a owner=%U:%G path=%n' "$path"
  else
    printf 'missing=%s\n' "$path"
  fi
done

printf 'UniSS neighbor report permission repair complete.\n'
