#!/usr/bin/env bash
set -Eeuo pipefail

# Prepare the isolated Qwen3 WMT19 translation producer runtime prefix.
# Production jobs consume the verified profile without installing at launch.
umask 000

base_python="${QWEN_TRANSLATION_BASE_PYTHON:?set QWEN_TRANSLATION_BASE_PYTHON to the base runtime python}"
target_env="${QWEN_TRANSLATION_ENV:?set QWEN_TRANSLATION_ENV to the prefix to build}"
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
workspace_root="${WORKSPACE_ROOT:-$repo_root}"

if [[ ! -x "$base_python" ]]; then
  echo "base Python is not executable: $base_python" >&2
  exit 2
fi
if [[ ! -x "$workspace_root/environments/profiles/qwen_translation/install.sh" ]]; then
  echo "Qwen translation profile installer is missing under: $workspace_root" >&2
  exit 2
fi

if [[ -e "$target_env" ]]; then
  python_bin="$target_env/bin/python"
  if [[ ! -x "$python_bin" ]]; then
    echo "target environment exists but its Python is missing: $python_bin" >&2
    exit 2
  fi
else
  "$base_python" -m venv "$target_env"
  python_bin="$target_env/bin/python"
fi

"$workspace_root/environments/profiles/qwen_translation/install.sh" "$python_bin"

"$python_bin" "$workspace_root/environments/_common/verify.py" qwen_translation
