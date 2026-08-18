#!/usr/bin/env bash
set -euo pipefail

# Build one verified US runtime family in a fresh two-level prefix, then publish
# all compatible profile links only after its verifier succeeds.

if [[ $# -ne 3 ]]; then
  echo "usage: $0 PROFILE FAMILY {conda|venv}" >&2
  exit 2
fi

profile_id="$1"
family="$2"
layout="$3"
case "$layout" in
  conda|venv) ;;
  *)
    echo "runtime layout must be conda or venv: $layout" >&2
    exit 2
    ;;
esac

workspace_root="${WORKSPACE_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
env_root="${US_WORKSPACE_ENV_ROOT:-/share5_video/users/yin.zhu/envs}"
base_python="${US_RUNTIME_BASE_PYTHON:-$env_root/py312/bin/python}"
registry="$workspace_root/environments/_common/registry.py"
python_spec="$($base_python "$registry" "$profile_id" python)"
python_version="$($base_python - "$python_spec" <<'PY'
import re
import sys

match = re.search(r"(?:^|,)(?:==|>=)(\d+\.\d+)", sys.argv[1])
if match is None:
    raise SystemExit(f"cannot derive a Conda Python version from {sys.argv[1]!r}")
print(match.group(1))
PY
)"
target="$env_root/$family/$layout"

if [[ ! "$family" =~ ^py[0-9]+-cu[0-9]+([a-z0-9-]+)?$ ]]; then
  echo "invalid US runtime family: $family" >&2
  exit 2
fi
if [[ ! -x "$base_python" ]]; then
  echo "US base Python is not executable: $base_python" >&2
  exit 2
fi
if [[ -e "$target" ]]; then
  if [[ "${US_RUNTIME_REBUILD:-}" != 1 || -f "$target/.workspace-environment.json" ]]; then
    echo "refusing to modify existing runtime prefix: $target" >&2
    exit 2
  fi
  rm -rf "$target"
  if [[ -e "$target" ]]; then
    echo "could not remove incomplete runtime prefix: $target" >&2
    exit 2
  fi
fi

mkdir -p "${target%/*}"
if [[ "$layout" == conda ]]; then
  conda_executable="${WORKSPACE_CONDA_EXE:-$(command -v conda || true)}"
  if [[ -z "$conda_executable" || ! -x "$conda_executable" ]]; then
    echo "a Conda executable is required; set WORKSPACE_CONDA_EXE" >&2
    exit 2
  fi
  "$conda_executable" create --yes --prefix "$target" "python=$python_version"
else
  "$base_python" -m venv "$target"
fi

python_bin="$target/bin/python"
install_args=()
if [[ "${US_RUNTIME_ALLOW_PROBE:-0}" == 1 ]]; then
  install_args+=(--allow-probe)
fi
"$workspace_root/environments/profiles/$profile_id/install.sh" "$python_bin" "${install_args[@]}"
"$python_bin" "$workspace_root/environments/_common/verify.py" "$profile_id"

runtime_id="$("$python_bin" "$workspace_root/environments/_common/registry.py" "$profile_id" runtime)"
runtime_profiles="$("$python_bin" "$workspace_root/environments/_common/registry.py" "$profile_id" profiles)"
"$python_bin" - "$runtime_profiles" "$env_root/by-profile" "$target" <<'PY'
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

profiles = json.loads(sys.argv[1])
index = Path(sys.argv[2])
target = sys.argv[3]
index.mkdir(parents=True, exist_ok=True)
for profile in profiles:
    entry = index / profile
    if entry.exists() and not entry.is_symlink():
        raise RuntimeError(f"refusing to replace non-symlink runtime index entry: {entry}")
    staged = index / f".{profile}.new-{os.getpid()}"
    staged.unlink(missing_ok=True)
    staged.symlink_to(target)
    staged.replace(entry)
    print(f"published {profile} -> {target}")
PY
printf 'published runtime=%s prefix=%s\n' "$runtime_id" "$target"
