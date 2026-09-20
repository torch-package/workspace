#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: $0 PROFILE /absolute/path/to/python [--allow-probe]" >&2
  exit 2
fi

profile_id="$1"
target_python="$2"
allow_probe="${3:-}"
common_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
environments_dir="$(cd -- "$common_dir/.." && pwd)"
workspace_root="$(cd -- "$environments_dir/.." && pwd)"
repos_root="$(cd -- "$workspace_root/.." && pwd)"
registry="$common_dir/registry.py"

# Keep isolated runtimes from importing or mutating the user's global site.
export PYTHONNOUSERSITE=1

if [[ "$profile_id" == "stable_codec" ]]; then
  echo "profile stable_codec is a legacy sidecar and intentionally has no supported installer" >&2
  exit 2
fi

if [[ "$target_python" != /* || ! -x "$target_python" ]]; then
  echo "target Python must be an executable absolute path: $target_python" >&2
  exit 2
fi

# The registry is YAML and isolated runtimes are not guaranteed to ship PyYAML.
# Bootstrap the small parser before querying the registry so every runtime can
# use the same installer.
if ! "$target_python" -c 'import yaml' >/dev/null 2>&1; then
  export PIP_INDEX_URL="https://pypi.org/simple"
  unset PIP_EXTRA_INDEX_URL
  "$target_python" -m pip install "pyyaml>=6,<7"
fi

status="$($target_python "$registry" "$profile_id" status)"
runtime_id="$($target_python "$registry" "$profile_id" runtime)"
kind="$($target_python "$registry" "$profile_id" kind)"
python_spec="$($target_python "$registry" "$profile_id" python)"
torch_index="$($target_python "$registry" "$profile_id" torch_index)"
conda_requirements_json="$($target_python "$registry" "$profile_id" conda_requirements)"
pytorch_requirements_json="$($target_python "$registry" "$profile_id" pytorch_requirements)"
runtime_requirements_json="$($target_python "$registry" "$profile_id" runtime_requirements)"
no_build_isolation_requirements_json="$($target_python "$registry" "$profile_id" no_build_isolation_requirements)"
package_requirements_json="$($target_python "$registry" "$profile_id" package_requirements)"
requirements_json="$($target_python "$registry" "$profile_id" requirements)"
if [[ "$status" == "legacy" ]]; then
  echo "profile $profile_id is legacy and intentionally has no supported installer" >&2
  exit 2
fi
if [[ "$status" == "probe" && "$allow_probe" != "--allow-probe" ]]; then
  echo "profile $profile_id is probe-only; pass --allow-probe to acknowledge its unresolved workload status" >&2
  exit 2
fi

"$target_python" - "$python_spec" <<'PY'
import re
import sys

current = sys.version_info[:3]
comparisons = {
    "==": lambda left, right: left == right,
    ">=": lambda left, right: left >= right,
    "<=": lambda left, right: left <= right,
    ">": lambda left, right: left > right,
    "<": lambda left, right: left < right,
}
for clause in sys.argv[1].split(","):
    match = re.fullmatch(r"(==|>=|<=|>|<)(\d+(?:\.\d+){1,2})", clause)
    if match is None:
        raise SystemExit(f"unsupported Python version clause: {clause!r}")
    expected = tuple(int(part) for part in match.group(2).split("."))
    observed = current[: len(expected)]
    if not comparisons[match.group(1)](observed, expected):
        version = ".".join(str(part) for part in current)
        raise SystemExit(f"target Python {version} does not satisfy {sys.argv[1]}")
PY

requirements_file="$(mktemp)"
constraints_file="$(mktemp)"
local_project_build_root=""
cleanup() {
  rm -f "$requirements_file" "$constraints_file"
  if [[ -n "$local_project_build_root" ]]; then
    rm -rf "$local_project_build_root"
  fi
}
trap cleanup EXIT
"$target_python" - "$conda_requirements_json" <<'PY' >"$requirements_file"
import json
import sys

requirements = json.loads(sys.argv[1])
sys.stdout.write("".join(f"{requirement}\n" for requirement in requirements))
PY
if [[ -s "$requirements_file" ]]; then
  profile_prefix="$($target_python -c 'import sys; print(sys.prefix)')"
  if [[ ! -d "$profile_prefix/conda-meta" ]]; then
    echo "profile $profile_id requires a Conda-managed prefix for native dependencies: $profile_prefix" >&2
    exit 2
  fi
  conda_executable="${WORKSPACE_CONDA_EXE:-${CONDA_EXE:-}}"
  if [[ -z "$conda_executable" ]]; then
    conda_executable="$(command -v conda || true)"
  fi
  if [[ -z "$conda_executable" || ! -x "$conda_executable" ]]; then
    echo "profile $profile_id requires conda; set WORKSPACE_CONDA_EXE to its executable" >&2
    exit 2
  fi
  "$conda_executable" install --yes --prefix "$profile_prefix" \
    --file "$requirements_file"
fi

# Build backends such as FlashAttention discover CUDA through ``nvcc`` on PATH.
# Invoking the target interpreter by absolute path does not activate its Conda
# prefix, so make that prefix available for every subsequent pip invocation.
profile_prefix="${profile_prefix:-$($target_python -c 'import sys; print(sys.prefix)')}"
case ":${PATH:-}:" in
  *":$profile_prefix/bin:"*) ;;
  *) export PATH="$profile_prefix/bin${PATH:+:$PATH}" ;;
esac
if [[ -x "$profile_prefix/bin/nvcc" ]]; then
  # Container images can export an older CUDA_HOME even when the target Conda
  # prefix supplies the compiler selected for this runtime.  FlashAttention
  # reads CUDA_HOME before it inspects PATH, so the target compiler must win.
  export CUDA_HOME="$profile_prefix"
  export CUDA_PATH="$profile_prefix"
  export CUDACXX="$profile_prefix/bin/nvcc"
fi
"$target_python" - "$package_requirements_json" <<'PY' >"$constraints_file"
import json
import sys

requirements = json.loads(sys.argv[1])
sys.stdout.write("".join(f"{requirement}\n" for requirement in requirements))
PY
if [[ ! -s "$constraints_file" ]]; then
  echo "profile $profile_id does not define any runtime package constraints" >&2
  exit 2
fi

# Do not inherit constraints from the shell that launched this installer.
unset PIP_CONSTRAINT
# The US task image adds an unreachable NVIDIA package index. All pinned
# runtime dependencies resolve from PyPI, so avoid its retry delay per package.
export PIP_INDEX_URL="https://pypi.org/simple"
unset PIP_EXTRA_INDEX_URL
"$target_python" -m pip install --upgrade "pip>=24" "setuptools>=69" wheel packaging

"$target_python" - "$pytorch_requirements_json" <<'PY' >"$requirements_file"
import json
import sys

requirements = json.loads(sys.argv[1])
sys.stdout.write("".join(f"{requirement}\n" for requirement in requirements))
PY
if [[ -s "$requirements_file" ]]; then
  "$target_python" -m pip install \
    --index-url "${WORKSPACE_TORCH_INDEX_URL:-$torch_index}" \
    -c "$constraints_file" \
    -r "$requirements_file"
fi

"$target_python" - "$runtime_requirements_json" <<'PY' >"$requirements_file"
import json
import sys

requirements = json.loads(sys.argv[1])
sys.stdout.write("".join(f"{requirement}\n" for requirement in requirements))
PY
if [[ -s "$requirements_file" ]]; then
  "$target_python" -m pip install -c "$constraints_file" -r "$requirements_file"
fi
export PIP_CONSTRAINT="$constraints_file"

runtime_installer="$environments_dir/$($target_python "$registry" "$profile_id" runtime_installer)"
WORKSPACE_RUNTIME_ID="$runtime_id" \
WORKSPACE_RUNTIME_PYTHON="$target_python" \
WORKSPACE_RUNTIME_REPOS_ROOT="$repos_root" \
WORKSPACE_PROFILE_ID="$profile_id" \
WORKSPACE_PROFILE_PYTHON="$target_python" \
WORKSPACE_PROFILE_REPOS_ROOT="$repos_root" \
  "$runtime_installer"

requirements="$($target_python - "$requirements_json" "$no_build_isolation_requirements_json" <<'PY'
import json
import sys

from packaging.requirements import Requirement

requirements = json.loads(sys.argv[1])
no_build_isolation = {
    Requirement(requirement).name for requirement in json.loads(sys.argv[2])
}
print(
    "\n".join(
        requirement
        for requirement in requirements
        if Requirement(requirement).name not in no_build_isolation
    )
)
PY
)"
if [[ -n "$requirements" ]]; then
  printf '%s\n' "$requirements" >"$requirements_file"
  "$target_python" -m pip install -r "$requirements_file"
fi

no_build_isolation_requirements="$($target_python - "$no_build_isolation_requirements_json" <<'PY'
import json
import sys

print("\n".join(json.loads(sys.argv[1])))
PY
)"
if [[ -n "$no_build_isolation_requirements" ]]; then
  while IFS= read -r requirement; do
    "$target_python" -m pip install --no-build-isolation -c "$constraints_file" "$requirement"
  done <<<"$no_build_isolation_requirements"
fi

install_workspace_project() {
  local project="$1"
  local extras="${2:-}"
  if [[ "${WORKSPACE_INSTALL_PROJECTS_AS_WHEELS:-0}" != "1" ]]; then
    "$target_python" -m pip install -e "$project"
    return
  fi

  if [[ -z "$local_project_build_root" ]]; then
    local_project_build_root="$(mktemp -d "${TMPDIR:-/tmp}/workspace-projects.XXXXXX")"
  fi
  local project_name
  project_name="$(basename "$project")"
  local staged_project="$local_project_build_root/$project_name"
  local wheel_dir="$local_project_build_root/$project_name-wheels"
  mkdir -p "$wheel_dir"
  cp -R "$project" "$staged_project"
  "$target_python" -m pip wheel --no-deps "$staged_project" --wheel-dir "$wheel_dir"
  local wheel_path
  wheel_path="$(find "$wheel_dir" -maxdepth 1 -type f -name '*.whl' -print -quit)"
  if [[ -z "$wheel_path" ]]; then
    echo "failed to build a wheel for workspace project: $project" >&2
    return 1
  fi
  "$target_python" -m pip install --no-deps --force-reinstall "$wheel_path"
  if [[ -n "$extras" ]]; then
    "$target_python" -m pip install "$staged_project[$extras]"
  fi
}

if [[ "$kind" == "workspace" ]]; then
  anydataset_project="$repos_root/third_party/anydataset"
  if [[ ! -f "$anydataset_project/pyproject.toml" ]]; then
    echo "required workspace project is missing: $anydataset_project" >&2
    exit 2
  fi
  install_workspace_project "$anydataset_project"
fi

if [[ "$kind" == "workspace" ]]; then
  extras_json="$($target_python "$registry" "$profile_id" anytrain_extras)"
  extras="$($target_python - "$extras_json" <<'PY'
import json
import sys

print(",".join(json.loads(sys.argv[1])))
PY
  )"
  anytrain_project="$repos_root/third_party/anytrain"
  if [[ ! -f "$anytrain_project/pyproject.toml" ]]; then
    echo "required AnyTrain project is missing: $anytrain_project" >&2
    exit 2
  fi
  if [[ -n "$extras" ]]; then
    if [[ "${WORKSPACE_INSTALL_PROJECTS_AS_WHEELS:-0}" != "1" ]]; then
      "$target_python" -m pip install -e "$anytrain_project[$extras]"
    else
      install_workspace_project "$anytrain_project" "$extras"
    fi
  else
    install_workspace_project "$anytrain_project"
  fi
fi

if [[ "$kind" == "workspace" ]]; then
  install_workspace_project "$workspace_root"
fi

consumer="${WORKSPACE_PROFILE_CONSUMER:-}"
if [[ -n "$consumer" ]]; then
  if [[ ! -f "$consumer/pyproject.toml" ]]; then
    echo "WORKSPACE_PROFILE_CONSUMER must point to a Python project: $consumer" >&2
    exit 2
  fi
  install_workspace_project "$consumer"
fi

"$target_python" -m pip check
manifest="$($target_python - <<'PY'
import sys
from pathlib import Path

print(Path(sys.prefix) / ".workspace-environment.json")
PY
)"
"$target_python" "$environments_dir/_common/verify.py" \
  "$profile_id" --output "${WORKSPACE_PROFILE_MANIFEST:-$manifest}"
