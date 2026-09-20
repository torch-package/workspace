#!/usr/bin/env bash
set -euo pipefail

# Re-pin the US glm4 venv only. Workspace / anydataset package metadata stay unpinned
# so other profiles (e.g. bicodec + datasets 5.x) are unaffected.
# Prefer MLP task-node (root): login-user cannot remove root-owned pip leftovers.

venv=${DYNAMIC_HOME}/envs/py312-cu124-glm4/venv
site="$venv/lib/python3.12/site-packages"
py="$venv/bin/python"
pip="$venv/bin/pip"
constraints="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/glm4_datasets_constraints.txt"

printf 'repair_glm4_datasets_start python=%s euid=%s constraints=%s\n' "$py" "${EUID}" "$constraints"
"$py" -c 'import importlib.metadata as m; print("before", m.version("datasets"))'

# Broken partial upgrades leave ~*tasets dirs (often root-owned on task nodes).
shopt -s nullglob
leftovers=("$site"/~*tasets "$site"/~*tasets-*.dist-info "$site"/~)
if ((${#leftovers[@]})); then
  printf 'removing_pip_leftovers count=%s\n' "${#leftovers[@]}"
  ls -ld "${leftovers[@]}"
  rm -rf "${leftovers[@]}"
fi
shopt -u nullglob

"$pip" install --upgrade -c "$constraints" 'datasets' 'huggingface-hub'

# Ensure the live package tree is owned by the shared account after root installs.
if [[ "${EUID}" == 0 ]]; then
  chown -R 1030:1030 \
    "$site/datasets" \
    "$site"/datasets-*.dist-info \
    "$site/huggingface_hub" \
    "$site"/huggingface_hub-*.dist-info \
    2>/dev/null || true
fi

"$py" - <<'PY'
import importlib.metadata as m
print("after", m.version("datasets"), "hub", m.version("huggingface_hub"))
import datasets
assert datasets.__version__ == "3.6.0", datasets.__version__
print("import_ok", datasets.__file__)
PY

printf 'repair_glm4_datasets_complete\n'
