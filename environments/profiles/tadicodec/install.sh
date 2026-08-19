#!/usr/bin/env bash
set -euo pipefail

environments_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ $# -lt 1 ]]; then
  echo "usage: $0 /absolute/path/to/python [--allow-probe]" >&2
  exit 2
fi

target_python="$1"
if [[ "$target_python" != /* || ! -x "$target_python" ]]; then
  echo "target Python must be an executable absolute path: $target_python" >&2
  exit 2
fi

profile_prefix="$("$target_python" -c 'import sys; print(sys.prefix)')"
if [[ ! -d "$profile_prefix/conda-meta" ]]; then
  echo "TaDiCodec requires a Conda-managed prefix: $profile_prefix" >&2
  exit 2
fi

conda_executable="${WORKSPACE_CONDA_EXE:-${CONDA_EXE:-}}"
if [[ -z "$conda_executable" ]]; then
  conda_executable="$(command -v conda || true)"
fi
if [[ -z "$conda_executable" || ! -x "$conda_executable" ]]; then
  echo "TaDiCodec requires conda; set WORKSPACE_CONDA_EXE" >&2
  exit 2
fi

# The upstream Linux recipe builds FlashAttention from source. Keep the
# compiler inside this prefix instead of relying on a task image's toolkit.
nvcc_executable="$profile_prefix/bin/nvcc"
if [[ ! -x "$nvcc_executable" ]] || ! "$nvcc_executable" --version 2>/dev/null | grep -q 'release 12\.8'; then
  "$conda_executable" install --yes --prefix "$profile_prefix" \
    --override-channels -c nvidia -c conda-forge cuda-nvcc=12.8.93
fi
export PATH="$profile_prefix/bin${PATH:+:$PATH}"
export CUDA_HOME="$profile_prefix"
export CUDA_PATH="$profile_prefix"
export CUDACXX="$nvcc_executable"

exec "$environments_dir/_common/install.sh" tadicodec "$@"
