#!/usr/bin/env bash
set -euo pipefail

: "${WORKSPACE_RUNTIME_PYTHON:?common installer must set WORKSPACE_RUNTIME_PYTHON}"
: "${PIP_CONSTRAINT:?common installer must set PIP_CONSTRAINT}"

# causal-conv1d builds from source against the prefix's own Torch and NVCC and
# hard-codes its own -gencode list (sm_75/80/87 plus the newer datacenter
# architectures), so one build serves every Fudan adapter. Build on the oldest
# supported OS so the binaries load everywhere. The arch list below only
# matters if flash-attn ever falls back to a source build: its default follows
# the build host's visible GPU, which would leave the other hosts without
# kernels.
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;8.6;8.9}"
# causal-conv1d's setup.py first tries a prebuilt wheel on GitHub Releases and
# aborts when that host is unreachable instead of falling back to nvcc.
export CAUSAL_CONV1D_FORCE_BUILD=TRUE

# conda's CUDA packages keep the runtime headers under targets/<arch>/include
# and the libraries under lib/, and expose both only through environment
# activation. This installer runs through an absolute interpreter without
# activating, so feed them to the host compiler and linker directly; nvcc
# finds its own headers.
if [[ -d "${CUDA_HOME:-}/targets" ]]; then
  cuda_targets="$(cd "${CUDA_HOME}/targets" && ls -d -- *-linux | head -n 1)"
  export CPATH="${CUDA_HOME}/targets/${cuda_targets}/include${CPATH:+:${CPATH}}"
  export LIBRARY_PATH="${CUDA_HOME}/lib${LIBRARY_PATH:+:${LIBRARY_PATH}}"
fi

# flash-attn imports Torch and psutil while selecting its matching prebuilt wheel.
"$WORKSPACE_RUNTIME_PYTHON" -m pip install \
  --no-build-isolation "psutil>=5.9"
"$WORKSPACE_RUNTIME_PYTHON" -m pip install \
  --no-build-isolation "causal-conv1d==1.7.0"
"$WORKSPACE_RUNTIME_PYTHON" -m pip install \
  --no-build-isolation "flash-attn==2.8.3"
