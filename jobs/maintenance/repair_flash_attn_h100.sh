#!/usr/bin/env bash
set -Eeuo pipefail

prefix="${US_RUNTIME_PREFIX:-${DYNAMIC_HOME}/envs/py312-cu129-torch/conda}"
python_bin="$prefix/bin/python"
log_path="${REPAIR_LOG:-${DYNAMIC_HOME}/debug/speech-to-speech/h100-flash-repair.log}"
mkdir -p "$(dirname "$log_path")"
exec > >(tee "$log_path") 2>&1

export PATH="$prefix/bin:/usr/bin:${PATH:-}"
# The task-node system compiler targets the node's glibc baseline.  The
# Conda GCC sysroot is newer and emits __libc_single_threaded@GLIBC_2.32.
export CC="/usr/bin/gcc"
export CXX="/usr/bin/g++"
export CUDAHOSTCXX="/usr/bin/g++"
export CUDA_HOME="$prefix"
export CUDA_PATH="$prefix"
export CUDACXX="$prefix/bin/nvcc"
cuda_include="$prefix/targets/x86_64-linux/include"
[[ -f "$cuda_include/cuda_runtime_api.h" ]]
# NVIDIA's Conda packages put toolkit headers below targets/. PyTorch's
# extension helper only adds $CUDA_HOME/include, so inject this path for the
# host C++ compilation as well.
export CFLAGS="-I$cuda_include${CFLAGS:+ $CFLAGS}"
export CXXFLAGS="-I$cuda_include${CXXFLAGS:+ $CXXFLAGS}"
export CPATH="$cuda_include${CPATH:+:$CPATH}"
export LDFLAGS="-L$prefix/lib${LDFLAGS:+ $LDFLAGS}"
export TORCH_CUDA_ARCH_LIST="9.0"
export MAX_JOBS="${MAX_JOBS:-8}"
export PIP_CONFIG_FILE=/dev/null
export PIP_NO_CACHE_DIR=1
export PIP_NO_BINARY=flash-attn
export FLASH_ATTENTION_FORCE_BUILD=TRUE
build_root="$(mktemp -d /tmp/flash-attn-build.XXXXXX)"
trap 'rm -rf "$build_root"' EXIT
export TORCH_EXTENSIONS_DIR="$build_root/torch_extensions"

echo "compiler: $CC / $CXX"
"$CC" --version | head -1
"$CXX" --version | head -1
"$CUDACXX" --version | tail -1
"$python_bin" -m pip uninstall -y flash-attn
"$python_bin" -m pip install -v --no-cache-dir --no-binary flash-attn --no-build-isolation --no-deps --force-reinstall flash-attn==2.8.3
"$python_bin" -c 'import flash_attn, flash_attn_2_cuda; print(flash_attn.__version__); print(flash_attn_2_cuda.__file__)'
