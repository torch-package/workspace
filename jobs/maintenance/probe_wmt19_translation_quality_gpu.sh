#!/usr/bin/env bash
set -Eeuo pipefail

umask 0000

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

log_path="${WMT19_TRANSLATION_QUALITY_GPU_PROBE_LOG:-/share5_video/users/yin.zhu/debug/wmt19-translation-quality-gpu-probe.log}"
mkdir -p "$(dirname -- "$log_path")"
exec > >(tee -a "$log_path") 2>&1

export TF_USE_LEGACY_KERAS="${TF_USE_LEGACY_KERAS:-1}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"

echo "probe_start=$(date -u +%FT%TZ) host=$(hostname)"
echo "python=$WORKSPACE_PYTHON"
echo "workspace_profile=${WORKSPACE_PROFILE_ID:-}"
echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-}"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi -L || true
fi

timeout --kill-after=10s 180s "$WORKSPACE_PYTHON" - <<'PY'
from __future__ import annotations

import importlib.metadata
import os
import socket
import sys

import tensorflow as tf
import torch
from anydataset import Lang
from anydataset.quality import BicleanerAIScorer

from zhuyin.models import WMT19_BICLEANER


def version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "missing"


print(f"python={sys.executable}", flush=True)
print(f"host={socket.gethostname()}", flush=True)
print(f"torch={torch.__version__} torch_cuda={torch.version.cuda}", flush=True)
print(f"tensorflow={tf.__version__}", flush=True)
print(f"bicleaner_ai={version('bicleaner-ai')}", flush=True)
print(f"tf_keras={version('tf-keras')}", flush=True)
print(f"cuda_available={torch.cuda.is_available()}", flush=True)
if not torch.cuda.is_available():
    raise RuntimeError("GPU probe failed: PyTorch does not see CUDA.")
print(f"torch_device_count={torch.cuda.device_count()}", flush=True)
print(f"torch_device_0={torch.cuda.get_device_name(0)}", flush=True)
physical = tuple(tf.config.list_physical_devices("GPU"))
print(f"tensorflow_gpus={physical}", flush=True)
if not physical:
    raise RuntimeError("GPU probe failed: TensorFlow does not see a GPU.")

model_path = WMT19_BICLEANER.ensure()
print(f"bicleaner_model={model_path}", flush=True)
scorer = BicleanerAIScorer(
    model=WMT19_BICLEANER.repo,
    revision=WMT19_BICLEANER.revision,
    model_path=model_path,
    package_version="3.6",
    source_lang=Lang.EN,
    target_lang=Lang.ZH,
    device="cuda:0",
)
scores = scorer.call_batch(
    ("This is a small GPU environment probe.",),
    ("这是一个小型 GPU 环境探针。",),
)
print(f"bicleaner_scores={scores}", flush=True)
print("probe_ok=1", flush=True)
PY

echo "probe_finish=$(date -u +%FT%TZ)"
