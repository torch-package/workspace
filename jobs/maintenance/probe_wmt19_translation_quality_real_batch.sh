#!/usr/bin/env bash
set -Eeuo pipefail

umask 0000

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

log_path="${WMT19_TRANSLATION_QUALITY_REAL_BATCH_PROBE_LOG:-/share5_video/users/yin.zhu/debug/wmt19-translation-quality-real-batch-probe.log}"
mkdir -p "$(dirname -- "$log_path")"
exec > >(tee -a "$log_path") 2>&1

export TF_USE_LEGACY_KERAS="${TF_USE_LEGACY_KERAS:-1}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-2}"

echo "probe_start=$(date -u +%FT%TZ) host=$(hostname)"
echo "python=$WORKSPACE_PYTHON"
echo "translation_root=${WMT19_TRANSLATION_ROOT:-}"
echo "translation_split=${WMT19_TRANSLATION_SPLIT:-validation}"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi -L || true
fi

timeout --kill-after=10s 480s "$WORKSPACE_PYTHON" - <<'PY'
from __future__ import annotations

import os
import time
from pathlib import Path

import torch
from anydataset import Lang
from anydataset.quality import BicleanerAIScorer
from anydataset.types import Modality, Role, TextItem, TextView

from zhuyin.datasets.wmt19 import translations
from zhuyin.models import WMT19_BICLEANER


if not torch.cuda.is_available():
    raise RuntimeError("real-batch probe requires CUDA")
print(f"torch={torch.__version__} cuda={torch.version.cuda}", flush=True)
print(f"gpu={torch.cuda.get_device_name(0)}", flush=True)

root = os.environ.get("WMT19_TRANSLATION_ROOT")
if not root:
    raise RuntimeError("WMT19_TRANSLATION_ROOT is required")
split = os.environ.get("WMT19_TRANSLATION_SPLIT", "validation")
sample_limit = int(os.environ.get("WMT19_TRANSLATION_QUALITY_PROBE_SAMPLES", "1024"))
batch_sizes = tuple(
    int(value)
    for value in os.environ.get(
        "WMT19_TRANSLATION_QUALITY_PROBE_BATCH_SIZES", "16,64,128,256,512,1024"
    ).split(",")
)

resource = translations(root=Path(root), split=split, filter=None)
model_path = WMT19_BICLEANER.ensure()
print(f"bicleaner_model={model_path}", flush=True)


def texts(branch: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if branch == "zh-en":
        source, target = Lang.ZH, Lang.EN
    elif branch == "en-zh":
        source, target = Lang.EN, Lang.ZH
    else:
        raise ValueError(branch)
    reader = resource.direction(source=source, target=target).open_live(
        timeout=120,
        poll_interval=1.0,
    )
    try:
        count = min(sample_limit, len(reader))
        if count < sample_limit:
            raise RuntimeError(
                f"{branch} has only {count} visible samples; expected {sample_limit}"
            )
        source_texts: list[str] = []
        target_texts: list[str] = []
        for index in range(count):
            sample = reader[index]
            source_item = sample.get((Role.SOURCE, Modality.TEXT))
            target_item = sample.get((Role.TARGET, Modality.TEXT))
            if not isinstance(source_item, TextItem) or not isinstance(target_item, TextItem):
                raise TypeError(f"{branch} sample {index} has no source/target text")
            source_text = source_item.views.get(TextView.TEXT)
            target_text = target_item.views.get(TextView.TEXT)
            if not isinstance(source_text, str) or not isinstance(target_text, str):
                raise TypeError(f"{branch} sample {index} text is not a string")
            source_texts.append(source_text)
            target_texts.append(target_text)
        return tuple(source_texts), tuple(target_texts)
    finally:
        close = getattr(reader, "close", None)
        if close is not None:
            close()


for branch in ("zh-en", "en-zh"):
    source_texts, target_texts = texts(branch)
    print(f"samples_loaded branch={branch} count={len(source_texts)}", flush=True)
    scorer = BicleanerAIScorer(
        model=WMT19_BICLEANER.repo,
        revision=WMT19_BICLEANER.revision,
        model_path=model_path,
        package_version="3.6",
        source_lang=Lang.EN,
        target_lang=Lang.ZH,
        device="cuda:0",
    )
    for batch_size in batch_sizes:
        started = time.monotonic()
        scores_seen = 0
        for start in range(0, len(source_texts), batch_size):
            stop = min(start + batch_size, len(source_texts))
            scores = scorer.call_batch(
                target_texts[start:stop],
                source_texts[start:stop],
            )
            scores_seen += len(scores)
        elapsed = time.monotonic() - started
        print(
            f"batch_ok branch={branch} batch_size={batch_size} "
            f"scores={scores_seen} elapsed_seconds={elapsed:.3f}",
            flush=True,
        )

print("real_batch_probe_ok=1", flush=True)
PY

echo "probe_finish=$(date -u +%FT%TZ)"
