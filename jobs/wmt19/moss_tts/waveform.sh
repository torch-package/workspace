#!/usr/bin/env bash
set -Eeuo pipefail

umask 000
log_path="${WMT19_MOSS_WAVEFORM_DEBUG_LOG:-/share5_video/users/yin.zhu/debug/wmt19-moss-tts-waveform.log}"
mkdir -p "$(dirname -- "$log_path")"
exec >"$log_path" 2>&1

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"
cd "$WORKSPACE_ROOT"

echo "started=$(date -u +%FT%TZ)"
echo "python=$WORKSPACE_PYTHON"
echo "colddata_root=/zoomai/colddata/video/yin.zhu/datasets/text_to_speech/moss_tts_us_export"

"$WORKSPACE_PYTHON" - <<'PY'
from __future__ import annotations

import os

from anydataset.types import AudioItem, AudioView, Modality, Role, TextItem, TextView

from zhuyin.datasets.wmt19.us_moss_tts import us_moss_tts

dataset = us_moss_tts()
sample_limit = max(1, int(os.environ.get("WMT19_MOSS_WAVEFORM_DEBUG_SAMPLES", "2")))
print(f"dataset_type={type(dataset).__name__}", flush=True)
print(f"dataset_length={len(dataset)}", flush=True)
for index in range(min(sample_limit, len(dataset))):
    sample = dataset[index]
    print(f"sample[{index}].keys={sorted((role.value, modality.value) for role, modality in sample)}", flush=True)
    for role in (Role.SOURCE, Role.TARGET):
        text = sample[role, Modality.TEXT]
        audio = sample[role, Modality.AUDIO]
        assert isinstance(text, TextItem)
        assert isinstance(audio, AudioItem)
        waveform, sample_rate = audio.views[AudioView.WAVEFORM]
        print(
            f"sample[{index}].{role.value}.text_len={len(text.views[TextView.TEXT])} "
            f"waveform_shape={tuple(waveform.shape)} sample_rate={sample_rate}",
            flush=True,
        )
print("status=ok", flush=True)
PY

echo "finished=$(date -u +%FT%TZ)"
