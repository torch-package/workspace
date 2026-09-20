"""Smoke-load pinned Seed-TTS Eval splits through the workspace entry.

Writes only into ``ANYDATASET_HOME`` / ``HF_*`` caches under location
``STATIC_HOME``. Login nodes may not be able to write that path; submit it as a
job on the target location instead of running it from a login shell.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Mapping
from typing import cast

from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    Modality,
    Role,
    TextItem,
    TextView,
)

from zhuyin.datasets.seed_tts import SeedTTS

_EXPECTED_COUNTS: Mapping[str, int] = {
    "test_en": 1_088,
    "test_zh": 2_020,
    "test_hard": 400,
    "wenetspeech4tts": 26,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--splits",
        default="test_zh,test_en",
        help="Comma-separated Seed-TTS splits to load (default: test_zh,test_en).",
    )
    args = parser.parse_args(argv)
    splits = [part.strip() for part in args.splits.split(",") if part.strip()]
    if not splits:
        raise SystemExit("at least one split is required")

    print(
        "seed_tts_load_smoke "
        f"static_home={os.environ.get('STATIC_HOME', '')!r} "
        f"anydataset_home={os.environ.get('ANYDATASET_HOME', '')!r} "
        f"hf_home={os.environ.get('HF_HOME', '')!r}",
        flush=True,
    )
    if not os.environ.get("HF_TOKEN") and not os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        raise SystemExit(
            "HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) is required for gated yuekai/seed_tts"
        )

    for split in splits:
        expected = _EXPECTED_COUNTS.get(split)
        if expected is None:
            raise SystemExit(f"unsupported split: {split!r}")
        print(f"phase=load split={split}", flush=True)
        dataset = SeedTTS(split=split).load()
        size = len(dataset)
        print(f"phase=len split={split} size={size} expected={expected}", flush=True)
        if size != expected:
            raise SystemExit(f"SeedTTS({split!r}) size mismatch: got {size}, expected {expected}")
        sample = dataset[0]
        audio = cast("AudioItem", sample[Role.SOURCE, Modality.AUDIO])
        prompt = cast("TextItem", sample[Role.SOURCE, Modality.TEXT])
        target = cast("TextItem", sample[Role.TARGET, Modality.TEXT])
        waveform, sample_rate = audio.views[AudioView.WAVEFORM]
        duration = audio.meta[AudioMeta.DURATION]
        print(
            "phase=sample0 "
            f"split={split} "
            f"keys={sorted(sample)!r} "
            f"sr={sample_rate} "
            f"duration={duration:.4f} "
            f"waveform_shape={tuple(waveform.shape)} "
            f"prompt_chars={len(prompt.views[TextView.TEXT])} "
            f"target_chars={len(target.views[TextView.TEXT])}",
            flush=True,
        )
        if (Role.TARGET, Modality.AUDIO) in sample:
            raise SystemExit(f"SeedTTS({split!r}) unexpectedly exposed TARGET audio")

    print("seed_tts_load_smoke_ok", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
