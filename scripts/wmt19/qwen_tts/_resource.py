"""Script-only bridge for Qwen speaker-grid physical resource contracts.

Manifest names, physical roots, variants, and provider factories are producer
and maintenance concerns. They intentionally stay out of the public WMT19
dataset facade; all Qwen speaker-grid scripts cross that private boundary here.
"""

from __future__ import annotations

from collections.abc import Callable
from os import PathLike
from pathlib import Path
from typing import Any

from anydataset.types import Role

from zhuyin.datasets.wmt19 import _qwen_tts_selection as selection_artifact
from zhuyin.datasets.wmt19._qwen_translation_speech import (
    QwenSpeechProviderFactory as _QwenSpeechProviderFactory,
)
from zhuyin.datasets.wmt19._qwen_translation_speech import (
    qwen_speech_provider_id as _qwen_speech_provider_id,
)
from zhuyin.datasets.wmt19._qwen_tts_resource import (
    SPEAKER_GRID_DEFAULT_VARIANT,
    SPEAKER_GRID_MANIFEST_NAME,
    SPEAKER_GRID_SUMMARY_MANIFEST_NAME,
    SPEAKER_GRID_V2_PROVIDER_ID,
    SpeakerGridResource,
    SpeakerGridRow,
)
from zhuyin.datasets.wmt19._qwen_tts_resource import (
    load_speaker_grid_manifest as _load_speaker_grid_manifest,
)
from zhuyin.datasets.wmt19._qwen_tts_resource import (
    published_speaker_grid_variant as _published_speaker_grid_variant,
)
from zhuyin.datasets.wmt19._qwen_tts_resource import (
    speaker_grid_manifest_path as _speaker_grid_manifest_path,
)
from zhuyin.datasets.wmt19._qwen_tts_resource import (
    speaker_grid_resource as _speaker_grid_resource,
)
from zhuyin.datasets.wmt19._qwen_tts_resource import (
    speaker_grid_root as _speaker_grid_root,
)
from zhuyin.datasets.wmt19._qwen_tts_resource import (
    speaker_grid_summary_manifest_path as _speaker_grid_summary_manifest_path,
)

type ProviderFactory = Callable[[str], Any]


def qwen_speech_provider(
    speaker_ids: tuple[str, ...],
    *,
    cache_dir: str | PathLike[str] | None = None,
    local_files_only: bool = True,
    provider_id: str,
) -> ProviderFactory:
    """Construct the pinned Qwen/Opus provider used by grid workflows."""

    return _QwenSpeechProviderFactory(
        speaker_ids,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        provider_id=provider_id,
    )


def qwen_speech_provider_id(*, prefix: str, adapter: str) -> str:
    """Build a versioned Qwen/Opus identity for a grid workflow."""

    return _qwen_speech_provider_id(prefix=prefix, adapter=adapter)


def published_speaker_grid_variant(
    *,
    split: str = "train",
    source_filter: str | None = "default",
    offset: int = 0,
    limit: int = 10_000,
    roles: tuple[Role | str, ...] = (Role.SOURCE, Role.TARGET),
    speaker_ids: tuple[str, ...] = ("vivian", "ryan"),
    provider_id: str = SPEAKER_GRID_V2_PROVIDER_ID,
) -> str:
    """Return the versioned physical variant shared by grid workflows."""

    return _published_speaker_grid_variant(
        split=split,
        source_filter=source_filter,
        offset=offset,
        limit=limit,
        roles=roles,
        speaker_ids=speaker_ids,
        provider_id=provider_id,
    )


def speaker_grid_root(
    root: str | PathLike[str] | None = None,
    *,
    tokenizer: str | None = None,
    variant: str = SPEAKER_GRID_DEFAULT_VARIANT,
) -> Path:
    """Resolve a waveform or tokenizer store for a grid workflow."""

    return _speaker_grid_root(root, tokenizer=tokenizer, variant=variant)


def speaker_grid_resource(tokenizer: str | None = None) -> SpeakerGridResource:
    """Return the physical view contract used by a grid workflow."""

    return _speaker_grid_resource(tokenizer)


def speaker_grid_manifest_path(root: str | PathLike[str]) -> Path:
    """Return the strict JSONL manifest path under ``root``."""

    return _speaker_grid_manifest_path(root)


def speaker_grid_summary_manifest_path(root: str | PathLike[str]) -> Path:
    """Return the summary manifest path under ``root``."""

    return _speaker_grid_summary_manifest_path(root)


def load_speaker_grid_manifest(
    root: Path,
) -> tuple[tuple[str, ...], tuple[SpeakerGridRow, ...]]:
    """Load and validate the WMT19 speaker-grid sidecar contract."""

    return _load_speaker_grid_manifest(root)


__all__ = [
    "SPEAKER_GRID_MANIFEST_NAME",
    "SPEAKER_GRID_SUMMARY_MANIFEST_NAME",
    "SPEAKER_GRID_V2_PROVIDER_ID",
    "SpeakerGridResource",
    "SpeakerGridRow",
    "load_speaker_grid_manifest",
    "published_speaker_grid_variant",
    "qwen_speech_provider",
    "qwen_speech_provider_id",
    "selection_artifact",
    "speaker_grid_manifest_path",
    "speaker_grid_resource",
    "speaker_grid_root",
    "speaker_grid_summary_manifest_path",
]
