"""Read the fixed US multilingual ASR manifest resources.

This is an intentionally US-only compatibility entrance for three existing
Lhotse/Icefall-style ``CutSet`` JSONL manifests.  It does not download,
rewrite, or cache the source data.  The returned ``IterableAnyDataset`` reads
the gzip stream lazily and exposes each recording as an ``AudioView.FILE``
plus its ``supervisions[].text`` as ``TextView.TEXT``.

The physical paths are deliberately fixed in the US location profile.  On US
development/task nodes, ``/share5`` must be the NFS mount
``datastore.eng-zoom.local:/export/audio_team`` and ``/zoomai`` must be the
pre-mounted US Ceph filesystem.  The loader never mounts these filesystems;
it fails clearly when either the US location or a selected manifest is not
available.  The manifest is metadata: referenced audio files remain on the
same mounts and are loaded later by the audio provider.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal

from anydataset import IterableAnyDataset, Lang, Spec, register_source, resolve_spec
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    Modality,
    Role,
    Sample,
    TextItem,
    TextMeta,
    TextView,
)

from zhuyin.env import Location, location


DATASET_NAME = "us_multilingual_asr"
DEFAULT_MANIFEST = "cmn"
ManifestName = Literal["cmn", "en_800k", "en_280k"]
_SOURCE_KEY = DATASET_NAME
_VERSION = "20260401"
_MANIFESTS: dict[ManifestName, Path] = {
    "cmn": Path(
        "/share5/users/shunfei/icefall-org/egs/multilingual_asr_amd/"
        "ASR/data_pre/cmn/train.ff.20260401.jsonl.gz"
    ),
    "en_800k": Path(
        "/zoomai/asr/data/centralized/en/2025_10_21_Q3_800k_prod_for_s2s/"
        "800k.cleaned_repeated.ctc_filtered.remove_repeat_char."
        "filt_hahaha.filt_name_colon.jsonl.gz"
    ),
    "en_280k": Path(
        "/zoomai/asr/data/centralized/en/2025Q1_280k/"
        "partition.fix.hallucination.fiter_non_en.jsonl.gz"
    ),
}


class _ManifestSource:
    def open(self, spec: Spec) -> "_ManifestRows":
        path = Path(spec.path)
        if not path.is_file():
            raise FileNotFoundError(
                "US multilingual ASR manifest is unavailable: "
                f"{path}. Mount /share5 and /zoomai on a US node first."
            )
        if not path.name.endswith(".jsonl.gz"):
            raise ValueError(f"US multilingual ASR manifest must be .jsonl.gz: {path}")
        return _ManifestRows(path)


@dataclass
class _ManifestRows:
    path: Path

    def __iter__(self) -> Iterator[dict[str, Any]]:
        with gzip.open(self.path, "rt", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in US multilingual ASR manifest "
                        f"{self.path}:{line_number}."
                    ) from exc
                if not isinstance(row, dict):
                    raise TypeError(
                        f"US multilingual ASR row {line_number} must be an object."
                    )
                yield row


@dataclass(frozen=True)
class USMultilingualASR:
    """US-only fixed-path multilingual ASR manifest."""

    manifest: ManifestName = DEFAULT_MANIFEST

    def __post_init__(self) -> None:
        if location() is not Location.US:
            raise RuntimeError(
                "USMultilingualASR is only available on the US location; "
                f"resolved location is {location().value!r}."
            )
        if self.manifest not in _MANIFESTS:
            choices = ", ".join(sorted(_MANIFESTS))
            raise ValueError(f"manifest must be one of: {choices}.")

    @property
    def manifest_path(self) -> Path:
        """Return the fixed US path for the selected manifest."""

        return _MANIFESTS[self.manifest]

    def load(self) -> IterableAnyDataset:
        """Open the gzip JSONL stream lazily as canonical audio/text samples."""

        path = self.manifest_path
        dataset = IterableAnyDataset(
            resolve_spec(
                Spec(
                    source=_SOURCE_KEY,
                    path=str(path),
                    split="train",
                    version=_VERSION,
                )
            ),
            parse_fn=partial(_parse_row, language=_language(self.manifest)),
        )
        dataset.prepare()
        return dataset


def _parse_row(row: Mapping[str, Any], *, language: Lang) -> Sample:
    row_id = _required_string(row, "id")
    duration = row.get("duration")
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or duration <= 0:
        raise ValueError(f"US multilingual ASR row {row_id!r} has invalid duration.")
    recording = row.get("recording")
    if not isinstance(recording, Mapping):
        raise ValueError(f"US multilingual ASR row {row_id!r} has no recording.")
    source = _recording_source(recording, row_id)
    text = _supervision_text(row, row_id)
    return {
        (Role.DEFAULT, Modality.AUDIO): AudioItem(
            views={AudioView.FILE: source},
            meta={AudioMeta.DURATION: float(duration)},
        ),
        (Role.DEFAULT, Modality.TEXT): TextItem(
            views={TextView.TEXT: text},
            meta={TextMeta.LANG: language},
        ),
    }


def _recording_source(recording: Mapping[str, Any], row_id: str) -> str:
    sources = recording.get("sources")
    if not isinstance(sources, list):
        raise ValueError(f"US multilingual ASR row {row_id!r} has no sources.")
    for source in sources:
        if isinstance(source, Mapping) and source.get("type") == "file":
            path = source.get("source")
            if isinstance(path, str) and path:
                return path
    raise ValueError(f"US multilingual ASR row {row_id!r} has no file source.")


def _supervision_text(row: Mapping[str, Any], row_id: str) -> str:
    supervisions = row.get("supervisions")
    if not isinstance(supervisions, list):
        raise ValueError(f"US multilingual ASR row {row_id!r} has no supervisions.")
    texts = [
        item["text"]
        for item in supervisions
        if isinstance(item, Mapping)
        and isinstance(item.get("text"), str)
        and item["text"].strip()
    ]
    if not texts:
        raise ValueError(f"US multilingual ASR row {row_id!r} has no transcript text.")
    return " ".join(texts)


def _required_string(row: Mapping[str, Any], name: str) -> str:
    value = row.get(name)
    if not isinstance(value, str) or not value:
        raise ValueError(f"US multilingual ASR rows require a non-empty {name!r}.")
    return value


def _language(manifest: ManifestName) -> Lang:
    return Lang.ZH if manifest == "cmn" else Lang.EN


register_source(_SOURCE_KEY, _ManifestSource)


__all__ = [
    "DATASET_NAME",
    "DEFAULT_MANIFEST",
    "ManifestName",
    "USMultilingualASR",
]
