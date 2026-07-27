"""Load prepared Qwen TTS stores and fixed-speaker codec units.

The materialization workflow lives in scripts. This module only resolves
prepared stores and returns logical datasets. The codec unit store persists
anytrain SemanticAcousticCodes tensors instead of defining another codec
protocol in workspace. Cross-text pairing is deterministic over the prepared
store order and preserves both complete source samples.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from anydataset import AnyDataset, Source, Spec
from anydataset.dataset import GroupedSpeakerAudioDataset, TextRef
from anydataset.types import Modality, Role
from torch import Tensor

if TYPE_CHECKING:
    from anytrain.codec import SemanticAcousticCodes

QWEN_FIXED_SPEAKER_CODEC_ROOT_ENV = "QWEN_FIXED_SPEAKER_CODEC_ROOT"
QWEN_FIXED_SPEAKER_CODEC_DATASET = "qwen_fixed_speaker_codec"
QWEN_FIXED_SPEAKER_CODEC_SCHEMA_VERSION = 1
MANIFEST_NAME = "manifest.json"
PAYLOAD_NAME = "samples.pt"


def qwen_tts_speaker_grid(
    *,
    root: str | PathLike[str],
    speaker_ids: Sequence[str],
    split: str = "train",
    text_ref: TextRef = (Role.DEFAULT, Modality.TEXT),
    audio_ref: tuple[Role, Modality] = (Role.DEFAULT, Modality.AUDIO),
) -> GroupedSpeakerAudioDataset:
    """Load one expanded Qwen TTS store grouped by source text index."""

    dataset = AnyDataset(
        Spec(
            source=Source.STORE,
            path=str(Path(root).expanduser()),
            split=split,
        )
    )
    return GroupedSpeakerAudioDataset(
        dataset,
        speaker_ids,
        text_ref=text_ref,
        audio_ref=audio_ref,
    )


@dataclass(frozen=True)
class QwenFixedSpeakerCodecSample:
    utterance_id: str
    speaker_id: str
    text: str
    sample_rate: int
    codec: str
    semantic_units: Tensor
    acoustic_units: Tensor
    duration: float
    split: str

    @property
    def codes(self) -> SemanticAcousticCodes:
        from anytrain.codec import SemanticAcousticCodes

        return SemanticAcousticCodes(
            semantic=self.semantic_units,
            acoustic=self.acoustic_units,
        )


@dataclass(frozen=True)
class QwenFixedSpeakerCodecPairSample:
    target_index: int
    reference_index: int
    target: QwenFixedSpeakerCodecSample
    reference: QwenFixedSpeakerCodecSample


class QwenFixedSpeakerCodecDataset:
    """Map-style dataset backed by an offline fixed-speaker codec-unit store."""

    def __init__(
        self,
        root: str | PathLike[str],
        *,
        codec: str,
        split: str = "train",
    ) -> None:
        self.root = _store_root(root, codec=codec, split=split)
        self.manifest = _manifest(self.root)
        self.codec = _manifest_value(self.manifest, "codec")
        self.split = _manifest_value(self.manifest, "split")
        if self.codec != codec:
            raise ValueError(
                f"fixed-speaker codec store has codec {self.codec!r}, expected {codec!r}."
            )
        if self.split != split:
            raise ValueError(
                f"fixed-speaker codec store has split {self.split!r}, expected {split!r}."
            )
        self.samples = tuple(
            _sample(item, codec=codec, split=split) for item in _payload(self.root)
        )
        expected = _positive_int(self.manifest.get("sample_count"), name="sample_count")
        if len(self.samples) != expected:
            raise ValueError(
                f"fixed-speaker codec payload contains {len(self.samples)} samples, "
                f"manifest declares {expected}."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> QwenFixedSpeakerCodecSample:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError("fixed-speaker codec sample index out of range.")
        return self.samples[index]


class QwenFixedSpeakerCodecPairDataset:
    """Pair each sample with the next valid cross-text sample in source order."""

    def __init__(self, source: QwenFixedSpeakerCodecDataset) -> None:
        self.source = source
        self.reference_indices = _reference_indices(source.samples)

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int) -> QwenFixedSpeakerCodecPairSample:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError("fixed-speaker codec pair index out of range.")
        reference_index = self.reference_indices[index]
        return QwenFixedSpeakerCodecPairSample(
            target_index=index,
            reference_index=reference_index,
            target=self.source[index],
            reference=self.source[reference_index],
        )


def qwen_fixed_speaker_codec(
    *,
    codec: str,
    root: str | PathLike[str] | None = None,
    split: str = "train",
) -> QwenFixedSpeakerCodecDataset:
    return QwenFixedSpeakerCodecDataset(
        _default_codec_root(root),
        codec=codec,
        split=split,
    )


def qwen_fixed_speaker_codec_pairs(
    *,
    codec: str,
    root: str | PathLike[str] | None = None,
    split: str = "train",
) -> QwenFixedSpeakerCodecPairDataset:
    return QwenFixedSpeakerCodecPairDataset(
        qwen_fixed_speaker_codec(codec=codec, root=root, split=split)
    )


def write_qwen_fixed_speaker_codec_store(
    root: str | PathLike[str],
    samples: Sequence[QwenFixedSpeakerCodecSample],
    *,
    codec: str,
    split: str,
    speaker_id: str,
    source: Mapping[str, Any] | None = None,
) -> Path:
    output = _store_root(root, codec=codec, split=split, create=True)
    if not samples:
        raise ValueError("fixed-speaker codec store requires at least one sample.")
    records = [
        _record(sample, codec=codec, split=split, speaker_id=speaker_id)
        for sample in samples
    ]
    output.mkdir(parents=True, exist_ok=True)
    _save_payload(output / PAYLOAD_NAME, records)
    manifest = {
        "dataset": QWEN_FIXED_SPEAKER_CODEC_DATASET,
        "schema_version": QWEN_FIXED_SPEAKER_CODEC_SCHEMA_VERSION,
        "codec": codec,
        "split": split,
        "speaker_id": speaker_id,
        "sample_count": len(records),
        "source": {} if source is None else dict(source),
        "payload": PAYLOAD_NAME,
    }
    (output / MANIFEST_NAME).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output / "_READY").touch()
    return output


def _default_codec_root(root: str | PathLike[str] | None) -> Path:
    if root is not None:
        return Path(root).expanduser()
    value = os.environ.get(QWEN_FIXED_SPEAKER_CODEC_ROOT_ENV)
    if value is not None:
        if not value:
            raise ValueError(f"{QWEN_FIXED_SPEAKER_CODEC_ROOT_ENV} must not be empty.")
        return Path(value).expanduser()
    from zhuyin.env import dynamic_home

    return dynamic_home() / "datasets" / QWEN_FIXED_SPEAKER_CODEC_DATASET


def _store_root(
    root: str | PathLike[str],
    *,
    codec: str,
    split: str,
    create: bool = False,
) -> Path:
    base = Path(root).expanduser()
    if (base / MANIFEST_NAME).exists():
        return base
    if create and base.name == split:
        return base
    return base / codec / split


def _manifest(root: Path) -> dict[str, Any]:
    path = root / MANIFEST_NAME
    if not path.exists():
        raise FileNotFoundError(f"fixed-speaker codec manifest does not exist: {path}.")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("fixed-speaker codec manifest must be a JSON object.")
    if value.get("dataset") != QWEN_FIXED_SPEAKER_CODEC_DATASET:
        raise ValueError("fixed-speaker codec manifest has an unexpected dataset id.")
    if value.get("schema_version") != QWEN_FIXED_SPEAKER_CODEC_SCHEMA_VERSION:
        raise ValueError("fixed-speaker codec manifest schema version is unsupported.")
    return value


def _manifest_value(manifest: Mapping[str, Any], key: str) -> str:
    value = manifest.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(
            f"fixed-speaker codec manifest {key!r} must be a non-empty string."
        )
    return value


def _payload(root: Path) -> Sequence[Mapping[str, Any]]:
    path = root / PAYLOAD_NAME
    if not path.exists():
        raise FileNotFoundError(f"fixed-speaker codec payload does not exist: {path}.")
    value = _load_payload(path)
    if not isinstance(value, list):
        raise TypeError("fixed-speaker codec payload must be a list of sample records.")
    return value


def _load_payload(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _save_payload(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    torch.save(list(records), path)


def _sample(
    record: Mapping[str, Any],
    *,
    codec: str,
    split: str,
) -> QwenFixedSpeakerCodecSample:
    record_codec = _string(record.get("codec"), name="codec")
    record_split = _string(record.get("split"), name="split")
    if record_codec != codec:
        raise ValueError(
            f"sample codec {record_codec!r} does not match store codec {codec!r}."
        )
    if record_split != split:
        raise ValueError(
            f"sample split {record_split!r} does not match store split {split!r}."
        )
    return QwenFixedSpeakerCodecSample(
        utterance_id=_string(record.get("utterance_id"), name="utterance_id"),
        speaker_id=_string(record.get("speaker_id"), name="speaker_id"),
        text=_string(record.get("text"), name="text"),
        sample_rate=_positive_int(record.get("sample_rate"), name="sample_rate"),
        codec=record_codec,
        semantic_units=_units(record.get("semantic_units"), name="semantic_units", codebooks=1),
        acoustic_units=_units(record.get("acoustic_units"), name="acoustic_units", codebooks=None),
        duration=_positive_float(record.get("duration"), name="duration"),
        split=record_split,
    )


def _record(
    sample: QwenFixedSpeakerCodecSample,
    *,
    codec: str,
    split: str,
    speaker_id: str,
) -> dict[str, Any]:
    if sample.codec != codec:
        raise ValueError(
            f"sample codec {sample.codec!r} does not match output codec {codec!r}."
        )
    if sample.split != split:
        raise ValueError(
            f"sample split {sample.split!r} does not match output split {split!r}."
        )
    if sample.speaker_id != speaker_id:
        raise ValueError(
            f"sample speaker {sample.speaker_id!r} does not match output speaker {speaker_id!r}."
        )
    semantic = _units(sample.semantic_units, name="semantic_units", codebooks=1).cpu()
    acoustic = _units(sample.acoustic_units, name="acoustic_units", codebooks=None).cpu()
    return {
        "utterance_id": sample.utterance_id,
        "speaker_id": sample.speaker_id,
        "text": sample.text,
        "sample_rate": sample.sample_rate,
        "codec": sample.codec,
        "semantic_units": semantic,
        "acoustic_units": acoustic,
        "duration": sample.duration,
        "split": sample.split,
    }


def _reference_indices(samples: Sequence[QwenFixedSpeakerCodecSample]) -> tuple[int, ...]:
    if len(samples) < 2:
        raise ValueError("cross-text pairing requires at least two fixed-speaker codec samples.")
    references: list[int] = []
    for target_index, target in enumerate(samples):
        for offset in range(1, len(samples)):
            reference_index = (target_index + offset) % len(samples)
            reference = samples[reference_index]
            if reference.speaker_id != target.speaker_id:
                continue
            if reference.utterance_id == target.utterance_id:
                continue
            if reference.text == target.text:
                continue
            references.append(reference_index)
            break
        else:
            raise ValueError(
                f"fixed-speaker codec sample {target.utterance_id!r} has no same-speaker "
                "reference with a different sample id and text."
            )
    return tuple(references)


def _string(value: object, *, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def _positive_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _positive_float(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"{name} must be a positive number.")
    return float(value)


def _units(value: object, *, name: str, codebooks: int | None) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a Tensor.")
    if value.dim() != 2:
        raise ValueError(f"{name} must have shape [unit, codebook].")
    if value.size(0) < 1 or value.size(1) < 1:
        raise ValueError(f"{name} must not be empty.")
    if codebooks is not None and value.size(1) != codebooks:
        raise ValueError(f"{name} must contain {codebooks} codebook(s).")
    if value.dtype == torch.bool or value.is_floating_point() or value.is_complex():
        raise TypeError(f"{name} must contain integer ids.")
    if bool((value < 0).any()):
        raise ValueError(f"{name} must not contain negative IDs.")
    return value.to(dtype=torch.long).contiguous()


__all__ = [
    "QWEN_FIXED_SPEAKER_CODEC_DATASET",
    "QWEN_FIXED_SPEAKER_CODEC_ROOT_ENV",
    "QwenFixedSpeakerCodecDataset",
    "QwenFixedSpeakerCodecPairDataset",
    "QwenFixedSpeakerCodecPairSample",
    "QwenFixedSpeakerCodecSample",
    "qwen_fixed_speaker_codec",
    "qwen_fixed_speaker_codec_pairs",
    "qwen_tts_speaker_grid",
    "write_qwen_fixed_speaker_codec_store",
]
