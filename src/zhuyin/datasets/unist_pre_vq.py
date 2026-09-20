"""Read GLM pre-VQ targets aligned to committed UniST reconstructions.

Stable sample IDs link continuous targets to source tokens and oracle inputs.
Production and manifest creation live in scripts.unist.pre_vq_targets."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from anydataset.types import (
    AudioItem,
    AudioView,
    Modality,
    Role,
    Sample,
    TextItem,
    TextView,
)
from torch import Tensor

from zhuyin.tokenizers.pre_vq_store import (
    INDEX_NAME,
    PreVQMaterializationStatus,
    PreVQTargetStore,
)

from ._feature_sources import dataset_sample_id, index_count
from .unist_reconstruction import UniSTDecodedWaveform

_TARGET_DEFINITION = "reconstructed"


@dataclass(frozen=True)
class PreVQOracleRecord:
    """Aligned discrete input for a separately owned frozen-downstream oracle."""

    sample_id: str
    reconstructed_ids: Tensor
    original_ids: Tensor
    global_ids: Tensor
    reference_text: str


@dataclass(frozen=True)
class UniSTPreVQTargets:
    """Append-only reconstructed-waveform GLM pre-VQ target resource."""

    waveform: UniSTDecodedWaveform
    role: Role = Role.SOURCE
    root: Path | None = None
    feature_dtype: str = "float32"

    def __post_init__(self) -> None:
        if self.role not in {Role.SOURCE, Role.TARGET}:
            raise ValueError("UniST pre-VQ role must be source or target.")
        if self.feature_dtype not in {"float32", "float16", "bfloat16"}:
            raise ValueError("pre-VQ feature dtype must be float32, float16, or bfloat16.")

    @property
    def output_dir(self) -> Path:
        if self.root is not None:
            return self.root
        role = str(getattr(self.role, "value", self.role))
        return (
            self.waveform._resource_root()
            / "pre_vq"
            / _TARGET_DEFINITION
            / role
            / self.waveform.source.split
        )

    def open(self) -> PreVQTargetStore:
        """Open the currently committed pre-VQ prefix by stable sample ID."""

        return PreVQTargetStore(self.output_dir)

    def status(self) -> PreVQMaterializationStatus:
        """Inspect committed coverage without loading GLM or feature shards."""

        upstream = self.waveform.status()
        completed = index_count(self.output_dir / INDEX_NAME)
        if completed > upstream.completed_samples:
            raise RuntimeError("pre-VQ coverage exceeds decoded-waveform coverage.")
        return PreVQMaterializationStatus(
            output_dir=self.output_dir,
            available_source_samples=upstream.completed_samples,
            completed_samples=completed,
            sealed=upstream.sealed and completed == upstream.completed_samples,
        )

    def oracle_inputs(self, *, limit: int | None = None) -> Iterator[PreVQOracleRecord]:
        """Yield aligned IDs for an external oracle without running evaluation.

        The active frozen-downstream experiment owns decoding, prompting, and
        metrics.  This adapter only supplies reconstructed IDs, canonical
        original GLM IDs, the same-role BiCodec globals, and the opposite-role
        translation reference, all joined by ``sample_id``.
        """

        if limit is not None:
            limit = positive_integer(limit, "limit")
        store = self.open()
        source = self.waveform.source.load()
        try:
            count = len(store) if limit is None else min(len(store), limit)
            reference_role = Role.TARGET if self.role is Role.SOURCE else Role.SOURCE
            for index, record in enumerate(store.records()[:count]):
                source_id = dataset_sample_id(source, index)
                if source_id != record.sample_id:
                    raise RuntimeError(
                        "pre-VQ artifact and UniST source sample IDs differ at "
                        f"index {index}: {record.sample_id!r} != {source_id!r}."
                    )
                sample = source[index]
                audio = _audio_item(sample, self.role)
                view = audio.views.get(AudioView.BICODEC)
                if not isinstance(view, Mapping):
                    raise ValueError("UniST BiCodec view must be a mapping.")
                original = audio.views.get(AudioView.GLM4)
                global_ids = view.get("global")
                target = store.get(record.sample_id)
                reference = _text(sample, reference_role)
                yield PreVQOracleRecord(
                    sample_id=record.sample_id,
                    reconstructed_ids=target.target_ids,
                    original_ids=_one_dimensional_ids(original, "original GLM IDs"),
                    global_ids=_one_dimensional_ids(global_ids, "BiCodec global IDs"),
                    reference_text=reference,
                )
        finally:
            close(source)


def _audio_item(sample: Sample, role: Role) -> AudioItem:
    if not isinstance(sample, Mapping):
        raise TypeError("UniST sample must be a mapping.")
    value = sample.get((role, Modality.AUDIO))
    if not isinstance(value, AudioItem):
        raise TypeError(f"UniST sample has no {role} audio item.")
    return value


def _text(sample: Sample, role: Role) -> str:
    value = sample.get((role, Modality.TEXT))
    if not isinstance(value, TextItem):
        raise TypeError(f"UniST sample has no {role} text item.")
    text = value.views.get(TextView.TEXT)
    if not isinstance(text, str) or not text:
        raise ValueError(f"UniST {role} text must be non-empty.")
    return text


def _one_dimensional_ids(value: object, name: str) -> Tensor:
    tensor = value if isinstance(value, Tensor) else torch.as_tensor(value)
    if tensor.ndim == 2 and tensor.shape[1] == 1:
        tensor = tensor[:, 0]
    if tensor.ndim != 1 or tensor.numel() == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional tensor.")
    if tensor.dtype is torch.bool or tensor.is_floating_point() or tensor.is_complex():
        raise TypeError(f"{name} must contain integer IDs.")
    return tensor.detach().to(dtype=torch.long, device="cpu").contiguous()


__all__ = [
    "PreVQOracleRecord",
    "UniSTPreVQTargets",
]


def close(value: object) -> None:
    close = getattr(value, "close", None)
    if callable(close):
        close()


def positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value
