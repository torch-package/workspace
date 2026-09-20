"""Shared GLM production checks, source audio policies, and provenance.

These helpers serve Emilia and UniST workflows; they resolve canonical source identity without selecting physical asset roots.
"""

from __future__ import annotations

import hashlib
import inspect
import logging
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Protocol, cast

import torch
from anydataset import AnyDataset
from anydataset.filter import FilterPipeline
from anydataset.types import AudioItem, AudioView, Modality, Role, Sample
from torch import Tensor

from zhuyin.datasets.emilia import Emilia
from zhuyin.tokenizers.glm4_pre_vq import GLM4PreVQTokenizer
from zhuyin.tokenizers.pre_vq_store import PreVQTargetStore

_SAMPLE_RATE = 16_000


def emilia_waveform_batch(samples: Sequence[Sample]) -> tuple[Tensor, Tensor]:
    from anydataset.dataset.morphology import prepare_audio

    rows: list[Tensor] = []
    for sample in samples:
        audio = emilia_audio_item(sample)
        value = audio.views.get(AudioView.WAVEFORM)
        if not isinstance(value, tuple) or len(value) != 2:
            raise ValueError("Emilia waveform must be a (tensor, sample_rate) pair.")
        waveform, sample_rate = value
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int | float):
            raise TypeError(
                f"Emilia waveform sample_rate must be numeric, observed {sample_rate!r}."
            )
        rate = int(sample_rate)
        if not isinstance(waveform, Tensor):
            waveform = torch.as_tensor(waveform, dtype=torch.float32)
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.ndim != 2 or waveform.shape[0] < 1 or waveform.shape[1] == 0:
            raise ValueError("Emilia waveform must have shape [channels, time].")
        # Dataset transforms should already resample, but produce must not fail if
        # a loader path skips them (observed on US Emilia EN at 24 kHz).
        if rate != _SAMPLE_RATE or waveform.shape[0] != 1:
            waveform, rate = prepare_audio(
                (waveform.detach().float().cpu(), rate),
                sample_rate=_SAMPLE_RATE,
                channels=1,
            )
        if rate != _SAMPLE_RATE:
            raise ValueError(
                f"Emilia waveform must be {_SAMPLE_RATE} Hz after resample, observed {rate}."
            )
        if waveform.ndim != 2 or waveform.shape[0] != 1 or waveform.shape[1] == 0:
            raise ValueError("Emilia waveform must have shape [1, time].")
        rows.append(waveform.detach().float().cpu().contiguous())
    lengths = torch.tensor([row.shape[1] for row in rows], dtype=torch.long)
    maximum = int(lengths.max().item())
    padded = rows[0].new_zeros((len(rows), 1, maximum))
    for index, row in enumerate(rows):
        padded[index, :, : row.shape[1]] = row
    return padded, lengths


def emilia_semantic_length(sample: Sample) -> int:
    audio = emilia_audio_item(sample)
    value = audio.views.get(AudioView.BICODEC)
    if not isinstance(value, Mapping):
        raise ValueError("Emilia BiCodec view must be a mapping.")
    semantic = emilia_one_dimensional_ids(value.get("semantic"), "BiCodec semantic IDs")
    return int(semantic.numel())


def emilia_audio_item(sample: Sample) -> AudioItem:
    if not isinstance(sample, Mapping):
        raise TypeError("Emilia sample must be a mapping.")
    value = sample.get((Role.DEFAULT, Modality.AUDIO))
    if not isinstance(value, AudioItem):
        raise TypeError("Emilia sample has no default audio item.")
    return value


def emilia_one_dimensional_ids(value: object, name: str) -> Tensor:
    tensor = value if isinstance(value, Tensor) else torch.as_tensor(value)
    if tensor.ndim == 2 and tensor.shape[1] == 1:
        tensor = tensor[:, 0]
    if tensor.ndim != 1 or tensor.numel() == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional tensor.")
    if tensor.dtype is torch.bool or tensor.is_floating_point() or tensor.is_complex():
        raise TypeError(f"{name} must contain integer IDs.")
    return tensor.detach().to(dtype=torch.long, device="cpu").contiguous()


def unist_waveform_batch(samples: Sequence[Sample], role: Role) -> tuple[Tensor, Tensor]:
    rows: list[Tensor] = []
    for sample in samples:
        audio = unist_audio_item(sample, role)
        value = audio.views.get(AudioView.WAVEFORM)
        if (
            not isinstance(value, tuple)
            or len(value) != 2
            or value[1] != _SAMPLE_RATE
            or not isinstance(value[0], Tensor)
        ):
            raise ValueError("reconstructed UniST waveform must be a 16 kHz tensor.")
        waveform = value[0]
        if waveform.ndim != 2 or waveform.shape[0] != 1 or waveform.shape[1] == 0:
            raise ValueError("reconstructed UniST waveform must have shape [1, time].")
        rows.append(waveform.detach().float().cpu().contiguous())
    lengths = torch.tensor([row.shape[1] for row in rows], dtype=torch.long)
    maximum = int(lengths.max().item())
    padded = rows[0].new_zeros((len(rows), 1, maximum))
    for index, row in enumerate(rows):
        padded[index, :, : row.shape[1]] = row
    return padded, lengths


def unist_semantic_length(sample: Sample, role: Role) -> int:
    audio = unist_audio_item(sample, role)
    value = audio.views.get(AudioView.BICODEC)
    if not isinstance(value, Mapping):
        raise ValueError("UniST source must contain a BiCodec mapping.")
    semantic = unist_one_dimensional_ids(value.get("semantic"), "BiCodec semantic IDs")
    return int(semantic.numel())


def unist_audio_item(sample: Sample, role: Role) -> AudioItem:
    if not isinstance(sample, Mapping):
        raise TypeError("UniST sample must be a mapping.")
    value = sample.get((role, Modality.AUDIO))
    if not isinstance(value, AudioItem):
        raise TypeError(f"UniST sample has no {role} audio item.")
    return value


def unist_one_dimensional_ids(value: object, name: str) -> Tensor:
    tensor = value if isinstance(value, Tensor) else torch.as_tensor(value)
    if tensor.ndim == 2 and tensor.shape[1] == 1:
        tensor = tensor[:, 0]
    if tensor.ndim != 1 or tensor.numel() == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional tensor.")
    if tensor.dtype is torch.bool or tensor.is_floating_point() or tensor.is_complex():
        raise TypeError(f"{name} must contain integer IDs.")
    return tensor.detach().to(dtype=torch.long, device="cpu").contiguous()


def glm_source_revision(model: object) -> str:
    module = inspect.getmodule(type(model))
    source_file = getattr(module, "__file__", None)
    if not isinstance(source_file, str):
        raise RuntimeError("GLM encoder source module has no file path.")
    root = Path(source_file).resolve().parent.parent
    return git_revision(root)


def git_revision(root: Path) -> str:
    result = subprocess.run(
        ("git", "-C", str(root), "rev-parse", "HEAD"),
        check=False,
        capture_output=True,
        text=True,
    )
    revision = result.stdout.strip()
    if result.returncode != 0 or len(revision) != 40:
        raise RuntimeError(f"cannot resolve Git revision for {root}: {result.stderr.strip()}.")
    return revision


def close(value: object) -> None:
    close = getattr(value, "close", None)
    if callable(close):
        close()


def positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def materializer_identity(workflow: str) -> tuple[str, str]:
    workspace_root = Path(__file__).resolve().parents[1]
    revision = git_revision(workspace_root)
    paths = (
        Path(workflow).resolve(),
        Path(__file__).resolve(),
        Path(inspect.getsourcefile(GLM4PreVQTokenizer) or "").resolve(),
        Path(inspect.getsourcefile(PreVQTargetStore) or "").resolve(),
    )
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return revision, digest.hexdigest()


def dataset_sample_id(dataset: object, index: int) -> str:
    method = getattr(dataset, "sample_id", None)
    if not callable(method):
        raise TypeError("pre-VQ source dataset must expose sample_id().")
    value = method(index)
    if not isinstance(value, str) or not value:
        raise ValueError("pre-VQ source sample_id() must return a non-empty string.")
    return value


def emilia_source_id(source: Emilia) -> str:
    dataset = replace(source, filters=FilterPipeline()).load()
    try:
        return cast(AnyDataset, dataset).spec.id
    finally:
        close(dataset)


class IndexedSample(Protocol):
    @property
    def sample_id(self) -> str: ...


def validate_prefix(count: int, records: Sequence[IndexedSample], dataset: object) -> None:
    if len(records) != count:
        raise RuntimeError("feature writer and reader disagree on committed coverage.")
    for index, record in enumerate(records):
        observed = dataset_sample_id(dataset, index)
        if observed != record.sample_id:
            raise RuntimeError(
                f"existing feature artifact no longer aligns with its source at "
                f"index {index}: {record.sample_id!r} != {observed!r}."
            )


def validate_production(batch_size: int, shard_samples: int, max_new_samples: int | None) -> None:
    positive_integer(batch_size, "batch_size")
    positive_integer(shard_samples, "shard_samples")
    if batch_size > shard_samples:
        raise ValueError("batch_size must not exceed shard_samples.")
    if max_new_samples is not None:
        positive_integer(max_new_samples, "max_new_samples")


def report_progress(completed: int, available: int) -> None:
    logging.getLogger(__name__).info("Committed feature samples: %d/%d", completed, available)
