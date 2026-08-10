"""Build Qwen TTS audio views from selected text references."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any

import torch
from anydataset.dataset.speaker import (
    SpeakerCartesianDataset,
    SpeakerIdDataset,
    TextRef,
)
from anydataset.provider import QwenTTSProvider
from anydataset.store import MaterializationStatus, ModalityMaterializer
from anydataset.types import (
    AudioItem,
    AudioView,
    Modality,
    Role,
    Sample,
    TextItem,
    TextMeta,
    TextReq,
    TextView,
)

if TYPE_CHECKING:
    from anydataset.dataset.speaker import SpeakerAssignment

DatasetFactory = Callable[[], Any]
QWEN_AUDIO_FORMATS = ("waveform", "opus")


class SelectedTextDataset:
    """Project a map-style dataset onto the text references used for TTS."""

    def __init__(self, dataset: Any, text_refs: tuple[TextRef, ...]) -> None:
        self.dataset = dataset
        self.text_refs = tuple(text_refs)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Sample:
        sample = self.dataset[index]
        selected: dict[TextRef, TextItem] = {}
        for text_ref in self.text_refs:
            item = sample.get(text_ref)
            if not isinstance(item, TextItem):
                raise TypeError(f"{text_ref!r} must contain a TextItem.")
            selected[text_ref] = item
        return selected


class SpeakerDatasetFactory:
    """Picklable factory for multi-reference speaker assignment."""

    def __init__(
        self,
        dataset_factory: DatasetFactory,
        assignments: Mapping[TextRef, SpeakerAssignment],
    ) -> None:
        self.dataset_factory = dataset_factory
        self.assignments = assignments

    def __call__(self) -> SelectedTextDataset:
        dataset = SpeakerIdDataset(self.dataset_factory(), self.assignments)
        return SelectedTextDataset(dataset, tuple(dataset.assignments))


class SpeakerGridDatasetFactory:
    """Picklable factory for one text-reference speaker grid."""

    def __init__(
        self,
        dataset_factory: DatasetFactory,
        speaker_ids: Sequence[str],
        text_ref: TextRef,
    ) -> None:
        self.dataset_factory = dataset_factory
        self.speaker_ids = tuple(speaker_ids)
        self.text_ref = text_ref

    def __call__(self) -> SelectedTextDataset:
        dataset = SpeakerCartesianDataset(
            self.dataset_factory(),
            self.speaker_ids,
            text_ref=self.text_ref,
        )
        return SelectedTextDataset(dataset, (dataset.text_ref,))


class QwenProviderFactory:
    """Picklable Qwen CustomVoice provider configuration."""

    def __init__(
        self,
        *,
        model: str | Path | None = None,
        default_language: str = "Auto",
        default_instruct: str | None = None,
        runtime_kwargs: Mapping[str, object] | None = None,
        load_options: Mapping[str, object] | None = None,
        audio_format: str = "waveform",
        opus_compression_level: float = 0.8,
    ) -> None:
        self.model = model
        self.default_language = default_language
        self.default_instruct = default_instruct
        self.runtime_kwargs = None if runtime_kwargs is None else dict(runtime_kwargs)
        self.load_options = {} if load_options is None else dict(load_options)
        if audio_format not in QWEN_AUDIO_FORMATS:
            raise ValueError(f"audio_format must be one of: {', '.join(QWEN_AUDIO_FORMATS)}.")
        if not 0.0 <= opus_compression_level <= 1.0:
            raise ValueError("opus_compression_level must be between 0 and 1.")
        self.audio_format = audio_format
        self.opus_compression_level = opus_compression_level

    def __call__(self, device: str) -> Any:
        load_options = dict(self.load_options)
        if "device_map" not in load_options:
            load_options["device_map"] = device
        provider = QwenTTSProvider(
            self.model,
            default_language=self.default_language,
            default_instruct=self.default_instruct,
            runtime_kwargs=self.runtime_kwargs,
            **load_options,
        )
        if self.audio_format == "waveform":
            return provider
        return QwenOpusProvider(
            provider,
            compression_level=self.opus_compression_level,
        )


class QwenOpusProvider:
    """Encode Qwen waveform outputs as Ogg/Opus file payloads."""

    output = AudioView.FILE
    batch_only = True

    def __init__(self, provider: QwenTTSProvider, *, compression_level: float) -> None:
        self.provider = provider
        self.compression_level = compression_level

    def __call__(self, views: Mapping[Any, Any]) -> AudioItem:
        return _encode_opus(self.provider(views), self.compression_level)

    def call_batch(self, batch: Any) -> Any:
        outputs = self.provider.call_batch(batch)
        if isinstance(outputs, Mapping):
            return {
                ref: tuple(_encode_opus(item, self.compression_level) for item in items)
                for ref, items in outputs.items()
            }
        return tuple(_encode_opus(item, self.compression_level) for item in outputs)


def materialize_qwen_tts_speech(
    *,
    text_dataset_factory: DatasetFactory,
    assignments: Mapping[TextRef, SpeakerAssignment],
    output_dir: str | Path,
    split: str | None = None,
    model: str | Path | None = None,
    default_language: str = "Auto",
    default_instruct: str | None = None,
    runtime_kwargs: Mapping[str, object] | None = None,
    load_options: Mapping[str, object] | None = None,
    audio_format: str = "waveform",
    opus_compression_level: float = 0.8,
    batch_size: int = 8,
    num_workers: int = 4,
    prefetch_factor: int | None = 2,
    write_workers: int = 4,
    write_prefetch: int | None = 8,
    commit_samples: int = 64,
    devices: Any = "auto",
) -> Path:
    """Materialize audio for every explicitly assigned text reference."""

    return _finalized_path(
        ModalityMaterializer(
            output_dir,
            split=split,
            batch_size=batch_size,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            write_workers=write_workers,
            write_prefetch=write_prefetch,
            fragment_samples=commit_samples,
            keep_schema=_text_schema(assignments),
        ).write(
            dataset_factory=SpeakerDatasetFactory(
                text_dataset_factory,
                assignments,
            ),
            provider_factory=QwenProviderFactory(
                model=model,
                default_language=default_language,
                default_instruct=default_instruct,
                runtime_kwargs=runtime_kwargs,
                load_options=load_options,
                audio_format=audio_format,
                opus_compression_level=opus_compression_level,
            ),
            devices=devices,
        )
    )


def materialize_qwen_tts_speaker_grid(
    *,
    text_dataset_factory: DatasetFactory,
    speaker_ids: Sequence[str],
    output_dir: str | Path,
    split: str | None = None,
    model: str | Path | None = None,
    text_ref: TextRef = (Role.DEFAULT, Modality.TEXT),
    default_language: str = "Auto",
    default_instruct: str | None = None,
    runtime_kwargs: Mapping[str, object] | None = None,
    load_options: Mapping[str, object] | None = None,
    audio_format: str = "waveform",
    opus_compression_level: float = 0.8,
    batch_size: int = 8,
    num_workers: int = 4,
    prefetch_factor: int | None = 2,
    write_workers: int = 4,
    write_prefetch: int | None = 8,
    commit_samples: int = 64,
    devices: Any = "auto",
) -> Path:
    """Materialize every speaker id for one selected text reference."""

    return _finalized_path(
        ModalityMaterializer(
            output_dir,
            split=split,
            batch_size=batch_size,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            write_workers=write_workers,
            write_prefetch=write_prefetch,
            fragment_samples=commit_samples,
            keep_schema={
                text_ref: TextReq(
                    views=frozenset({TextView.TEXT, TextView.SPEAKERS}),
                    meta=frozenset({TextMeta.SOURCE_INDEX, TextMeta.LANG}),
                )
            },
        ).write(
            dataset_factory=SpeakerGridDatasetFactory(
                text_dataset_factory,
                speaker_ids,
                text_ref,
            ),
            provider_factory=QwenProviderFactory(
                model=model,
                default_language=default_language,
                default_instruct=default_instruct,
                runtime_kwargs=runtime_kwargs,
                load_options=load_options,
                audio_format=audio_format,
                opus_compression_level=opus_compression_level,
            ),
            devices=devices,
        )
    )


def _text_schema(
    assignments: Mapping[TextRef, SpeakerAssignment],
) -> dict[TextRef, TextReq]:
    return {
        text_ref: TextReq(
            views=frozenset({TextView.TEXT, TextView.SPEAKERS}),
        )
        for text_ref in assignments
    }


def _encode_opus(item: AudioItem, compression_level: float) -> AudioItem:
    value = item.views.get(AudioView.WAVEFORM)
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError("Qwen Opus encoding requires a waveform view.")
    waveform, sample_rate = value
    if not isinstance(waveform, torch.Tensor):
        waveform = torch.as_tensor(waveform)
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.ndim != 2:
        raise ValueError("Qwen waveform must have shape [channel, time].")
    if not isinstance(sample_rate, int) or isinstance(sample_rate, bool) or sample_rate <= 0:
        raise ValueError("Qwen waveform sample rate must be a positive integer.")

    torchaudio = _torchaudio()
    with NamedTemporaryFile(suffix=".ogg") as output:
        torchaudio.save(
            output.name,
            waveform.detach()
            .to(device="cpu", dtype=torch.float32)
            .clamp(-1.0, 1.0),
            sample_rate,
            channels_first=True,
            format="ogg",
            encoding="OPUS",
            compression=compression_level,
        )
        output.seek(0)
        payload = output.read()
    return AudioItem(views={AudioView.FILE: payload}, meta=item.meta)


def _finalized_path(value: Path | MaterializationStatus) -> Path:
    if isinstance(value, MaterializationStatus):
        raise RuntimeError(
            "Qwen TTS materialization did not finalize: "
            f"{value.completed_samples}/{value.expected_samples} samples completed."
        )
    return value


def _torchaudio() -> Any:
    try:
        import torchaudio
    except ImportError as exc:
        raise ImportError(
            "Qwen Opus audio stores require torchaudio with torchcodec."
        ) from exc
    return torchaudio


__all__ = [
    "QwenProviderFactory",
    "QwenOpusProvider",
    "QWEN_AUDIO_FORMATS",
    "SelectedTextDataset",
    "SpeakerDatasetFactory",
    "SpeakerGridDatasetFactory",
    "materialize_qwen_tts_speaker_grid",
    "materialize_qwen_tts_speech",
]
