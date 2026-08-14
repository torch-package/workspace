"""Materialize a debug-only Qwen speaker grid and export grouped WAV files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import uuid
import wave
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

import torch
from anydataset.dataset import MapStyleABC
from anydataset.runtime import resolve_devices
from anydataset.store import (
    MaterializationStatus,
    MaterializedModalityBinding,
    MaterializedViewAccess,
    ViewMaterializationOptions,
)
from anydataset.types import (
    AudioMeta,
    AudioReq,
    AudioView,
    Lang,
    Modality,
    Role,
    Sample,
    TextItem,
    TextMeta,
    TextReq,
    TextView,
)

from scripts._io import write_json
from zhuyin.datasets.wmt19 import qwen_speaker_grid
from zhuyin.datasets.wmt19._qwen_translation_speech import (
    QwenSpeechProviderFactory,
    qwen_speech_provider_id,
)
from zhuyin.datasets.wmt19._qwen_tts_resource import (
    speaker_grid_manifest_path,
    speaker_grid_summary_manifest_path,
)
from zhuyin.env import context, dynamic_home

DEFAULT_TEXTS = (
    "你好，这是 Qwen TTS 多说话人数据集的第一个测试样本。",
    "第二个样本用于检查按文本聚合后的不同 speaker 波形。",
)
DEFAULT_SPEAKERS = ("vivian", "ryan")
DEFAULT_FRAGMENT_SAMPLES = 16
DATASET_ID = "qwen-speaker-grid-smoke-v1"
INPUT_SCHEMA = "workspace-qwen-speaker-grid-smoke-input-v1"
DeviceRequest = str | tuple[str, ...]
PROVIDER_ID = qwen_speech_provider_id(
    prefix="qwen-speaker-grid-smoke-opus-v1",
    adapter="workspace-qwen-speaker-grid-smoke-v1",
)


class ProviderFactory(Protocol):
    def __call__(self, device: str, /) -> object: ...


@dataclass(frozen=True)
class SpeakerGridConfig:
    """Resolved options for one isolated Qwen speaker-grid smoke run."""

    texts: tuple[str, ...]
    speaker_ids: tuple[str, ...]
    output_dir: Path
    export_dir: Path
    split: str
    cache_dir: Path | None = None
    local_files_only: bool = True
    batch_size: int = 2
    num_workers: int = 2
    prefetch_factor: int | None = 2
    write_workers: int = 2
    write_prefetch: int | None = 4
    fragment_samples: int = DEFAULT_FRAGMENT_SAMPLES
    devices: DeviceRequest = "auto"


@dataclass(frozen=True)
class SmokeTextRow:
    source_index: int
    sample_id: str
    text: str


@dataclass(frozen=True)
class SmokeSpeakerGridDataset(MapStyleABC):
    """Flat text-major cells for a small, content-addressed debug corpus."""

    texts: tuple[str, ...]
    speaker_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.texts or any(not isinstance(text, str) or not text for text in self.texts):
            raise ValueError("smoke texts must be non-empty strings.")
        _speaker_ids(self.speaker_ids)

    @property
    def source_rows(self) -> tuple[SmokeTextRow, ...]:
        return tuple(
            SmokeTextRow(index, _text_id(index, text), text)
            for index, text in enumerate(self.texts)
        )

    def __len__(self) -> int:
        return len(self.texts) * len(self.speaker_ids)

    def __getitem__(self, index: int) -> Sample:
        position = _position(index, len(self))
        source_index, speaker_index = divmod(position, len(self.speaker_ids))
        return {
            (Role.DEFAULT, Modality.TEXT): TextItem(
                views={
                    TextView.TEXT: self.texts[source_index],
                    TextView.SPEAKERS: self.speaker_ids[speaker_index],
                },
                meta={
                    TextMeta.SOURCE_INDEX: source_index,
                    TextMeta.LANG: Lang.ZH,
                },
            )
        }

    def sample_id(self, index: int) -> str:
        position = _position(index, len(self))
        source_index, speaker_index = divmod(position, len(self.speaker_ids))
        return (
            f"{self.source_rows[source_index].sample_id}:"
            f"{Role.DEFAULT.value}:{self.speaker_ids[speaker_index]}"
        )

    @property
    def sealed(self) -> bool:
        return True


@dataclass(frozen=True)
class SmokeDatasetFactory:
    texts: tuple[str, ...]
    speaker_ids: tuple[str, ...]

    def __call__(self) -> SmokeSpeakerGridDataset:
        return SmokeSpeakerGridDataset(self.texts, self.speaker_ids)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    with context():
        config = config_from_args(args)
        if config.export_dir.exists():
            raise FileExistsError(
                f"smoke export directory already exists: {config.export_dir}. "
                "Choose a new --root or --export-dir."
            )
        dataset = SmokeSpeakerGridDataset(config.texts, config.speaker_ids)
        materialize(config)
        write_speaker_grid_manifest(
            config.output_dir,
            rows=dataset.source_rows,
            speaker_ids=config.speaker_ids,
        )
        manifest = export_grouped_wavs(
            root=config.output_dir,
            export_dir=config.export_dir,
            split=config.split,
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


def materialize(config: SpeakerGridConfig) -> Path:
    factory = SmokeDatasetFactory(config.texts, config.speaker_ids)
    devices = resolve_devices(config.devices)
    provider: ProviderFactory = QwenSpeechProviderFactory(
        config.speaker_ids,
        cache_dir=config.cache_dir,
        local_files_only=config.local_files_only,
        provider_id=PROVIDER_ID,
    )
    result = _binding(
        config,
        factory,
        provider_factory=provider,
    ).write(
        _options(config),
        devices=devices,
    )
    if isinstance(result, MaterializationStatus):
        raise RuntimeError(
            "Qwen speaker-grid smoke did not finalize: "
            f"{result.completed_samples}/{result.expected_samples} samples completed."
        )
    return result


def _binding(
    config: SpeakerGridConfig,
    dataset_factory: SmokeDatasetFactory,
    *,
    provider_factory: ProviderFactory,
) -> MaterializedModalityBinding:
    text_ref = (Role.DEFAULT, Modality.TEXT)
    audio_ref = (Role.DEFAULT, Modality.AUDIO)
    text_req = TextReq(
        views=frozenset({TextView.TEXT, TextView.SPEAKERS}),
        meta=frozenset({TextMeta.SOURCE_INDEX, TextMeta.LANG}),
    )
    return MaterializedModalityBinding(
        config.output_dir,
        access=MaterializedViewAccess.WRITE,
        dataset_factory=dataset_factory,
        provider_factory=provider_factory,
        split=config.split,
        dataset_id=DATASET_ID,
        input_id_factory=smoke_input_id,
        provider_id=PROVIDER_ID,
        output=AudioView.FILE,
        keep_schema={text_ref: text_req},
        schema={
            text_ref: text_req,
            audio_ref: AudioReq(
                views=frozenset({AudioView.FILE}),
                meta=frozenset({AudioMeta.DURATION, AudioMeta.SPEAKER_ID}),
            ),
        },
        roles=frozenset({Role.DEFAULT}),
    )


def _options(config: SpeakerGridConfig) -> ViewMaterializationOptions:
    return ViewMaterializationOptions(
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        prefetch_factor=config.prefetch_factor,
        write_workers=config.write_workers,
        write_prefetch=config.write_prefetch,
        fragment_samples=config.fragment_samples,
    )


def smoke_input_id(dataset: object) -> str:
    if not isinstance(dataset, SmokeSpeakerGridDataset):
        raise TypeError("smoke input identity requires SmokeSpeakerGridDataset.")
    return _semantic_id(
        "qwen-speaker-grid-smoke-input-v1",
        {
            "schema": INPUT_SCHEMA,
            "texts": list(dataset.texts),
            "speaker_ids": list(dataset.speaker_ids),
        },
    )


def write_speaker_grid_manifest(
    root: Path,
    *,
    rows: tuple[SmokeTextRow, ...],
    speaker_ids: tuple[str, ...],
) -> Path:
    entries = [
        {
            "flat_index": source_position * len(speaker_ids) + speaker_position,
            "source_index": row.source_index,
            "sample_id": row.sample_id,
            "role": Role.DEFAULT.value,
            "speaker_id": speaker_id,
        }
        for source_position, row in enumerate(rows)
        for speaker_position, speaker_id in enumerate(speaker_ids)
    ]
    path = speaker_grid_manifest_path(root)
    payload = "".join(
        json.dumps(entry, allow_nan=False, ensure_ascii=False, sort_keys=True) + "\n"
        for entry in entries
    ).encode("utf-8")
    _publish_immutable(path, payload)
    write_json(
        speaker_grid_summary_manifest_path(root),
        {
            "schema": "workspace-qwen-speaker-grid-smoke-manifest-v1",
            "dataset_id": DATASET_ID,
            "input_id": _semantic_id(
                "qwen-speaker-grid-smoke-input-v1",
                {
                    "schema": INPUT_SCHEMA,
                    "texts": [row.text for row in rows],
                    "speaker_ids": list(speaker_ids),
                },
            ),
            "provider_id": PROVIDER_ID,
            "manifest_sha256": hashlib.sha256(payload).hexdigest(),
            "source_count": len(rows),
            "flat_sample_count": len(entries),
            "speaker_ids": list(speaker_ids),
        },
    )
    return path


def export_grouped_wavs(
    *,
    root: Path,
    export_dir: Path,
    split: str,
) -> dict[str, Any]:
    _validate_distinct_paths(root, export_dir)
    if export_dir.exists():
        raise FileExistsError(f"smoke export directory already exists: {export_dir}.")
    export_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=export_dir.parent,
        prefix=f".{export_dir.name}.",
    ) as temporary:
        staging = Path(temporary) / "publish"
        staging.mkdir()
        with qwen_speaker_grid(root=root, split=split).load() as dataset:
            samples: list[dict[str, Any]] = []
            for source_index in dataset.source_indices:
                block = dataset.select(source=source_index).load()
                waveform = block.waveforms
                sample_rate = block.sample_rate
                text_entries: list[dict[str, Any]] = []
                for text_index, text_role in enumerate(block.roles):
                    exports: list[dict[str, Any]] = []
                    for speaker_index, speaker_id in enumerate(block.speaker_ids):
                        length = int(block.lengths[text_index, speaker_index].item())
                        speaker_waveform = waveform[text_index, speaker_index, :, :length]
                        filename = (
                            f"source{source_index:04d}_{text_role.value}_"
                            f"{_safe_name(speaker_id)}.wav"
                        )
                        write_wav(staging / filename, speaker_waveform, int(sample_rate))
                        exports.append(
                            {
                                "speaker_id": speaker_id,
                                "path": str(export_dir / filename),
                                "sample_rate": int(sample_rate),
                                "samples": length,
                            }
                        )
                    text_entries.append(
                        {
                            "role": text_role.value,
                            "text": block.texts[text_index],
                            "exports": exports,
                        }
                    )
                samples.append({"source_index": source_index, "texts": text_entries})
            manifest = {
                "root": str(root),
                "export_dir": str(export_dir),
                "speaker_ids": list(dataset.speaker_ids),
                "text_roles": [role.value for role in dataset.text_roles],
                "samples": samples,
            }
        write_json(staging / "manifest.json", manifest)
        os.replace(staging, export_dir)
    return manifest


def write_wav(path: Path, waveform: torch.Tensor, sample_rate: int) -> None:
    value = waveform.detach().to("cpu", dtype=torch.float32)
    if value.ndim != 2:
        raise ValueError("waveform must have shape [channel, time].")
    value = (value.clamp(-1.0, 1.0) * 32767.0).round().to(torch.int16)
    frames = value.transpose(0, 1).contiguous().numpy().tobytes()
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(int(value.shape[0]))
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(frames)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", action="append", type=_non_empty_str)
    parser.add_argument("--speaker-id", action="append", type=_non_empty_str)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--export-dir", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--batch-size", type=_positive_int, default=2)
    parser.add_argument("--num-workers", type=_non_negative_int, default=2)
    parser.add_argument("--prefetch-factor", type=_positive_int, default=2)
    parser.add_argument("--write-workers", type=_non_negative_int, default=2)
    parser.add_argument("--write-prefetch", type=_positive_int, default=4)
    parser.add_argument(
        "--fragment-samples",
        type=_positive_int,
        default=DEFAULT_FRAGMENT_SAMPLES,
    )
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument("--device")
    device_group.add_argument("--devices", nargs="+")
    args = parser.parse_args(argv)
    if args.devices is not None and "auto" in args.devices:
        parser.error("--devices requires explicit devices")
    if args.output_dir is None or args.export_dir is None:
        root = args.root
        if root is None:
            root = (
                dynamic_home()
                / "debug"
                / "qwen_tts_speaker_grid_smoke"
                / f"run_{uuid.uuid4().hex[:12]}"
            )
        if args.output_dir is None:
            args.output_dir = root / "store"
        if args.export_dir is None:
            args.export_dir = root / "wavs"
    if args.text is None:
        args.text = list(DEFAULT_TEXTS)
    if args.speaker_id is None:
        args.speaker_id = list(DEFAULT_SPEAKERS)
    if args.num_workers == 0:
        args.prefetch_factor = None
    if args.write_workers == 0:
        args.write_prefetch = None
    return args


def config_from_args(args: argparse.Namespace) -> SpeakerGridConfig:
    output_dir = args.output_dir.expanduser()
    export_dir = args.export_dir.expanduser()
    _validate_distinct_paths(output_dir, export_dir)
    return SpeakerGridConfig(
        texts=tuple(args.text),
        speaker_ids=_speaker_ids(tuple(args.speaker_id)),
        output_dir=output_dir,
        export_dir=export_dir,
        split=_non_empty_str(args.split),
        cache_dir=None if args.cache_dir is None else args.cache_dir.expanduser(),
        local_files_only=args.local_files_only,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        write_workers=args.write_workers,
        write_prefetch=args.write_prefetch,
        fragment_samples=args.fragment_samples,
        devices=(
            tuple(_non_empty_str(device) for device in args.devices)
            if args.devices is not None
            else _non_empty_str(args.device or "auto")
        ),
    )


def _text_id(index: int, text: str) -> str:
    return _semantic_id(
        "qwen-speaker-grid-smoke-text-v1",
        {"source_index": index, "text": text},
    )


def _semantic_id(prefix: str, value: Mapping[str, object]) -> str:
    encoded = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"{prefix}:{hashlib.sha256(encoded).hexdigest()}"


def _publish_immutable(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(
                f"smoke speaker-grid manifest already exists with different content: {path}."
            )
        return
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _validate_distinct_paths(first: Path, second: Path) -> None:
    first_resolved = first.resolve()
    second_resolved = second.resolve()
    if (
        first_resolved == second_resolved
        or first_resolved in second_resolved.parents
        or second_resolved in first_resolved.parents
    ):
        raise ValueError("smoke output and export directories must not overlap or nest.")


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive.")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative.")
    return parsed


def _non_empty_str(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise argparse.ArgumentTypeError("value must be non-empty.")
    return value


def _speaker_ids(values: tuple[str, ...]) -> tuple[str, ...]:
    if not values:
        raise ValueError("at least one speaker id is required.")
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError("speaker ids must be non-empty strings.")
    if len(set(values)) != len(values):
        raise ValueError("speaker ids must be unique.")
    return values


def _position(value: object, length: int) -> int:
    if type(value) is not int:
        raise TypeError("smoke speaker-grid index must be an integer.")
    index = cast(int, value)
    if index < 0:
        index += length
    if index < 0 or index >= length:
        raise IndexError(index)
    return index


def _safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in value)


if __name__ == "__main__":
    main()
