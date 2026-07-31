"""Materialize a small Qwen TTS speaker-grid store and export grouped wavs."""

from __future__ import annotations

import argparse
import json
import shutil
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from anydataset.types import AudioItem, AudioView, Modality, Role, Sample, TextItem, TextView

from zhuyin.datasets._qwen_tts_grid import SPEAKER_GRID_MANIFEST_NAME
from zhuyin.datasets.wmt19 import qwen_tts
from zhuyin.env import context, dynamic_home

if __package__:
    from ._qwen_tts_speech import QWEN_AUDIO_FORMATS, materialize_qwen_tts_speaker_grid
else:
    from _qwen_tts_speech import QWEN_AUDIO_FORMATS, materialize_qwen_tts_speaker_grid

DEFAULT_TEXTS = (
    "你好，这是 Qwen TTS 多说话人数据集的第一个测试样本。",
    "第二个样本用于检查按文本聚合后的不同 speaker 波形。",
)
DEFAULT_SPEAKERS = ("vivian", "ryan")


@dataclass(frozen=True)
class SpeakerGridConfig:
    """Resolved options for the Qwen speaker-grid smoke workflow."""

    texts: tuple[str, ...]
    speaker_ids: tuple[str, ...]
    output_dir: Path
    export_dir: Path
    split: str
    model: str | None
    language: str
    audio_format: str
    opus_compression_level: float
    batch_size: int
    num_workers: int
    prefetch_factor: int | None
    write_workers: int
    write_prefetch: int | None
    devices: str
    device_map: str | None
    dtype: str | None
    attn_implementation: str | None
    top_k: int | None
    top_p: float | None
    temperature: float | None
    overwrite: bool


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    with context():
        config = config_from_args(args)
        if config.overwrite:
            _remove_if_exists(config.output_dir)
            _remove_if_exists(config.export_dir)
        config.output_dir.mkdir(parents=True, exist_ok=True)
        config.export_dir.mkdir(parents=True, exist_ok=True)
        materialize_qwen_tts_speaker_grid(
            text_dataset_factory=TextDatasetFactory(config.texts),
            speaker_ids=config.speaker_ids,
            output_dir=config.output_dir,
            split=config.split,
            model=config.model,
            default_language=config.language,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            prefetch_factor=config.prefetch_factor,
            write_workers=config.write_workers,
            write_prefetch=config.write_prefetch,
            devices=config.devices,
            load_options=_load_options(config),
            runtime_kwargs=_runtime_kwargs(config),
            audio_format=config.audio_format,
            opus_compression_level=config.opus_compression_level,
        )
        write_speaker_grid_manifest(
            config.output_dir,
            text_count=len(config.texts),
            speaker_ids=config.speaker_ids,
        )
        manifest = export_grouped_wavs(
            root=config.output_dir,
            export_dir=config.export_dir,
            split=config.split,
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


@dataclass(frozen=True)
class TextDatasetFactory:
    texts: tuple[str, ...]

    def __call__(self) -> TextDataset:
        return TextDataset(self.texts)


@dataclass(frozen=True)
class TextDataset:
    texts: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> Sample:
        return {
            (Role.DEFAULT, Modality.TEXT): TextItem(
                views={TextView.TEXT: self.texts[index]}
            )
        }


def write_speaker_grid_manifest(
    root: Path,
    *,
    text_count: int,
    speaker_ids: tuple[str, ...],
) -> Path:
    path = root / SPEAKER_GRID_MANIFEST_NAME
    with path.open("w", encoding="utf-8") as handle:
        for source_index in range(text_count):
            for speaker_index, speaker_id in enumerate(speaker_ids):
                flat_index = source_index * len(speaker_ids) + speaker_index
                entry = {
                    "flat_index": flat_index,
                    "source_index": source_index,
                    "role": Role.DEFAULT.value,
                    "speaker_id": speaker_id,
                }
                handle.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
    return path


def export_grouped_wavs(
    *,
    root: Path,
    export_dir: Path,
    split: str,
) -> dict[str, Any]:
    dataset = qwen_tts.speaker_grid(root=root, split=split).load()
    samples: list[dict[str, Any]] = []
    for sample_index in range(len(dataset)):
        sample = cast(Sample, dataset.select(text=sample_index).load())
        text = _text_item(sample[Role.DEFAULT, Modality.TEXT]).views[TextView.TEXT]
        audio = _audio_item(sample[Role.DEFAULT, Modality.AUDIO])
        waveform, sample_rate = audio.views[AudioView.WAVEFORM]
        speakers = tuple(audio.views[AudioView.SPEAKERS])
        lengths = audio.views[AudioView.SPEAKER_LENGTHS].tolist()
        exports: list[dict[str, Any]] = []
        for speaker_index, speaker_id in enumerate(speakers):
            length = int(lengths[speaker_index])
            speaker_waveform = waveform[speaker_index, :, :length]
            filename = f"sample{sample_index:04d}_{_safe_name(speaker_id)}.wav"
            path = export_dir / filename
            write_wav(path, speaker_waveform, int(sample_rate))
            exports.append(
                {
                    "speaker_id": speaker_id,
                    "path": str(path),
                    "sample_rate": int(sample_rate),
                    "samples": length,
                }
            )
        samples.append({"sample_index": sample_index, "text": text, "exports": exports})
    manifest = {
        "root": str(root),
        "export_dir": str(export_dir),
        "speaker_ids": list(dataset.speaker_ids),
        "samples": samples,
    }
    (export_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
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


def _text_item(value: object) -> TextItem:
    if not isinstance(value, TextItem):
        raise TypeError("sample text entry must be a TextItem.")
    return value


def _audio_item(value: object) -> AudioItem:
    if not isinstance(value, AudioItem):
        raise TypeError("sample audio entry must be an AudioItem.")
    return value


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", action="append", type=_non_empty_str, default=None)
    parser.add_argument("--speaker-id", action="append", type=_non_empty_str, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--export-dir", type=Path, default=None)
    parser.add_argument("--split", default="train")
    parser.add_argument("--model", default=None)
    parser.add_argument("--language", default="Auto")
    parser.add_argument("--audio-format", choices=QWEN_AUDIO_FORMATS, default="opus")
    parser.add_argument("--opus-compression-level", type=_unit_interval, default=0.8)
    parser.add_argument("--batch-size", type=_positive_int, default=2)
    parser.add_argument("--num-workers", type=_non_negative_int, default=2)
    parser.add_argument("--prefetch-factor", type=_positive_int, default=2)
    parser.add_argument("--write-workers", type=_non_negative_int, default=2)
    parser.add_argument("--write-prefetch", type=_positive_int, default=4)
    parser.add_argument("--devices", default="auto")
    parser.add_argument("--device-map", default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--attn-implementation", default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.output_dir is None or args.export_dir is None:
        default_root = dynamic_home() / "debug" / "qwen_tts_speaker_grid_smoke"
        if args.output_dir is None:
            args.output_dir = default_root / "store"
        if args.export_dir is None:
            args.export_dir = default_root / "wavs"
    if args.text is None:
        args.text = list(DEFAULT_TEXTS)
    if args.speaker_id is None:
        args.speaker_id = list(DEFAULT_SPEAKERS)
    if not args.text:
        raise ValueError("at least one --text is required.")
    if not args.speaker_id:
        raise ValueError("at least one --speaker-id is required.")
    if args.num_workers == 0:
        args.prefetch_factor = None
    if args.write_workers == 0:
        args.write_prefetch = None
    return args


def config_from_args(args: argparse.Namespace) -> SpeakerGridConfig:
    return SpeakerGridConfig(
        texts=tuple(args.text),
        speaker_ids=_speaker_ids(tuple(args.speaker_id)),
        output_dir=args.output_dir.expanduser(),
        export_dir=args.export_dir.expanduser(),
        split=args.split,
        model=args.model,
        language=args.language,
        audio_format=args.audio_format,
        opus_compression_level=args.opus_compression_level,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        write_workers=args.write_workers,
        write_prefetch=args.write_prefetch,
        devices=args.devices,
        device_map=args.device_map,
        dtype=args.dtype,
        attn_implementation=args.attn_implementation,
        top_k=args.top_k,
        top_p=args.top_p,
        temperature=args.temperature,
        overwrite=args.overwrite,
    )


def _load_options(config: SpeakerGridConfig) -> dict[str, object]:
    options: dict[str, object] = {}
    if config.device_map is not None:
        options["device_map"] = config.device_map
    if config.dtype is not None:
        options["torch_dtype"] = _torch_dtype(config.dtype)
    if config.attn_implementation is not None:
        options["attn_implementation"] = config.attn_implementation
    return options


def _runtime_kwargs(config: SpeakerGridConfig) -> dict[str, object]:
    kwargs: dict[str, object] = {}
    if config.top_k is not None:
        kwargs["top_k"] = config.top_k
    if config.top_p is not None:
        kwargs["top_p"] = config.top_p
    if config.temperature is not None:
        kwargs["temperature"] = config.temperature
    return kwargs


def _torch_dtype(value: str) -> torch.dtype:
    dtype = getattr(torch, value, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"unknown torch dtype: {value!r}")
    return dtype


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


def _unit_interval(value: str) -> float:
    parsed = float(value)
    if not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("value must be between 0 and 1.")
    return parsed


def _non_empty_str(value: str) -> str:
    if value == "":
        raise argparse.ArgumentTypeError("value must be non-empty.")
    return value


def _speaker_ids(values: tuple[str, ...]) -> tuple[str, ...]:
    if len(set(values)) != len(values):
        raise ValueError("--speaker-id values must be unique.")
    return values


def _safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in value)


def _remove_if_exists(path: Path) -> None:
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


if __name__ == "__main__":
    main()
