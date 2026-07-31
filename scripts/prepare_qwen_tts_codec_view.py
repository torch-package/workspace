"""Materialize a codec view over a complete Qwen TTS speaker grid."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from anydataset.dataset.collate import Batch
from anydataset.provider.abc import AudioProvider
from anydataset.provider.codec import CodecProvider
from anydataset.store import ViewMaterializer
from anydataset.types import AudioView, Modality, Role, TextMeta, TextReq, TextView
from anytrain.codec import SemanticAcousticCodes, load_frame, load_semantic_acoustic
from torch import Tensor, nn

from zhuyin.datasets._qwen_tts_grid import (
    SPEAKER_GRID_MANIFEST_NAME,
    load_speaker_grid_manifest,
)
from zhuyin.datasets.wmt19 import qwen_tts
from zhuyin.env import context

if TYPE_CHECKING:
    from anytrain.codec import SemanticAcousticCodec


@dataclass(frozen=True)
class CodecViewConfig:
    """Typed configuration for materializing one Qwen TTS speaker-grid codec view."""

    input_root: Path
    output_root: Path
    codec: qwen_tts.Codec
    split: str
    devices: str
    max_shard_samples: int
    batch_size: int
    num_workers: int
    read_prefetch: int | None
    write_workers: int
    write_prefetch: int | None


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    with context():
        config = config_from_args(args)
        started_at = time.perf_counter()
        output = prepare_codec_view(config)
        summary = {
            "config": run_config(config),
            "output_root": str(output),
            "seconds": time.perf_counter() - started_at,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def prepare_codec_view(config: CodecViewConfig) -> Path:
    """Materialize the codec view described by a stable typed config."""

    _materialize_codec_view(config)
    return config.output_root


def config_from_args(args: argparse.Namespace) -> CodecViewConfig:
    """Build the stable runtime configuration from parsed CLI options."""

    return codec_view_config(
        input_root=args.input_root,
        output_root=args.output_root,
        codec=args.codec,
        split=args.split,
        devices=args.devices,
        max_shard_samples=args.max_shard_samples,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        read_prefetch=args.read_prefetch,
        write_workers=args.write_workers,
        write_prefetch=args.write_prefetch,
    )


def run_config(config: CodecViewConfig) -> dict[str, object]:
    """Return the JSON-serializable runtime config for reporting."""

    return {
        "input_root": str(config.input_root),
        "output_root": str(config.output_root),
        "codec": config.codec.value,
        "split": config.split,
        "devices": config.devices,
        "max_shard_samples": config.max_shard_samples,
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "read_prefetch": config.read_prefetch,
        "write_workers": config.write_workers,
        "write_prefetch": config.write_prefetch,
    }


def materialize_qwen_tts_codec_grid(
    *,
    input_root: str | PathLike[str],
    output_root: str | PathLike[str],
    codec: qwen_tts.Codec | str,
    split: str = "train",
    devices: str = "auto",
    max_shard_samples: int = 100_000,
    batch_size: int = 8,
    num_workers: int = 4,
    read_prefetch: int | None = 2,
    write_workers: int = 4,
    write_prefetch: int | None = 8,
) -> Path:
    """Materialize and validate one codec view over a Qwen TTS speaker grid."""

    config = codec_view_config(
        input_root=input_root,
        output_root=output_root,
        codec=codec,
        split=split,
        devices=devices,
        max_shard_samples=max_shard_samples,
        batch_size=batch_size,
        num_workers=num_workers,
        read_prefetch=read_prefetch,
        write_workers=write_workers,
        write_prefetch=write_prefetch,
    )
    _materialize_codec_view(config)
    return config.output_root


def codec_view_config(
    *,
    input_root: str | PathLike[str],
    output_root: str | PathLike[str],
    codec: qwen_tts.Codec | str,
    split: str = "train",
    devices: str = "auto",
    max_shard_samples: int = 100_000,
    batch_size: int = 8,
    num_workers: int = 4,
    read_prefetch: int | None = 2,
    write_workers: int = 4,
    write_prefetch: int | None = 8,
) -> CodecViewConfig:
    """Return the validated config used by the codec-grid workflow."""

    resolved_num_workers = _non_negative_int(num_workers, name="num_workers")
    resolved_write_workers = _non_negative_int(write_workers, name="write_workers")
    return CodecViewConfig(
        input_root=Path(input_root).expanduser(),
        output_root=Path(output_root).expanduser(),
        codec=qwen_tts.Codec(codec),
        split=_non_empty_string(split, name="split"),
        devices=_non_empty_string(devices, name="devices"),
        max_shard_samples=_positive_int(
            max_shard_samples,
            name="max_shard_samples",
        ),
        batch_size=_positive_int(batch_size, name="batch_size"),
        num_workers=resolved_num_workers,
        read_prefetch=(
            None
            if resolved_num_workers == 0
            else _optional_positive_int(read_prefetch, name="read_prefetch")
        ),
        write_workers=resolved_write_workers,
        write_prefetch=(
            None
            if resolved_write_workers == 0
            else _optional_positive_int(write_prefetch, name="write_prefetch")
        ),
    )


def _materialize_codec_view(config: CodecViewConfig) -> None:
    load_speaker_grid_manifest(config.input_root)

    if not _ready(config.output_root):
        ViewMaterializer(
            config.output_root,
            split=config.split,
            max_shard_samples=config.max_shard_samples,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            prefetch_factor=config.read_prefetch,
            write_workers=config.write_workers,
            write_prefetch=config.write_prefetch,
            keep_schema=flat_text_schema(),
            input_id=f"qwen-tts-grid-{config.input_root.name}-{config.split}",
            provider_id=config.codec.value,
        ).write(
            dataset_factory=StoreDatasetFactory(config.input_root, config.split),
            provider_factory=_provider_factory(config.codec),
            devices=config.devices,
        )

    _copy_grid_manifest(config.input_root, config.output_root)
    _validate_codec_grid(config.codec, root=config.output_root, split=config.split)


@dataclass(frozen=True)
class StoreDatasetFactory:
    root: Path
    split: str

    def __call__(self) -> Any:
        return qwen_tts.speaker_grid(
            root=self.root,
            split=self.split,
        ).load().cells


@dataclass(frozen=True)
class FrameCodecFactory:
    codec: str
    output: AudioView

    def __call__(self, device: str) -> CodecProvider:
        return CodecProvider(load_frame(self.codec, device=device), self.output)


@dataclass(frozen=True)
class BiCodecFactory:
    def __call__(self, device: str) -> BiCodecProvider:
        return BiCodecProvider(load_semantic_acoustic("bicodec", device=device))


class BiCodecProvider(nn.Module, AudioProvider):
    output = AudioView.BICODEC

    def __init__(self, codec: SemanticAcousticCodec) -> None:
        super().__init__()
        self.codec = codec
        if isinstance(codec, nn.Module):
            nn.Module.eval(codec)

    @torch.inference_mode()
    def forward(self, views: Mapping[AudioView, Any]) -> dict[str, Tensor]:
        waveform, sample_rate = self._batch(views)
        semantic, acoustic = _codes(self.codec.tokenize(waveform, sample_rate))
        if semantic.shape[0] != 1 or acoustic.shape[0] != 1:
            raise ValueError("single-sample BiCodec provider expects one codec result.")
        return {
            "semantic": self._tensor(semantic[0]),
            "acoustic": self._tensor(acoustic[0]),
        }

    @torch.inference_mode()
    def call_batch(self, batch: Batch) -> Sequence[dict[str, Tensor]]:
        refs = tuple(ref for ref in batch.sample if ref[1] is Modality.AUDIO)
        if len(refs) != 1:
            raise ValueError("Qwen BiCodec materialization expects one audio reference.")
        waveform, sample_rates, waveform_lengths = self._waveform_batch(batch, refs[0])
        sample_rate = _sample_rate(sample_rates)
        semantic, acoustic = _codes(self.codec.tokenize(waveform, sample_rate))
        if semantic.shape[0] != waveform.shape[0] or acoustic.shape[0] != waveform.shape[0]:
            raise ValueError("BiCodec batch size does not match waveform batch size.")
        semantic_lengths = torch.div(
            waveform_lengths.cpu() * semantic.shape[1] + waveform.shape[-1] - 1,
            waveform.shape[-1],
            rounding_mode="floor",
        )
        return tuple(
            {
                "semantic": self._tensor(semantic[index, : int(length.item())]),
                "acoustic": self._tensor(acoustic[index]),
            }
            for index, length in enumerate(semantic_lengths)
        )


def flat_text_schema() -> dict[tuple[Role, Modality], TextReq]:
    return {
        (Role.DEFAULT, Modality.TEXT): TextReq(
            views=frozenset({TextView.TEXT, TextView.SPEAKERS}),
            meta=frozenset({TextMeta.SOURCE_INDEX, TextMeta.LANG}),
        )
    }


def _provider_factory(codec: qwen_tts.Codec) -> FrameCodecFactory | BiCodecFactory:
    if codec is qwen_tts.Codec.LONGCAT:
        return FrameCodecFactory("longcat", AudioView.LONGCAT)
    if codec is qwen_tts.Codec.BICODEC:
        return BiCodecFactory()
    raise ValueError(f"unsupported Qwen codec: {codec!r}.")


def _validate_codec_grid(codec: qwen_tts.Codec, *, root: Path, split: str) -> None:
    grid = qwen_tts.speaker_grid(
        codec=codec,
        root=root,
        split=split,
    ).load()
    if len(grid.cells) < 1 or len(grid) < 1 or not grid.speaker_ids:
        raise ValueError(f"Qwen TTS {codec.value} grid is empty: {root}.")
    grid.select(
        text=0,
        speaker=grid.speaker_ids[0],
    ).load(view=_codec_audio_view(codec))


def _codec_audio_view(codec: qwen_tts.Codec) -> AudioView:
    if codec is qwen_tts.Codec.LONGCAT:
        return AudioView.LONGCAT
    if codec is qwen_tts.Codec.BICODEC:
        return AudioView.BICODEC
    raise ValueError(f"unsupported Qwen codec: {codec!r}.")


def _codes(value: object) -> tuple[Tensor, Tensor]:
    if not isinstance(value, SemanticAcousticCodes):
        raise TypeError("BiCodec tokenize() must return SemanticAcousticCodes.")
    semantic = _batched_units(value.semantic, name="semantic")
    acoustic = _batched_units(value.acoustic, name="acoustic")
    return semantic, acoustic


def _batched_units(value: object, *, name: str) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} units must be a Tensor.")
    if value.ndim != 3 or value.shape[1] < 1 or value.shape[2] < 1:
        raise ValueError(f"{name} units must have shape [batch, unit, codebook].")
    if value.dtype == torch.bool or value.is_floating_point() or value.is_complex():
        raise TypeError(f"{name} units must contain integer ids.")
    if bool((value < 0).any()):
        raise ValueError(f"{name} units must not contain negative ids.")
    return value


def _sample_rate(values: Tensor) -> int:
    if values.ndim != 1 or values.numel() < 1:
        raise ValueError("sample rates must be a non-empty vector.")
    first = int(values[0].item())
    if not torch.equal(values, values.new_full(values.shape, first)):
        raise ValueError("BiCodec materialization requires one sample rate per batch.")
    return first


def _copy_grid_manifest(input_root: Path, output_root: Path) -> None:
    source = input_root / SPEAKER_GRID_MANIFEST_NAME
    target = output_root / SPEAKER_GRID_MANIFEST_NAME
    payload = source.read_bytes()
    if target.exists() and target.read_bytes() != payload:
        raise ValueError(
            f"codec grid manifest differs from source grid manifest: {target}."
        )
    if not target.exists():
        target.write_bytes(payload)
    load_speaker_grid_manifest(output_root)


def _ready(root: Path) -> bool:
    return (root / "_READY").is_file() and (root / "manifest.json").is_file()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--codec",
        type=qwen_tts.Codec,
        choices=tuple(qwen_tts.Codec),
        required=True,
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--devices", default="auto")
    parser.add_argument("--max-shard-samples", type=_positive_int_arg, default=100_000)
    parser.add_argument("--batch-size", type=_positive_int_arg, default=8)
    parser.add_argument("--num-workers", type=_non_negative_int_arg, default=4)
    parser.add_argument("--read-prefetch", type=_positive_int_arg, default=2)
    parser.add_argument("--write-workers", type=_non_negative_int_arg, default=4)
    parser.add_argument("--write-prefetch", type=_positive_int_arg, default=8)
    args = parser.parse_args(argv)
    if args.num_workers == 0:
        args.read_prefetch = None
    if args.write_workers == 0:
        args.write_prefetch = None
    return args


def _non_empty_string(value: str, *, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def _positive_int(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _non_negative_int(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return value


def _optional_positive_int(value: int | None, *, name: str) -> int | None:
    if value is None:
        return None
    return _positive_int(value, name=name)


def _positive_int_arg(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive.")
    return parsed


def _non_negative_int_arg(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative.")
    return parsed


if __name__ == "__main__":
    main()
