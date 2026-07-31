"""Materialize a codec view over a complete Qwen TTS speaker grid."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
    ROLE_SPEAKER_MANIFEST_NAME,
    load_role_speaker_grid,
)
from zhuyin.datasets.qwen_tts_speech import (
    QwenCodec,
    qwen_tts_speaker_codec_grid,
    qwen_tts_speaker_grid,
)
from zhuyin.env import context

if TYPE_CHECKING:
    from anytrain.codec import SemanticAcousticCodec


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    with context():
        started_at = time.perf_counter()
        output = prepare_codec_view(args)
        summary = {
            "codec": args.codec.value,
            "input_root": str(args.input_root),
            "output_root": str(output),
            "split": args.split,
            "seconds": time.perf_counter() - started_at,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def prepare_codec_view(args: argparse.Namespace) -> Path:
    input_root = args.input_root.expanduser()
    output_root = args.output_root.expanduser()
    load_role_speaker_grid(input_root)

    if not _ready(output_root):
        ViewMaterializer(
            output_root,
            split=args.split,
            max_shard_samples=args.max_shard_samples,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            prefetch_factor=args.read_prefetch,
            write_workers=args.write_workers,
            write_prefetch=args.write_prefetch,
            keep_schema=flat_text_schema(),
            input_id=f"qwen-tts-grid-{input_root.name}-{args.split}",
            provider_id=args.codec.value,
        ).write(
            dataset_factory=StoreDatasetFactory(input_root, args.split),
            provider_factory=_provider_factory(args.codec),
            devices=args.devices,
        )

    _copy_grid_manifest(input_root, output_root)
    qwen_tts_speaker_codec_grid(
        codec=args.codec,
        root=output_root,
        split=args.split,
    )
    return output_root


@dataclass(frozen=True)
class StoreDatasetFactory:
    root: Path
    split: str

    def __call__(self) -> Any:
        return qwen_tts_speaker_grid(root=self.root, split=self.split).cells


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
            meta=frozenset({TextMeta.SOURCE_INDEX}),
        )
    }


def _provider_factory(codec: QwenCodec) -> FrameCodecFactory | BiCodecFactory:
    if codec is QwenCodec.LONGCAT:
        return FrameCodecFactory("longcat", AudioView.LONGCAT)
    if codec is QwenCodec.BICODEC:
        return BiCodecFactory()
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
    source = input_root / ROLE_SPEAKER_MANIFEST_NAME
    target = output_root / ROLE_SPEAKER_MANIFEST_NAME
    payload = source.read_bytes()
    if target.exists() and target.read_bytes() != payload:
        raise ValueError(
            f"codec grid manifest differs from source grid manifest: {target}."
        )
    if not target.exists():
        target.write_bytes(payload)
    load_role_speaker_grid(output_root)


def _ready(root: Path) -> bool:
    return (root / "_READY").is_file() and (root / "manifest.json").is_file()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--codec", type=QwenCodec, choices=tuple(QwenCodec), required=True)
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
