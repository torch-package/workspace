"""Materialize an audio-tokenizer view over a complete Qwen TTS speaker grid."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any

from anydataset.store import ViewMaterializer
from anydataset.types import AudioView, Modality, Role, TextMeta, TextReq, TextView

from zhuyin.datasets._audio_tokenizers import audio_tokenizer
from zhuyin.datasets.wmt19 import qwen_tts
from zhuyin.datasets.wmt19.qwen_tts import (
    SPEAKER_GRID_DEFAULT_VARIANT,
    copy_speaker_grid_manifest,
    load_speaker_grid_manifest,
    speaker_grid_root,
)
from zhuyin.env import context


@dataclass(frozen=True)
class TokenizerConfig:
    """Typed configuration for one Qwen TTS speaker-grid tokenizer view."""

    input_root: Path
    output_root: Path
    tokenizer: qwen_tts.Tokenizer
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
        output = prepare_tokenizer(config)
        summary = {
            "config": run_config(config),
            "output_root": str(output),
            "seconds": time.perf_counter() - started_at,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def prepare_tokenizer(config: TokenizerConfig) -> Path:
    """Materialize the tokenizer view described by a stable typed config."""

    _materialize_tokenizer(config)
    return config.output_root


def config_from_args(args: argparse.Namespace) -> TokenizerConfig:
    """Build the stable runtime configuration from parsed CLI options."""

    return tokenizer_config(
        input_root=speaker_grid_root(args.input_root, variant=args.variant),
        output_root=speaker_grid_root(
            args.output_root,
            tokenizer=args.tokenizer.value,
            variant=args.variant,
        ),
        tokenizer=args.tokenizer,
        split=args.split,
        devices=args.devices,
        max_shard_samples=args.max_shard_samples,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        read_prefetch=args.read_prefetch,
        write_workers=args.write_workers,
        write_prefetch=args.write_prefetch,
    )


def run_config(config: TokenizerConfig) -> dict[str, object]:
    """Return the JSON-serializable runtime config for reporting."""

    return {
        "input_root": str(config.input_root),
        "output_root": str(config.output_root),
        "tokenizer": config.tokenizer.value,
        "split": config.split,
        "devices": config.devices,
        "max_shard_samples": config.max_shard_samples,
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "read_prefetch": config.read_prefetch,
        "write_workers": config.write_workers,
        "write_prefetch": config.write_prefetch,
    }


def materialize_qwen_tts_tokenizer_grid(
    *,
    input_root: str | PathLike[str],
    output_root: str | PathLike[str],
    tokenizer: qwen_tts.Tokenizer | str,
    split: str = "train",
    devices: str = "auto",
    max_shard_samples: int = 100_000,
    batch_size: int = 8,
    num_workers: int = 4,
    read_prefetch: int | None = 2,
    write_workers: int = 4,
    write_prefetch: int | None = 8,
) -> Path:
    """Materialize and validate one tokenizer view over a Qwen TTS speaker grid."""

    config = tokenizer_config(
        input_root=input_root,
        output_root=output_root,
        tokenizer=tokenizer,
        split=split,
        devices=devices,
        max_shard_samples=max_shard_samples,
        batch_size=batch_size,
        num_workers=num_workers,
        read_prefetch=read_prefetch,
        write_workers=write_workers,
        write_prefetch=write_prefetch,
    )
    _materialize_tokenizer(config)
    return config.output_root


def tokenizer_config(
    *,
    input_root: str | PathLike[str],
    output_root: str | PathLike[str],
    tokenizer: qwen_tts.Tokenizer | str,
    split: str = "train",
    devices: str = "auto",
    max_shard_samples: int = 100_000,
    batch_size: int = 8,
    num_workers: int = 4,
    read_prefetch: int | None = 2,
    write_workers: int = 4,
    write_prefetch: int | None = 8,
) -> TokenizerConfig:
    """Return the validated config used by the tokenizer-grid workflow."""

    resolved_num_workers = _non_negative_int(num_workers, name="num_workers")
    resolved_write_workers = _non_negative_int(write_workers, name="write_workers")
    return TokenizerConfig(
        input_root=Path(input_root).expanduser(),
        output_root=Path(output_root).expanduser(),
        tokenizer=qwen_tts.Tokenizer(tokenizer),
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


def _materialize_tokenizer(config: TokenizerConfig) -> None:
    load_speaker_grid_manifest(config.input_root)
    descriptor = audio_tokenizer(config.tokenizer.value)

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
            provider_id=descriptor.provider_id,
            output=descriptor.output,
        ).write(
            dataset_factory=StoreDatasetFactory(config.input_root, config.split),
            provider_factory=descriptor,
            devices=config.devices,
        )

    copy_speaker_grid_manifest(config.input_root, config.output_root)
    _validate_tokenizer_grid(
        config.tokenizer,
        root=config.output_root,
        split=config.split,
    )


@dataclass(frozen=True)
class StoreDatasetFactory:
    root: Path
    split: str

    def __call__(self) -> Any:
        return qwen_tts.speaker_grid(
            root=self.root,
            split=self.split,
        ).load().cells


def flat_text_schema() -> dict[tuple[Role, Modality], TextReq]:
    return {
        (Role.DEFAULT, Modality.TEXT): TextReq(
            views=frozenset({TextView.TEXT, TextView.SPEAKERS}),
            meta=frozenset({TextMeta.SOURCE_INDEX, TextMeta.LANG}),
        )
    }


def _validate_tokenizer_grid(
    tokenizer: qwen_tts.Tokenizer,
    *,
    root: Path,
    split: str,
) -> None:
    grid = qwen_tts.speaker_grid(
        tokenizer=tokenizer,
        root=root,
        split=split,
    ).load()
    if len(grid.cells) < 1 or len(grid) < 1 or not grid.text_roles or not grid.speaker_ids:
        raise ValueError(f"Qwen TTS {tokenizer.value} grid is empty: {root}.")
    grid.select(
        source=grid.source_indices[0],
        text=grid.text_roles[0],
        speaker=grid.speaker_ids[0],
    ).load(view=_tokenizer_audio_view(tokenizer))


def _tokenizer_audio_view(tokenizer: qwen_tts.Tokenizer) -> AudioView:
    return audio_tokenizer(tokenizer.value).output


def _ready(root: Path) -> bool:
    return (root / ".ready").is_file() and (root / "dataset.json").is_file()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument(
        "--tokenizer",
        dest="tokenizer",
        type=qwen_tts.Tokenizer,
        choices=tuple(qwen_tts.Tokenizer),
        required=True,
    )
    parser.add_argument("--variant", default=SPEAKER_GRID_DEFAULT_VARIANT)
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
