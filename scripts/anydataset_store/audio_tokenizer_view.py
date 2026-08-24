"""Materialize one audio-tokenizer view from a WMT19-TTS audio export.

This is a store-maintenance workflow: it reads a complete prepared waveform
store and publishes a resumable tokenizer store.  ``--live`` uses the online
producer API so committed fragments are visible while the run is active.  It
intentionally does not select a source-owned
:class:`~zhuyin.datasets.wmt19.WMT19` dynamic view.

For the historical US WMT19-TTS export, omitted path arguments resolve from
the workspace location contract. The defaults read
``datasets/text_to_speech/moss_tts_us_export`` and publish the canonical
split leaf at ``datasets/wmt19/moss_tts/{tokenizer}/{split}``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from anydataset import AnyDataset, Spec
from anydataset.provider import PinnedAudioTokenizerFactory
from anydataset.store.materialize.materializer import ViewMaterializer
from anydataset.types import (
    AudioItem,
    AudioMeta,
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

from zhuyin._audio_tokenizer_bindings import audio_tokenizer_binding
from zhuyin.datasets.wmt19 import WMT19
from zhuyin.env import datasets_home, dynamic_home

_EXPORT_RELATIVE = Path("text_to_speech") / "moss_tts_us_export"
_MOSS_RESOURCE_RELATIVE = Path("wmt19") / "moss_tts"


@dataclass(frozen=True)
class AudioTokenizerViewConfig:
    """Input, output, and execution settings for one prepared-store view."""

    tokenizer: str
    input_dir: Path
    audio_root: Path
    legacy_audio_root: Path
    output_dir: Path
    split: str
    device: str
    max_shard_samples: int
    batch_size: int
    commit_samples: int | None
    num_workers: int
    prefetch_factor: int | None
    write_workers: int
    write_prefetch: int | None
    live: bool


def main(argv: Sequence[str] | None = None) -> int:
    """Materialize the requested tokenizer view and print its resumable status."""

    config = config_from_args(parse_args(argv))
    started = time.monotonic()
    descriptor = audio_tokenizer_binding(config.tokenizer)
    dataset_factory = ShardedCsvDatasetFactory(
        config.input_dir,
        config.audio_root,
        config.legacy_audio_root,
        config.split,
    )
    materializer_options: dict[str, Any] = {
        "split": config.split,
        "max_shard_samples": config.max_shard_samples,
        "batch_size": config.batch_size,
        "fragment_samples": config.commit_samples,
        "num_workers": config.num_workers,
        "prefetch_factor": config.prefetch_factor,
        "write_workers": config.write_workers,
        "write_prefetch": config.write_prefetch,
        "keep_schema": text_schema(),
    }
    if config.live:
        materializer_options.update(_online_contract(config, descriptor))
    materializer = ViewMaterializer(config.output_dir, **materializer_options)
    if config.live:
        status = materializer.produce(
            dataset_factory=dataset_factory,
            provider_factory=descriptor,
            device=config.device,
            max_new_samples=_dataset_length(dataset_factory),
        )
    else:
        status = materializer.write(
            dataset_factory=dataset_factory,
            provider_factory=descriptor,
            devices=config.device,
        )
    print(
        json.dumps(
            {
                "config": _config_value(config),
                "elapsed_seconds": time.monotonic() - started,
                "status": str(status),
            },
            ensure_ascii=False,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


@dataclass(frozen=True)
class ShardedCsvDatasetFactory:
    """Open and decode a WMT19-TTS sharded CSV waveform export."""

    input_dir: Path
    audio_root: Path
    legacy_audio_root: Path
    split: str

    def __call__(self) -> AnyDataset:
        return AnyDataset(
            Spec(source="sharded_csv", path=str(self.input_dir), split=self.split),
            parse_fn=ShardedCsvParser(self.audio_root, self.legacy_audio_root),
        )


@dataclass(frozen=True)
class ShardedCsvParser:
    """Convert one US MOSS-TTS export row to paired waveform samples."""

    audio_root: Path
    legacy_audio_root: Path

    def __call__(self, row: dict[str, str]) -> Sample:
        try:
            return {
                (Role.SOURCE, Modality.AUDIO): _waveform_item(
                    _audio_path(
                        row["source/audio"],
                        audio_root=self.audio_root,
                        legacy_audio_root=self.legacy_audio_root,
                    )
                ),
                (Role.SOURCE, Modality.TEXT): TextItem(
                    views={TextView.TEXT: row["source/text"]},
                    meta={TextMeta.LANG: Lang(row["source/lang"])},
                ),
                (Role.TARGET, Modality.AUDIO): _waveform_item(
                    _audio_path(
                        row["target/audio"],
                        audio_root=self.audio_root,
                        legacy_audio_root=self.legacy_audio_root,
                    )
                ),
                (Role.TARGET, Modality.TEXT): TextItem(
                    views={TextView.TEXT: row["target/text"]},
                    meta={TextMeta.LANG: Lang(row["target/lang"])},
                ),
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid WMT19-TTS sharded CSV row: {row}") from exc


def text_schema() -> dict[tuple[Role, Modality], TextReq]:
    """Keep source/target text fields required by historical codec stores."""

    return {
        (role, Modality.TEXT): TextReq(
            views=frozenset({TextView.TEXT}), meta=frozenset({TextMeta.LANG})
        )
        for role in (Role.SOURCE, Role.TARGET)
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse one generic prepared-audio tokenizer materialization command."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", choices=("bicodec", "glm4"))
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--audio-root", type=Path)
    parser.add_argument("--legacy-audio-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-shard-samples", type=_positive_int, default=100_000)
    parser.add_argument("--batch-size", type=_positive_int)
    parser.add_argument("--commit-samples", type=_positive_int)
    parser.add_argument("--num-workers", type=_non_negative_int, default=0)
    parser.add_argument("--prefetch-factor", type=_positive_int, default=2)
    parser.add_argument("--write-workers", type=_non_negative_int, default=1)
    parser.add_argument("--write-prefetch", type=_positive_int, default=2)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Publish committed fragments continuously through the online API.",
    )
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> AudioTokenizerViewConfig:
    """Resolve command-line paths and tokenizer-specific batch defaults."""

    input_dir = args.input_dir or datasets_home() / _EXPORT_RELATIVE
    audio_root = args.audio_root or input_dir
    legacy_audio_root = (
        args.legacy_audio_root or dynamic_home() / "train" / _EXPORT_RELATIVE
    )
    output_dir = (
        args.output_dir
        or datasets_home() / _MOSS_RESOURCE_RELATIVE / args.tokenizer / args.split
    )
    return AudioTokenizerViewConfig(
        tokenizer=args.tokenizer,
        input_dir=input_dir.expanduser().resolve(),
        audio_root=audio_root.expanduser().resolve(),
        legacy_audio_root=legacy_audio_root.expanduser().resolve(),
        output_dir=output_dir.expanduser().resolve(),
        split=args.split,
        device=args.device,
        max_shard_samples=args.max_shard_samples,
        batch_size=(
            args.batch_size
            if args.batch_size is not None
            else (16 if args.tokenizer == "glm4" else 24)
        ),
        commit_samples=args.commit_samples,
        num_workers=args.num_workers,
        prefetch_factor=None if args.num_workers == 0 else args.prefetch_factor,
        write_workers=args.write_workers,
        write_prefetch=None if args.write_workers == 0 else args.write_prefetch,
        live=args.live,
    )


def _online_contract(
    config: AudioTokenizerViewConfig,
    descriptor: PinnedAudioTokenizerFactory,
) -> dict[str, Any]:
    """Return the provenance and output contract required by ``produce``."""

    binding = (
        WMT19(split=config.split)
        .synthesize("moss")
        .tokenize(config.tokenizer, root=config.output_dir)
        ._binding()
    )
    if descriptor.provider_id != binding.provider_id:
        raise ValueError("Tokenizer descriptor does not match the WMT19 binding.")
    output_identity = hashlib.sha256(str(config.output_dir).encode()).hexdigest()[:16]
    staging_base = Path(
        os.environ.get("ANYDATASET_HOME", str(dynamic_home() / "anydataset"))
    )
    return {
        "dataset_id": binding.dataset_id,
        "input_id": binding.input_id,
        "provider_id": binding.provider_id,
        "output": binding.output,
        "schema": binding.schema,
        "staging_dir": (
            staging_base
            / "materialize"
            / "wmt19-moss-export"
            / config.tokenizer
            / config.split
            / f"root-{output_identity}"
        ),
    }


def _dataset_length(factory: ShardedCsvDatasetFactory) -> int:
    """Resolve the complete CSV universe before one long live producer call."""

    dataset = factory()
    try:
        return len(dataset)
    finally:
        close = getattr(dataset, "close", None)
        if callable(close):
            close()


def _config_value(config: AudioTokenizerViewConfig) -> dict[str, object]:
    return {
        name: str(value) if isinstance(value, Path) else value
        for name, value in asdict(config).items()
    }


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def _audio_path(
    value: str,
    *,
    audio_root: Path,
    legacy_audio_root: Path,
) -> Path:
    """Map one recorded US export audio path to its colddata FLAC path."""

    if not isinstance(value, str) or not value:
        raise TypeError("WMT19-TTS audio path must be a non-empty string.")
    legacy = str(legacy_audio_root)
    current = str(audio_root)
    if value.startswith(f"{legacy}/"):
        value = f"{current}/{value.removeprefix(legacy + '/') }"
    elif not value.startswith(f"{current}/"):
        raise ValueError(
            "WMT19-TTS audio path must start with the configured legacy or "
            f"current export root: {value}"
        )
    return Path(value.replace("/rank", "/train/shard", 1))


def _load_audio(path: Path) -> Any:
    """Decode one export FLAC into AnyDataset's waveform payload contract."""

    import torchaudio

    return torchaudio.load(path)


def _waveform_item(path: Path) -> AudioItem:
    """Decode one waveform and retain the duration required by live token views."""

    waveform, sample_rate = _load_audio(path)
    if not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError(f"invalid audio sample rate for {path}: {sample_rate!r}")
    shape = getattr(waveform, "shape", None)
    frames = shape[-1] if shape else len(waveform)
    if not isinstance(frames, int) or frames < 0:
        raise ValueError(f"invalid audio frame count for {path}: {frames!r}")
    return AudioItem(
        views={AudioView.WAVEFORM: (waveform, sample_rate)},
        meta={AudioMeta.DURATION: frames / sample_rate},
    )


if __name__ == "__main__":
    raise SystemExit(main())
