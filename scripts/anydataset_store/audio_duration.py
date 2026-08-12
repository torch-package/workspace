"""Transactionally add or rebase canonical audio duration metadata."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from anydataset import AnyDataset
from anydataset.store import ItemMetadataPatch, patch_item_metadata
from anydataset.types import AudioItem, AudioMeta, AudioView


@dataclass(frozen=True)
class Config:
    store: Path
    source: Path | None = None
    source_id: str | None = None
    overwrite: bool = False
    dry_run: bool = False
    log_every: int = 10_000

    def __post_init__(self) -> None:
        if (self.source is None) != (self.source_id is None):
            raise ValueError("source and source_id must be configured together.")
        if self.source_id is not None and (
            not isinstance(self.source_id, str) or not self.source_id
        ):
            raise ValueError("source_id must be a non-empty string.")


def main(argv: Sequence[str] | None = None) -> None:
    config = config_from_args(parse_args(argv))
    print(json.dumps(migrate(config), indent=2, sort_keys=True))


def migrate(config: Config) -> dict[str, object]:
    store = config.store.expanduser().resolve()
    source = None if config.source is None else config.source.expanduser().resolve()
    _validate_config(config, store=store, source=source)

    summary: dict[str, object] = {
        "store": str(store),
        "source": None if source is None else str(source),
        "source_id": config.source_id,
        "mode": "waveform" if source is None else "rebase",
        "dry_run": config.dry_run,
    }
    planned = _planned_patches(store, source=source, config=config)
    if config.dry_run:
        summary.update(_audit(planned, overwrite=config.overwrite))
        return summary

    result = patch_item_metadata(
        store,
        (patch for patch, _current in planned),
        on_mismatch="overwrite" if config.overwrite else "error",
    )
    summary.update(result.to_dict())
    summary["updated_audio_items"] = result.updated
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)

    waveform = subparsers.add_parser(
        "waveform",
        help="derive duration from each stored waveform payload",
    )
    _common_arguments(waveform)

    rebase = subparsers.add_parser(
        "rebase",
        help="copy duration from an aligned waveform/source store by sample_id",
    )
    _common_arguments(rebase)
    rebase.add_argument("source", type=Path)
    rebase.add_argument("--source-id", required=True)
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> Config:
    return Config(
        store=args.store,
        source=None if args.mode == "waveform" else args.source,
        source_id=None if args.mode == "waveform" else args.source_id,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        log_every=args.log_every,
    )


def _common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("store", type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace conflicting duration metadata",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log-every", type=_positive_int, default=10_000)


def _planned_patches(
    store: Path,
    *,
    source: Path | None,
    config: Config,
) -> Iterator[tuple[ItemMetadataPatch, object | None]]:
    target = AnyDataset.from_store(store, views=() if source is not None else None)
    source_dataset = None if source is None else AnyDataset.from_store(source, views=())
    try:
        if source_dataset is not None:
            _validate_rebase(target, source_dataset, source_id=config.source_id)
        total = len(target)
        for index in range(total):
            target_sample = target[index]
            source_sample = None if source_dataset is None else source_dataset[index]
            for ref, item in target_sample.items():
                if not isinstance(item, AudioItem):
                    continue
                if source_sample is None:
                    duration = _waveform_duration(item)
                else:
                    source_item = source_sample.get(ref)
                    if not isinstance(source_item, AudioItem):
                        raise ValueError(
                            f"Source sample {target.sample_id(index)!r} is missing "
                            f"audio item {ref!r}."
                        )
                    duration = _duration(source_item.duration())
                yield (
                    ItemMetadataPatch(
                        sample_id=target.sample_id(index),
                        sample_index=index,
                        ref=ref,
                        values={AudioMeta.DURATION.value: duration},
                    ),
                    item.meta.get(AudioMeta.DURATION),
                )
            if config.log_every and (index + 1) % config.log_every == 0:
                print(f"planned {index + 1}/{total} samples", file=sys.stderr)
    finally:
        _close(target)
        if source_dataset is not None:
            _close(source_dataset)


def _validate_rebase(
    target: AnyDataset,
    source: AnyDataset,
    *,
    source_id: str | None,
) -> None:
    if source_id is None:
        raise ValueError("duration rebase requires source_id.")
    actual_source_id = source.universe_id()
    if actual_source_id is None:
        raise ValueError(
            "duration rebase source store has no complete logical universe identity."
        )
    if actual_source_id != source_id:
        raise ValueError(
            f"source_id {source_id!r} does not match source universe "
            f"{actual_source_id!r}."
        )
    if len(target) != len(source):
        raise ValueError(
            f"duration rebase sample count mismatch: target={len(target)}, "
            f"source={len(source)}."
        )
    for index in range(len(target)):
        target_id = target.sample_id(index)
        source_sample_id = source.sample_id(index)
        if target_id != source_sample_id:
            raise ValueError(
                f"duration rebase sample_id mismatch at index {index}: "
                f"target={target_id!r}, source={source_sample_id!r}."
            )


def _waveform_duration(item: AudioItem) -> float:
    if AudioView.WAVEFORM not in item.views:
        raise ValueError("waveform duration migration requires AudioView.WAVEFORM.")
    waveform, sample_rate = item.waveform()
    return _duration(waveform.shape[-1] / sample_rate)


def _duration(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("audio duration must be a number.")
    duration = float(value)
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError("audio duration must be finite and positive.")
    return duration


def _audit(
    patches: Iterator[tuple[ItemMetadataPatch, object | None]],
    *,
    overwrite: bool,
) -> dict[str, int]:
    patch_count = 0
    updated = 0
    skipped = 0
    mismatched = 0
    for patch, current in patches:
        patch_count += 1
        duration = patch.values[AudioMeta.DURATION.value]
        if current is None:
            updated += 1
        elif current == duration:
            skipped += 1
        else:
            mismatched += 1
            if overwrite:
                updated += 1
    return {
        "patch_count": patch_count,
        "updated": updated,
        "updated_audio_items": updated,
        "skipped": skipped,
        "mismatched": mismatched,
    }


def _validate_config(config: Config, *, store: Path, source: Path | None) -> None:
    if not store.is_dir():
        raise FileNotFoundError(store)
    if source is not None and not source.is_dir():
        raise FileNotFoundError(source)
    _positive_int(config.log_every, name="log_every")


def _close(dataset: AnyDataset) -> None:
    close = getattr(dataset.dataset, "close", None)
    if callable(close):
        close()


def _positive_int(value: object, *, name: str = "value") -> int:
    if isinstance(value, str):
        try:
            value = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"{name} must be an integer.") from exc
    if isinstance(value, bool) or not isinstance(value, int):
        raise argparse.ArgumentTypeError(f"{name} must be an integer.")
    if value <= 0:
        raise argparse.ArgumentTypeError(f"{name} must be positive.")
    return value


if __name__ == "__main__":
    main()
