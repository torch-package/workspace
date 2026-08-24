"""Migrate a legacy WMT19 LongCat store into the current MOSS view contract.

The source store is read-only and is never modified. Legacy LongCat payloads
use ``semantic_codes`` plus ``acoustic_codes``; the current store keeps one
``[frame, 4]`` ``AudioView.LONGCAT`` tensor for each audio role. The output is
written to a sibling temporary directory and atomically published only after
its manifest, provenance, sample count, and boundary samples validate.

This workflow is for a prepared historical store. It does not synthesize
audio, load the LongCat model, or make the old ``wmt19_tts`` path a loader
fallback. Pass the destination explicitly, for example::

    python -m scripts.anydataset_store.migrate_wmt19_longcat \
        /zoomai/colddata/video/yin.zhu/datasets/wmt19_tts/longcat \
        /zoomai/video/yin.zhu/datasets/wmt19/moss_tts/longcat/train
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

from anydataset.dataset import MapStyleABC
from anydataset.store import DatasetWriter
from anydataset.store.materialize.materializer import ViewMaterializer
from anydataset.store.reader import StoreDataset, read_store_dataset
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioReq,
    AudioView,
    Modality,
    Role,
    Sample,
    TextItem,
    TextReq,
)
from anydataset.types.item import Requirement

from zhuyin.datasets._longcat_migration import convert_sample
from zhuyin.datasets.wmt19 import WMT19

_LONGCAT_FRAME_RATE = 16_000.0 / 960.0


@dataclass(frozen=True)
class Config:
    """Inputs and output policy for one immutable store migration."""

    input_dir: Path
    output_dir: Path
    split: str = "train"
    max_shard_samples: int = 100_000
    infer_duration: bool = True


@dataclass
class _Stats:
    samples: int = 0
    audio_items: int = 0
    mismatched_views: int = 0
    trimmed_semantic_frames: int = 0
    trimmed_acoustic_frames: int = 0
    inferred_durations: int = 0


@dataclass(frozen=True)
class _MigratedDataset(MapStyleABC):
    source: StoreDataset
    schema: dict[tuple[Role, Modality], Requirement]
    stats: _Stats
    infer_duration: bool

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int) -> Sample:
        sample, merge_stats = convert_sample(self.source[index])
        self.stats.samples += 1
        self.stats.mismatched_views += merge_stats[0]
        self.stats.trimmed_semantic_frames += merge_stats[1]
        self.stats.trimmed_acoustic_frames += merge_stats[2]
        selected = _select_current_schema(
            sample,
            self.schema,
            sample_index=index,
            infer_duration=self.infer_duration,
            stats=self.stats,
        )
        return selected

    def sample_id(self, index: int) -> str:
        return self.source.sample_id(index)

    def universe_id(self) -> str | None:
        return self.source.universe_id()


def main(argv: Sequence[str] | None = None) -> None:
    config = config_from_args(parse_args(argv))
    print(json.dumps(migrate(config), ensure_ascii=False, indent=2, sort_keys=True))


def migrate(config: Config) -> dict[str, object]:
    """Convert and atomically publish one historical LongCat store."""

    input_dir = config.input_dir.expanduser().resolve()
    output_dir = config.output_dir.expanduser().resolve()
    _validate_config(config, input_dir=input_dir, output_dir=output_dir)

    binding = (
        WMT19(split=config.split)
        .synthesize("moss")
        .tokenize("longcat", root=output_dir)
        ._binding()
    )
    schema = dict(binding.schema)
    views = tuple(
        (role, modality, view)
        for (role, modality), requirement in schema.items()
        for view in requirement.views
    )
    materializer = ViewMaterializer(
        output_dir,
        split=config.split,
        dataset_id=config.split,
        input_id=binding.input_id,
        provider_id=binding.provider_id,
        output=binding.output,
        schema=binding.schema,
    )
    output_id = materializer._output_id
    if binding.input_id is None or output_id is None:
        raise RuntimeError("current LongCat binding did not resolve complete provenance.")
    provenance = {
        "input_id": binding.input_id,
        "provider_id": binding.provider_id,
        "output_id": output_id,
    }

    stats = _Stats()
    # The US historical LongCat source is intentionally schema-v2.  Allowing
    # legacy input is scoped to this explicit migration boundary; the staged
    # current-contract output remains validated with the strict reader below.
    with read_store_dataset(input_dir, legacy_policy="allow") as source:
        _validate_source(source, split=config.split)
        if source.manifest.sample_count == 0:
            raise ValueError("LongCat migration requires a non-empty source store.")
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        prefix = f".{output_dir.name}.longcat-migration-"
        with TemporaryDirectory(prefix=prefix, dir=str(output_dir.parent)) as temporary:
            staged = Path(temporary) / "store"
            mapped = _MigratedDataset(
                source=source,
                schema=schema,
                stats=stats,
                infer_duration=config.infer_duration,
            )
            DatasetWriter(
                staged,
                dataset_id=config.split,
                split=config.split,
                views=views,
                max_shard_samples=config.max_shard_samples,
                provenance=provenance,
            ).write(mapped)
            _validate_staged_store(
                staged,
                source=source,
                views=views,
                provenance=provenance,
                expected_count=source.manifest.sample_count,
                split=config.split,
            )
            if output_dir.exists():
                raise FileExistsError(output_dir)
            staged.rename(output_dir)

    return {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "split": config.split,
        "sample_count": stats.samples,
        "audio_items": stats.audio_items,
        "mismatched_views": stats.mismatched_views,
        "trimmed_semantic_frames": stats.trimmed_semantic_frames,
        "trimmed_acoustic_frames": stats.trimmed_acoustic_frames,
        "inferred_durations": stats.inferred_durations,
        "provenance": provenance,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-shard-samples", type=_positive_int, default=100_000)
    parser.add_argument(
        "--no-infer-duration",
        action="store_true",
        help="Fail when a legacy audio item lacks AudioMeta.DURATION.",
    )
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> Config:
    return Config(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        split=args.split,
        max_shard_samples=args.max_shard_samples,
        infer_duration=not args.no_infer_duration,
    )


def _select_current_schema(
    sample: Sample,
    schema: dict[tuple[Role, Modality], Requirement],
    *,
    sample_index: int,
    infer_duration: bool,
    stats: _Stats,
) -> Sample:
    output: Sample = {}
    for ref, requirement in schema.items():
        try:
            item = sample[ref]
        except KeyError as exc:
            raise ValueError(
                f"migrated sample {sample_index} is missing item {ref!r}."
            ) from exc
        if isinstance(item, AudioItem):
            item = _ensure_duration(
                item,
                ref=ref,
                sample_index=sample_index,
                infer_duration=infer_duration,
                stats=stats,
            )
        try:
            if isinstance(item, AudioItem):
                selected = item.select_by(cast(AudioReq, requirement))
            elif isinstance(item, TextItem):
                selected = item.select_by(cast(TextReq, requirement))
            else:
                raise TypeError(f"migrated sample {sample_index} has invalid item at {ref!r}.")
        except KeyError as exc:
            raise ValueError(
                f"migrated sample {sample_index} does not satisfy schema at {ref!r}."
            ) from exc
        if isinstance(selected, AudioItem):
            stats.audio_items += 1
        elif not isinstance(selected, TextItem):
            raise TypeError(f"migrated sample {sample_index} has invalid item at {ref!r}.")
        output[ref] = selected
    return output


def _ensure_duration(
    item: AudioItem,
    *,
    ref: tuple[Role, Modality],
    sample_index: int,
    infer_duration: bool,
    stats: _Stats,
) -> AudioItem:
    duration = item.meta.get(AudioMeta.DURATION)
    if duration is not None:
        return item
    if not infer_duration:
        raise ValueError(
            f"migrated sample {sample_index} audio {ref!r} is missing "
            "AudioMeta.DURATION."
        )
    value = item.views[AudioView.LONGCAT]
    frames = getattr(value, "shape", (0,))[0]
    if not isinstance(frames, int) or frames <= 0:
        raise ValueError(
            f"migrated sample {sample_index} audio {ref!r} has invalid LongCat frames."
        )
    stats.inferred_durations += 1
    return AudioItem(
        views=item.views,
        meta={**item.meta, AudioMeta.DURATION: float(frames) / _LONGCAT_FRAME_RATE},
    )


def _validate_source(source: StoreDataset, *, split: str) -> None:
    if source.manifest.split != split:
        raise ValueError(
            f"source store split {source.manifest.split!r} does not match {split!r}."
        )


def _validate_staged_store(
    root: Path,
    *,
    source: StoreDataset,
    views: tuple[tuple[Role, Modality, Any], ...],
    provenance: dict[str, str],
    expected_count: int,
    split: str,
) -> None:
    with read_store_dataset(root, views=views) as dataset:
        if dataset.manifest.dataset_id != split:
            raise ValueError("migrated store dataset_id does not match the target split.")
        if dataset.manifest.split != split:
            raise ValueError("migrated store split does not match the target split.")
        if dataset.manifest.sample_count != expected_count:
            raise ValueError("migrated store sample count does not match the source.")
        if dict(dataset.manifest.provenance) != provenance:
            raise ValueError("migrated store provenance does not match the target contract.")
        for index in (0, expected_count - 1):
            if dataset.sample_id(index) != source.sample_id(index):
                raise ValueError(f"migrated store sample_id changed at index {index}.")
            _ = dataset[index]


def _validate_config(config: Config, *, input_dir: Path, output_dir: Path) -> None:
    if not input_dir.is_dir():
        raise FileNotFoundError(input_dir)
    if input_dir == output_dir:
        raise ValueError("LongCat migration input_dir and output_dir must differ.")
    if input_dir in output_dir.parents or output_dir in input_dir.parents:
        raise ValueError("LongCat migration input_dir and output_dir must not be nested.")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    if not isinstance(config.split, str) or not config.split:
        raise ValueError("split must be a non-empty string.")
    _positive_int(config.max_shard_samples)


def _positive_int(value: object) -> int:
    if isinstance(value, str):
        try:
            value = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("value must be an integer.") from exc
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer.")
    return value


if __name__ == "__main__":
    main()
