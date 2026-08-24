"""Import the historical US MOSS-TTS export into the WMT19-clean store.

The historical export is a ``sharded_csv`` source with external WAV files.
This workflow replays those already-generated waveforms into the canonical
``wmt19_clean`` waveform store.  It never invokes a TTS model,
rewrites the source WAVs, or silently drops rows: each historical row must
    carry a unique prepared ``wmt19_clean/{split}/{index}`` ID whose text and
    language match the corresponding WMT19-clean sample.  A historical export
    may therefore be a sparse, unfinished subset of the full native universe;
    only its indexed rows are replayed and the resumable store remains unsealed.
    The ID index is checkpointed in a stable AnyDataset index directory, so
    materializer staging migrations do not invalidate a completed CSV scan.
When duplicate rows have the same native text and languages, the newer
source/target WAV pair is selected by file modification time; conflicting
native text or languages still fail fast.

After this import succeeds, a tokenizer workflow can consume the waveform
store from the corresponding ``wmt19_clean`` resource family.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from anydataset import AnyDataset, Spec
from anydataset.dataset import MapStyleABC
from anydataset.store.materialize.materializer import SampleMaterializer
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    Modality,
    Role,
    Sample,
    TextItem,
    TextMeta,
    TextView,
)

from scripts.anydataset_store.audio_tokenizer_view import ShardedCsvParser
from zhuyin.datasets.wmt19._moss import (
    MossProviderFactory,
    text_schema,
    waveform_schema,
)
from zhuyin.datasets.wmt19_clean import wmt19_clean
from zhuyin.env import datasets_home, dynamic_home

_INDEX_CACHE_VERSION = 1
_INDEX_COMMIT_ROWS = 100_000


@dataclass(frozen=True)
class Config:
    input_dir: Path
    audio_root: Path
    legacy_audio_root: Path
    native_root: Path | None
    output_root: Path
    split: str
    max_shard_samples: int
    batch_size: int
    commit_samples: int
    num_workers: int
    prefetch_factor: int
    write_workers: int
    write_prefetch: int
    duplicate_policy: str
    rebuild_index: bool
    dry_run: bool


@dataclass(frozen=True)
class IndexedHistoricalDataset(MapStyleABC):
    """Expose a sparse historical subset in the prepared WMT19-clean index space."""

    native: Any
    legacy: AnyDataset
    legacy_positions: Mapping[int, int]

    def __post_init__(self) -> None:
        if not self.legacy_positions:
            raise ValueError("historical export contains no usable native indexes.")
        if min(self.legacy_positions) < 0 or max(self.legacy_positions) >= len(self.native):
            raise ValueError(
                "historical export contains a source index outside the prepared "
                f"WMT19-clean universe of {len(self.native)} samples."
            )

    def __len__(self) -> int:
        return len(self.native)

    def __getitem__(self, index: int) -> Sample:
        native = self.native[index]
        legacy_position = self.legacy_positions.get(index)
        if legacy_position is None:
            return native
        legacy = _with_duration(self.legacy[legacy_position])
        _verify_text_alignment(index, native, legacy)
        return legacy

    def sample_id(self, index: int) -> str:
        return self.native.sample_id(index)

    def global_index(self, index: int) -> int:
        return self.native.global_index(index)

    def universe_id(self) -> str:
        identity = getattr(self.native, "universe_id", None)
        if not callable(identity):
            raise TypeError("native WMT19-clean dataset must provide universe_id().")
        return cast(str, identity())

    @property
    def migrated_indexes(self) -> tuple[int, ...]:
        return tuple(sorted(self.legacy_positions))


@dataclass(frozen=True)
class IndexedHistoricalDatasetFactory:
    """Reopen one aligned historical dataset independently in reader workers."""

    native_root: Path | None
    input_dir: Path
    audio_root: Path
    legacy_audio_root: Path
    split: str
    legacy_positions: Mapping[int, int]

    def __call__(self) -> IndexedHistoricalDataset:
        native = wmt19_clean(root=self.native_root, split=self.split)
        legacy = AnyDataset(
            Spec(source="sharded_csv", path=str(self.input_dir), split=self.split),
            parse_fn=ShardedCsvParser(self.audio_root, self.legacy_audio_root),
        )
        return IndexedHistoricalDataset(
            native=native,
            legacy=legacy,
            legacy_positions=self.legacy_positions,
        )


@dataclass(frozen=True)
class ReplayProviderFactory:
    """Replay existing waveform views through SampleMaterializer."""

    output: AudioView = AudioView.WAVEFORM
    provider_id: str = MossProviderFactory().provider_id

    def __call__(self, _device: str) -> ReplayProvider:
        return ReplayProvider(self.output)


@dataclass(frozen=True)
class ReplayProvider:
    output: AudioView

    def __call__(self, sample: Sample) -> Sample:
        return _audio_only(sample, self.output)

    def call_batch(self, samples: Sequence[Sample]) -> tuple[Sample, ...]:
        return tuple(self(sample) for sample in samples)


def main(argv: Sequence[str] | None = None) -> int:
    """Validate or import the historical export without touching its source."""

    config = config_from_args(parse_args(argv))
    started = time.monotonic()
    legacy = AnyDataset(
        Spec(source="sharded_csv", path=str(config.input_dir), split=config.split),
        parse_fn=ShardedCsvParser(config.audio_root, config.legacy_audio_root),
    )
    staging_dir = _staging_dir(config)
    legacy_positions, duplicate_rows = _legacy_positions(
        legacy,
        audio_root=config.audio_root,
        legacy_audio_root=config.legacy_audio_root,
        duplicate_policy=config.duplicate_policy,
        split=config.split,
        cache_path=_index_cache_path(config),
        rebuild=config.rebuild_index,
    )
    aligned_factory = IndexedHistoricalDatasetFactory(
        native_root=config.native_root,
        input_dir=config.input_dir,
        audio_root=config.audio_root,
        legacy_audio_root=config.legacy_audio_root,
        split=config.split,
        legacy_positions=legacy_positions,
    )
    aligned = aligned_factory()
    output_dir = config.output_root / "waveform" / config.split

    if config.dry_run:
        # The dry-run deliberately decodes every row without creating output;
        # normal migration performs the same checks while writing once.
        _verify_all_rows(aligned)
        result = {
            "dry_run": True,
            "native_samples": len(aligned),
            "migrated_samples": len(aligned.migrated_indexes),
            "duplicate_export_rows": duplicate_rows,
            "output_root": str(config.output_root),
        }
    else:
        provider = ReplayProviderFactory()
        output_dir = config.output_root / "waveform" / config.split
        materializer = SampleMaterializer(
            output_dir,
            staging_dir=staging_dir,
            split=config.split,
            dataset_id=config.split,
            keep_schema=text_schema(),
            input_id=f"wmt19-clean-source-v1:{config.split}",
            provider_id=provider.provider_id,
            output=provider.output,
            schema=waveform_schema(),
            max_shard_samples=config.max_shard_samples,
            batch_size=config.batch_size,
            fragment_samples=config.commit_samples,
            num_workers=config.num_workers,
            prefetch_factor=config.prefetch_factor,
            write_workers=config.write_workers,
            write_prefetch=config.write_prefetch,
        )
        materializer.write(
            dataset_factory=aligned_factory,
            provider_factory=provider,
            devices="cpu",
            sample_indexes=aligned.migrated_indexes,
            finalize=False,
        )
        result = {
            "dry_run": False,
            "native_samples": len(aligned),
            "migrated_samples": len(aligned.migrated_indexes),
            "duplicate_export_rows": duplicate_rows,
            "output_root": str(config.output_root),
            "waveform_store": str(output_dir),
            "sealed": False,
        }

    result["elapsed_seconds"] = time.monotonic() - started
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


def _staging_dir(config: Config) -> Path:
    configured = os.environ.get("WMT19_MOSS_MIGRATE_STAGING_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    return config.output_root / "waveform" / f".{config.split}.staging"


def _index_cache_path(config: Config) -> Path:
    """Return the stable cache path independent of resumable materializer state."""

    configured = os.environ.get("WMT19_MOSS_MIGRATE_INDEX_CACHE")
    if configured:
        return Path(configured).expanduser().resolve()
    return (
        config.output_root
        / "waveform"
        / f".{config.split}.historical_export_index.sqlite3"
    )


def _source_index(value: object, *, split: str, role: str) -> int:
    if not isinstance(value, str):
        raise TypeError(f"historical {role}/id must be a string.")
    prefix = f"wmt19_clean/{split}/"
    suffix = f"/{role}"
    if not value.startswith(prefix) or not value.endswith(suffix):
        raise ValueError(f"unexpected historical {role}/id: {value!r}")
    token = value[len(prefix) : -len(suffix)]
    if not token.isdecimal():
        raise ValueError(f"historical {role}/id index is not numeric: {value!r}")
    return int(token)


def _verify_all_rows(dataset: IndexedHistoricalDataset) -> None:
    for index in dataset.migrated_indexes:
        dataset[index]
        if index and index % 100_000 == 0:
            print(json.dumps({"verified_native_samples": index}), flush=True)


def _verify_text_alignment(index: int, native: Sample, legacy: Sample) -> None:
    for role in (Role.SOURCE, Role.TARGET):
        native_text = cast(TextItem, native[role, Modality.TEXT])
        legacy_text = cast(TextItem, legacy[role, Modality.TEXT])
        native_value = native_text.views[TextView.TEXT]
        legacy_value = legacy_text.views[TextView.TEXT]
        native_lang = native_text.meta[TextMeta.LANG]
        legacy_lang = legacy_text.meta[TextMeta.LANG]
        if (native_value, native_lang) != (legacy_value, legacy_lang):
            raise ValueError(
                "historical export is not aligned with prepared WMT19-clean at index "
                f"{index}: native={(native_value, native_lang)!r}, "
                f"legacy={(legacy_value, legacy_lang)!r}."
            )


def _with_duration(sample: Sample) -> Sample:
    result = dict(sample)
    for role in (Role.SOURCE, Role.TARGET):
        audio = cast(AudioItem, sample[role, Modality.AUDIO])
        waveform, sample_rate = audio.views[AudioView.WAVEFORM]
        duration = float(waveform.shape[-1]) / float(sample_rate)
        result[role, Modality.AUDIO] = AudioItem(
            views=audio.views,
            meta={**audio.meta, AudioMeta.DURATION: duration},
        )
    return result


def _audio_only(sample: Sample, output: AudioView) -> Sample:
    return {
        (role, Modality.AUDIO): AudioItem(
            views={
                output: cast(AudioItem, sample[role, Modality.AUDIO]).views[
                    AudioView.WAVEFORM
                ]
            },
            meta=cast(AudioItem, sample[role, Modality.AUDIO]).meta,
        )
        for role in (Role.SOURCE, Role.TARGET)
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


if __name__ == "__main__":
    raise SystemExit(main())
def config_from_args(args: argparse.Namespace) -> Config:
    export = datasets_home() / "text_to_speech" / "moss_tts_us_export"
    return Config(
        input_dir=(args.input_dir or export).expanduser().resolve(),
        audio_root=(args.audio_root or export).expanduser().resolve(),
        legacy_audio_root=(
            args.legacy_audio_root
            or dynamic_home() / "train" / "text_to_speech" / "moss_tts_us_export"
        ).expanduser().resolve(),
        native_root=(
            None if args.native_root is None else args.native_root.expanduser().resolve()
        ),
        output_root=(
            args.output_root
            or Path(
                os.environ.get(
                    "WMT19_MOSS_MIGRATE_OUTPUT_ROOT",
                    str(datasets_home() / "wmt19_clean" / "moss_tts"),
                )
            )
        ).expanduser().resolve(),
        split=args.split,
        max_shard_samples=args.max_shard_samples,
        batch_size=args.batch_size,
        commit_samples=args.commit_samples,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        write_workers=args.write_workers,
        write_prefetch=args.write_prefetch,
        duplicate_policy=args.duplicate_policy,
        rebuild_index=args.rebuild_index,
        dry_run=args.dry_run,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--audio-root", type=Path)
    parser.add_argument("--legacy-audio-root", type=Path)
    parser.add_argument(
        "--native-root",
        type=Path,
        help="Prepared wmt19_clean root; defaults to the location-owned loader root.",
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-shard-samples", type=_positive_int, default=100_000)
    parser.add_argument("--batch-size", type=_positive_int, default=256)
    parser.add_argument("--commit-samples", type=_positive_int, default=4096)
    parser.add_argument(
        "--num-workers",
        type=_non_negative_int,
        default=16,
        help="Parallel CPU reader workers for WAV decode; default: 16.",
    )
    parser.add_argument(
        "--prefetch-factor",
        type=_positive_int,
        default=4,
        help="Batches prefetched per reader worker; default: 4.",
    )
    parser.add_argument(
        "--write-workers",
        type=_non_negative_int,
        default=4,
        help="Parallel fragment writers; default: 4.",
    )
    parser.add_argument(
        "--write-prefetch",
        type=_positive_int,
        default=8,
        help="Completed fragments queued per writer; default: 8.",
    )
    parser.add_argument(
        "--duplicate-policy",
        choices=("error", "newest-audio"),
        default="newest-audio",
        help="Resolve same-text duplicate native IDs by audio mtime or fail.",
    )
    parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Discard the resumable CSV index cache and scan the export again.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def _legacy_positions(
    legacy: AnyDataset,
    *,
    audio_root: Path,
    legacy_audio_root: Path,
    duplicate_policy: str,
    split: str,
    cache_path: Path,
    rebuild: bool,
) -> tuple[dict[int, int], int]:
    """Read or resume the historical ID index in a stable SQLite cache."""

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if rebuild:
        cache_path.unlink(missing_ok=True)
    positions: dict[int, int] = {}
    rows = legacy.dataset
    legacy_count = len(legacy)
    config = {
        "version": _INDEX_CACHE_VERSION,
        "split": split,
        "input_dir": str(legacy.spec.path),
        "audio_root": str(audio_root),
        "legacy_audio_root": str(legacy_audio_root),
        "duplicate_policy": duplicate_policy,
        "legacy_count": legacy_count,
    }
    with sqlite3.connect(cache_path) as connection:
        _prepare_index_cache(connection, config)
        stored_config = _index_cache_value(connection, "config")
        if stored_config != json.dumps(config, sort_keys=True):
            raise ValueError(
                "historical export index cache configuration differs from the current "
                f"input; rerun with --rebuild-index: {cache_path}"
            )
        positions = {
            int(source_index): int(legacy_position)
            for source_index, legacy_position in connection.execute(
                "SELECT source_index, legacy_position FROM positions"
            )
        }
        scanned_rows = int(_index_cache_value(connection, "scanned_rows") or "0")
        duplicate_rows = int(_index_cache_value(connection, "duplicate_rows") or "0")
        complete = _index_cache_value(connection, "complete") == "1"
        if complete:
            print(
                json.dumps(
                    {
                        "loaded_export_index_cache": str(cache_path),
                        "indexed_export_samples": scanned_rows,
                        "duplicate_export_rows": duplicate_rows,
                    }
                ),
                flush=True,
            )
            return positions, duplicate_rows
        if scanned_rows > legacy_count:
            raise ValueError(
                "historical export index cache is ahead of the current export; "
                f"rerun with --rebuild-index: {cache_path}"
            )
        if scanned_rows:
            print(
                json.dumps(
                    {
                        "resuming_export_index_cache": str(cache_path),
                        "indexed_export_samples": scanned_rows,
                    }
                ),
                flush=True,
            )
        pending: list[tuple[int, int]] = []
        for legacy_position in range(scanned_rows, legacy_count):
            row = rows[legacy_position]
            source_index = _source_index(row["source/id"], split=split, role="source")
            target_index = _source_index(row["target/id"], split=split, role="target")
            if source_index != target_index:
                raise ValueError(
                    "historical source/target IDs disagree at export position "
                    f"{legacy_position}: {source_index} != {target_index}."
                )
            previous = positions.get(source_index)
            if previous is not None:
                previous_row = rows[previous]
                differing_fields = tuple(
                    key
                    for key in row
                    if row[key] != previous_row.get(key)
                )
                stable_fields = {
                    "source/id",
                    "source/lang",
                    "source/text",
                    "target/id",
                    "target/lang",
                    "target/text",
                }
                if any(field in stable_fields for field in differing_fields):
                    raise ValueError(
                        "duplicate prepared WMT19-clean source index: "
                        f"{source_index}; export positions {previous} and "
                        f"{legacy_position} differ in fields {differing_fields}."
                    )
                if duplicate_policy == "error":
                    raise ValueError(
                        "duplicate prepared WMT19-clean source index: "
                        f"{source_index}; export positions {previous} and "
                        f"{legacy_position} differ in fields {differing_fields}."
                    )
                selected, mtimes = _newest_duplicate_position(
                    previous,
                    legacy_position,
                    rows,
                    audio_root=audio_root,
                    legacy_audio_root=legacy_audio_root,
                )
                positions[source_index] = selected
                pending.append((source_index, selected))
                print(
                    json.dumps(
                        {
                            "duplicate_export_resolution": "newest_audio",
                            "native_index": source_index,
                            "export_positions": [previous, legacy_position],
                            "selected_export_position": selected,
                            "audio_mtimes_ns": mtimes,
                        }
                    ),
                    flush=True,
                )
                duplicate_rows += 1
                if duplicate_rows <= 10 or duplicate_rows % 100_000 == 0:
                    print(
                        json.dumps(
                            {
                                "duplicate_export_rows": duplicate_rows,
                                "native_index": source_index,
                                "export_position": legacy_position,
                            }
                        ),
                        flush=True,
                    )
            else:
                positions[source_index] = legacy_position
                pending.append((source_index, legacy_position))
            scanned_position = legacy_position + 1
            if scanned_position % _INDEX_COMMIT_ROWS == 0:
                _commit_index_cache(
                    connection,
                    pending,
                    scanned_rows=scanned_position,
                    duplicate_rows=duplicate_rows,
                    complete=False,
                )
                pending.clear()
                print(json.dumps({"indexed_export_samples": scanned_position}), flush=True)
        _commit_index_cache(
            connection,
            pending,
            scanned_rows=legacy_count,
            duplicate_rows=duplicate_rows,
            complete=True,
        )
    return positions, duplicate_rows


def _prepare_index_cache(connection: sqlite3.Connection, config: Mapping[str, object]) -> None:
    connection.execute(
        "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    connection.execute(
        "CREATE TABLE IF NOT EXISTS positions ("
        "source_index INTEGER PRIMARY KEY, legacy_position INTEGER NOT NULL)"
    )
    if _index_cache_value(connection, "config") is None:
        _set_index_cache_value(
            connection,
            "config",
            json.dumps(config, sort_keys=True),
        )
        _set_index_cache_value(connection, "scanned_rows", "0")
        _set_index_cache_value(connection, "duplicate_rows", "0")
        _set_index_cache_value(connection, "complete", "0")
        connection.commit()


def _index_cache_value(connection: sqlite3.Connection, key: str) -> str | None:
    row = connection.execute(
        "SELECT value FROM metadata WHERE key = ?",
        (key,),
    ).fetchone()
    return None if row is None else str(row[0])


def _set_index_cache_value(connection: sqlite3.Connection, key: str, value: str) -> None:
    connection.execute(
        "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
        (key, value),
    )


def _commit_index_cache(
    connection: sqlite3.Connection,
    pending: Sequence[tuple[int, int]],
    *,
    scanned_rows: int,
    duplicate_rows: int,
    complete: bool,
) -> None:
    connection.executemany(
        "INSERT OR REPLACE INTO positions(source_index, legacy_position) VALUES (?, ?)",
        pending,
    )
    _set_index_cache_value(connection, "scanned_rows", str(scanned_rows))
    _set_index_cache_value(connection, "duplicate_rows", str(duplicate_rows))
    _set_index_cache_value(connection, "complete", "1" if complete else "0")
    connection.commit()


def _newest_duplicate_position(
    previous: int,
    current: int,
    rows: Sequence[Mapping[str, str]],
    *,
    audio_root: Path,
    legacy_audio_root: Path,
) -> tuple[int, tuple[int, int]]:
    candidates = (previous, current)
    mtimes = (
        min(
            _audio_mtime_ns(
                rows[previous],
                audio_root=audio_root,
                legacy_audio_root=legacy_audio_root,
            )
        ),
        min(
            _audio_mtime_ns(
                rows[current],
                audio_root=audio_root,
                legacy_audio_root=legacy_audio_root,
            )
        ),
    )
    selected = max(
        candidates,
        key=lambda position: (
            mtimes[candidates.index(position)],
            position,
        ),
    )
    return selected, mtimes


def _audio_mtime_ns(
    row: Mapping[str, str],
    *,
    audio_root: Path,
    legacy_audio_root: Path,
) -> tuple[int, int]:
    mtimes = []
    for role in ("source", "target"):
        value = row[f"{role}/audio"]
        path = _resolve_audio_path(
            value,
            audio_root=audio_root,
            legacy_audio_root=legacy_audio_root,
        )
        try:
            mtimes.append(path.stat().st_mtime_ns)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                "cannot resolve duplicate audio mtime; missing WAV: " f"{path}"
            ) from exc
    return mtimes[0], mtimes[1]


def _resolve_audio_path(
    value: str,
    *,
    audio_root: Path,
    legacy_audio_root: Path,
) -> Path:
    if value.startswith(f"{legacy_audio_root}/"):
        return audio_root / value.removeprefix(f"{legacy_audio_root}/")
    if value.startswith(f"{audio_root}/"):
        return Path(value)
    raise ValueError(
        "duplicate audio path does not belong to configured export roots: "
        f"{value}"
    )
