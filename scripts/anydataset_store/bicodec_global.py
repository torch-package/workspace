"""Rewrite a legacy BiCodec store from ``semantic/acoustic`` to ``semantic/global``.

The migration always writes a new store directory. It preserves the dataset id,
split, sample order, item metadata and non-BiCodec views, while deliberately not
copying snapshot-bound selection artifacts. Existing loaders do not translate
the legacy field at runtime.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from anydataset import AnyDataset
from anydataset.dataset import MapStyleABC
from anydataset.store import DatasetWriter, inspect_store
from anydataset.types import AudioItem, AudioView, Modality, Role, Sample, View
from torch import Tensor

from zhuyin._audio_tokenizer_bindings import audio_tokenizer_binding
from zhuyin.datasets.wmt19._qwen_tts_resource import (
    SPEAKER_GRID_MANIFEST_NAME,
    SPEAKER_GRID_SUMMARY_MANIFEST_NAME,
    load_speaker_grid_manifest,
)

_LEGACY_FIELDS = frozenset({"semantic", "acoustic"})
_CURRENT_FIELDS = frozenset({"semantic", "global"})
_STORE_ROOT_FILES = frozenset(
    {
        ".metadata-patch.lock",
        ".ready",
        "dataset.json",
        "payload-groups.json",
        "samples.parquet",
    }
)


@dataclass(frozen=True)
class Config:
    input_dir: Path
    output_dir: Path
    max_shard_samples: int = 100_000


def main(argv: Sequence[str] | None = None) -> None:
    config = config_from_args(parse_args(argv))
    print(json.dumps(migrate(config), indent=2, sort_keys=True))


def migrate(config: Config) -> dict[str, object]:
    input_dir = config.input_dir.expanduser().resolve()
    output_dir = config.output_dir.expanduser().resolve()
    _validate_config(config, input_dir=input_dir, output_dir=output_dir)

    source_info = inspect_store(input_dir)
    views = source_info.views
    bicodec_views = tuple(view for view in views if view[2] is AudioView.BICODEC)
    if not bicodec_views:
        raise ValueError(f"Store {input_dir} has no AudioView.BICODEC view.")

    stats = {"bicodec_items": 0}
    with _store(input_dir) as dataset:
        if source_info.sample_count < 1:
            raise ValueError("BiCodec store migration requires at least one sample.")
        sidecars = _speaker_grid_sidecars(
            input_dir,
            sample_count=source_info.sample_count,
        )
        dropped_sidecars = _validate_sidecar_policy(
            input_dir,
            views=views,
            copied=sidecars,
        )
        provenance = _migration_provenance(
            source_info.provenance,
        )

        output_dir.parent.mkdir(parents=True, exist_ok=True)
        prefix = f".{output_dir.name}.bicodec-global-"
        with TemporaryDirectory(prefix=prefix, dir=str(output_dir.parent)) as temporary:
            staged = Path(temporary) / "store"
            mapped = _BiCodecGlobalDataset(dataset, stats)
            DatasetWriter(
                staged,
                dataset_id=source_info.dataset_id,
                split=source_info.split,
                views=views,
                max_shard_samples=config.max_shard_samples,
                provenance=provenance,
            ).write(mapped)
            _write_sidecars(staged, sidecars)
            _validate_staged_store(
                staged,
                source=dataset,
                dataset_id=source_info.dataset_id,
                split=source_info.split,
                sample_count=source_info.sample_count,
                views=views,
                provenance=provenance,
                has_grid_manifest=SPEAKER_GRID_MANIFEST_NAME in sidecars,
            )
            if output_dir.exists():
                raise FileExistsError(output_dir)
            staged.rename(output_dir)

    return {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "dataset_id": source_info.dataset_id,
        "split": source_info.split,
        "sample_count": source_info.sample_count,
        "bicodec_views": [
            [role.value, modality.value, view.value] for role, modality, view in bicodec_views
        ],
        "bicodec_items": stats["bicodec_items"],
        "copied_sidecars": sorted(sidecars),
        "dropped_sidecars": sorted(dropped_sidecars),
        "copied_selections": False,
        "provenance": provenance,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--max-shard-samples", type=_positive_int, default=100_000)
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> Config:
    return Config(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        max_shard_samples=args.max_shard_samples,
    )


@dataclass(frozen=True)
class _BiCodecGlobalDataset(MapStyleABC):
    source: AnyDataset
    stats: dict[str, int]

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int) -> Sample:
        return _sample(self.source[index], sample_index=index, stats=self.stats)

    def sample_id(self, index: int) -> str:
        return self.source.sample_id(index)

    def universe_id(self) -> str | None:
        return self.source.universe_id()


def _sample(
    sample: Sample,
    *,
    sample_index: int,
    stats: dict[str, int],
) -> Sample:
    output = dict(sample)
    for ref, item in sample.items():
        if ref[1] is not Modality.AUDIO:
            continue
        if not isinstance(item, AudioItem):
            raise TypeError(f"Sample {sample_index} item {ref!r} must be an AudioItem.")
        if AudioView.BICODEC not in item.views:
            continue
        views = dict(item.views)
        views[AudioView.BICODEC] = _bicodec_value(
            views[AudioView.BICODEC],
            sample_index=sample_index,
            ref=ref,
        )
        output[ref] = AudioItem(views=views, meta=item.meta)
        stats["bicodec_items"] += 1
    return output


def _bicodec_value(
    value: object,
    *,
    sample_index: int,
    ref: tuple[object, object],
) -> dict[str, Tensor]:
    context = f"Sample {sample_index} item {ref!r} AudioView.BICODEC"
    if not isinstance(value, Mapping):
        raise TypeError(f"{context} must be a structured mapping.")
    fields = frozenset(value)
    if fields == _CURRENT_FIELDS:
        raise ValueError(f"{context} already uses the semantic/global schema.")
    if "acoustic" in fields and "global" in fields:
        raise ValueError(f"{context} mixes legacy 'acoustic' and current 'global' fields.")
    if fields != _LEGACY_FIELDS:
        raise ValueError(f"{context} must contain exactly legacy fields 'semantic' and 'acoustic'.")
    semantic = _units(value["semantic"], name="semantic", context=context)
    global_codes = _units(value["acoustic"], name="acoustic", context=context)
    return {"semantic": semantic, "global": global_codes}


def _units(value: object, *, name: str, context: str) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{context} {name} units must be a Tensor.")
    if value.ndim != 2 or value.shape[0] < 1 or value.shape[1] < 1:
        raise ValueError(f"{context} {name} units must have shape [unit, codebook].")
    if value.dtype == torch.bool or value.is_floating_point() or value.is_complex():
        raise TypeError(f"{context} {name} units must contain integer ids.")
    if bool((value < 0).any()):
        raise ValueError(f"{context} {name} units must not contain negative ids.")
    return value.detach().cpu().contiguous()


def _speaker_grid_sidecars(root: Path, *, sample_count: int) -> dict[str, bytes]:
    manifest = root / SPEAKER_GRID_MANIFEST_NAME
    summary = root / SPEAKER_GRID_SUMMARY_MANIFEST_NAME
    if not manifest.exists():
        if summary.exists():
            raise ValueError(
                f"Qwen speaker-grid summary exists without {SPEAKER_GRID_MANIFEST_NAME}: {summary}."
            )
        return {}
    if not manifest.is_file():
        raise ValueError(f"Qwen speaker-grid manifest must be a file: {manifest}.")

    speaker_ids, rows = load_speaker_grid_manifest(root)
    if len(speaker_ids) * len(rows) != sample_count:
        raise ValueError(
            "Qwen speaker-grid manifest cell count does not match the store sample count."
        )
    output = {SPEAKER_GRID_MANIFEST_NAME: manifest.read_bytes()}
    if summary.exists():
        if not summary.is_file():
            raise ValueError(f"Qwen speaker-grid summary must be a file: {summary}.")
        payload = summary.read_bytes()
        try:
            json.loads(payload)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid Qwen speaker-grid summary JSON: {summary}.") from exc
        output[SPEAKER_GRID_SUMMARY_MANIFEST_NAME] = payload
    return output


def _validate_sidecar_policy(
    root: Path,
    *,
    views: tuple[tuple[Role, Modality, View], ...],
    copied: Mapping[str, bytes],
) -> tuple[str, ...]:
    allowed = set(_STORE_ROOT_FILES)
    allowed.update(role.value for role, _modality, _view in views)
    allowed.update(copied)
    dropped: list[str] = []
    for entry in root.iterdir():
        if entry.name in allowed:
            continue
        if entry.name == ".selections":
            dropped.append(entry.name)
            continue
        raise ValueError(f"BiCodec migration found unknown sidecar: {entry}.")
    return tuple(dropped)


def _write_sidecars(root: Path, sidecars: Mapping[str, bytes]) -> None:
    for name, payload in sidecars.items():
        (root / name).write_bytes(payload)
    if SPEAKER_GRID_MANIFEST_NAME in sidecars:
        load_speaker_grid_manifest(root)


def _migration_provenance(
    source: Mapping[str, str],
) -> dict[str, str]:
    missing = [name for name in ("input_id", "provider_id", "output_id") if not source.get(name)]
    if missing:
        raise ValueError(
            "BiCodec migration requires complete source provenance; missing "
            f"{', '.join(missing)}."
        )
    provider_id = audio_tokenizer_binding("bicodec").provider_id
    if source["provider_id"] != provider_id:
        raise ValueError(
            "BiCodec migration cannot prove the source provider is the pinned "
            "canonical BiCodec backend."
        )
    return {**source, "provider_id": provider_id}


def _validate_staged_store(
    root: Path,
    *,
    source: AnyDataset,
    dataset_id: str,
    split: str | None,
    sample_count: int,
    views: tuple[tuple[Role, Modality, View], ...],
    provenance: Mapping[str, str],
    has_grid_manifest: bool,
) -> None:
    info = inspect_store(root)
    if info.dataset_id != dataset_id:
        raise ValueError("Migrated store dataset_id does not match the input store.")
    if info.split != split:
        raise ValueError("Migrated store split does not match the input store.")
    if info.sample_count != sample_count:
        raise ValueError("Migrated store sample count does not match the input store.")
    if dict(info.provenance) != dict(provenance):
        raise ValueError("Migrated store provenance does not match the migration contract.")
    with _store(root, views=()) as dataset:
        for index in range(sample_count):
            if dataset.sample_id(index) != source.sample_id(index):
                raise ValueError(
                    f"Migrated store sample_id changed at index {index}."
                )
    if info.views != views:
        raise ValueError("Migrated store views do not match the input store.")
    if has_grid_manifest:
        speaker_ids, rows = load_speaker_grid_manifest(root)
        if len(speaker_ids) * len(rows) != sample_count:
            raise ValueError("Migrated Qwen speaker-grid manifest does not match the sample count.")


def _validate_config(config: Config, *, input_dir: Path, output_dir: Path) -> None:
    if not input_dir.is_dir():
        raise FileNotFoundError(input_dir)
    if input_dir == output_dir:
        raise ValueError("BiCodec migration input_dir and output_dir must differ.")
    if input_dir in output_dir.parents or output_dir in input_dir.parents:
        raise ValueError("BiCodec migration input_dir and output_dir must not be nested.")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    _positive_int(config.max_shard_samples)


def _store(
    root: Path,
    *,
    views: tuple[tuple[Role, Modality, View], ...] | None = None,
) -> AnyDataset:
    return AnyDataset.from_store(root, views=views)


def _positive_int(value: object) -> int:
    if isinstance(value, str):
        try:
            value = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("value must be an integer.") from exc
    if isinstance(value, bool) or not isinstance(value, int):
        raise argparse.ArgumentTypeError("value must be an integer.")
    if value <= 0:
        raise argparse.ArgumentTypeError("value must be positive.")
    return value


if __name__ == "__main__":
    main()
