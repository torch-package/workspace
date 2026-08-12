"""Transactionally add TextMeta.LANG to a Qwen speaker-grid store."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from anydataset import AnyDataset
from anydataset.store import ItemMetadataPatch, patch_item_metadata
from anydataset.types import (
    Lang,
    Modality,
    Role,
    TextItem,
    TextMeta,
    TextView,
    remap_lang,
)

from zhuyin.datasets.wmt19._qwen_tts_resource import (
    load_speaker_grid_manifest,
    speaker_grid_manifest_path,
)


@dataclass(frozen=True)
class Config:
    store: Path
    text_role: Role = Role.DEFAULT
    source_lang: Lang = Lang.ZH
    target_lang: Lang = Lang.EN
    overwrite: bool = False
    dry_run: bool = False
    log_every: int = 10_000


@dataclass(frozen=True)
class ManifestCell:
    source_index: int
    role: Role
    speaker_id: str
    sample_id: str | None


def main(argv: Sequence[str] | None = None) -> None:
    config = config_from_args(parse_args(argv))
    print(json.dumps(migrate(config), indent=2, sort_keys=True))


def migrate(config: Config) -> dict[str, object]:
    store = config.store.expanduser().resolve()
    _validate_config(config, store)
    cells = _manifest_cells(store)
    audit = _audit(store, config=config, cells=cells)
    summary: dict[str, object] = {
        "store": str(store),
        "manifest": str(speaker_grid_manifest_path(store)),
        "text_ref": [config.text_role.value, Modality.TEXT.value],
        "source_lang": config.source_lang.value,
        "target_lang": config.target_lang.value,
        "pending_text_items": audit["pending"],
        "updated_text_items": 0,
        "skipped_text_items": audit["skipped"],
        "mismatched_text_items": audit["mismatched"],
        "dry_run": config.dry_run,
    }
    if audit["mismatched"] and not config.overwrite:
        raise ValueError(
            "Qwen TTS speaker-grid text language metadata has mismatches; "
            "rerun with --overwrite to replace existing lang values."
        )
    if config.dry_run or audit["pending"] == 0:
        return summary

    result = patch_item_metadata(
        store,
        _patches(store, config=config, cells=cells),
        on_mismatch="overwrite" if config.overwrite else "error",
    )
    summary.update(result.to_dict())
    summary["updated_text_items"] = result.updated
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument(
        "--text-role",
        choices=tuple(role.value for role in Role),
        default=Role.DEFAULT.value,
    )
    parser.add_argument("--source-lang", type=_lang, default=Lang.ZH)
    parser.add_argument("--target-lang", type=_lang, default=Lang.EN)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log-every", type=_positive_int, default=10_000)
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> Config:
    return Config(
        store=args.store,
        text_role=Role(args.text_role),
        source_lang=args.source_lang,
        target_lang=args.target_lang,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        log_every=args.log_every,
    )


def _patches(
    store: Path,
    *,
    config: Config,
    cells: Sequence[ManifestCell],
) -> Iterator[ItemMetadataPatch]:
    text_ref = (config.text_role, Modality.TEXT)
    dataset = AnyDataset.from_store(
        store,
        views=((config.text_role, Modality.TEXT, TextView.SPEAKERS),),
    )
    try:
        _validate_shape(dataset, cells)
        for index, cell in enumerate(cells):
            _cell_text(dataset, index, cell, text_ref)
            yield ItemMetadataPatch(
                sample_id=dataset.sample_id(index),
                sample_index=index,
                ref=text_ref,
                values={TextMeta.LANG.value: _expected_lang(cell.role, config).value},
            )
    finally:
        _close(dataset)


def _audit(
    store: Path,
    *,
    config: Config,
    cells: Sequence[ManifestCell],
) -> dict[str, int]:
    text_ref = (config.text_role, Modality.TEXT)
    dataset = AnyDataset.from_store(
        store,
        views=((config.text_role, Modality.TEXT, TextView.SPEAKERS),),
    )
    stats = {"pending": 0, "skipped": 0, "mismatched": 0}
    try:
        _validate_shape(dataset, cells)
        for index, cell in enumerate(cells):
            item = _cell_text(dataset, index, cell, text_ref)
            expected = _expected_lang(cell.role, config)
            current = item.meta.get(TextMeta.LANG)
            if current is None:
                stats["pending"] += 1
            elif _same_lang(current, expected):
                if config.overwrite:
                    stats["pending"] += 1
                else:
                    stats["skipped"] += 1
            else:
                stats["mismatched"] += 1
                if config.overwrite:
                    stats["pending"] += 1
        return stats
    finally:
        _close(dataset)


def _validate_shape(dataset: AnyDataset, cells: Sequence[ManifestCell]) -> None:
    if len(dataset) != len(cells):
        raise ValueError(
            f"speaker-grid manifest has {len(cells)} cells but store has {len(dataset)} samples."
        )
    sample_ids = tuple(dataset.sample_id(index) for index in range(len(dataset)))
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("speaker-grid store sample_id values must be unique.")


def _manifest_cells(store: Path) -> tuple[ManifestCell, ...]:
    speaker_ids, rows = load_speaker_grid_manifest(store)
    return tuple(
        ManifestCell(
            source_index=row.source_index,
            role=row.role,
            speaker_id=speaker_id,
            sample_id=row.sample_id,
        )
        for row in rows
        for speaker_id in speaker_ids
    )


def _cell_text(
    dataset: AnyDataset,
    index: int,
    cell: ManifestCell,
    text_ref: tuple[Role, Modality],
) -> TextItem:
    sample_id = dataset.sample_id(index)
    item = dataset[index].get(text_ref)
    if not isinstance(item, TextItem):
        raise ValueError(f"Sample {sample_id!r} is missing text item {text_ref!r}.")
    source_index = item.meta.get(TextMeta.SOURCE_INDEX)
    if source_index != cell.source_index:
        raise ValueError(
            f"speaker-grid store sample {sample_id!r} has source index "
            f"{source_index!r}; expected {cell.source_index}."
        )
    speaker_id = item.views.get(TextView.SPEAKERS)
    if speaker_id != cell.speaker_id:
        raise ValueError(
            f"speaker-grid store sample {sample_id!r} has speaker {speaker_id!r}; "
            f"expected {cell.speaker_id!r}."
        )
    if cell.sample_id is not None:
        expected_sample_id = f"{cell.sample_id}:{cell.role.value}:{cell.speaker_id}"
        if sample_id != expected_sample_id:
            raise ValueError(
                f"speaker-grid store sample id {sample_id!r} does not match manifest "
                f"identity {expected_sample_id!r}."
            )
    return item


def _expected_lang(role: Role, config: Config) -> Lang:
    if role is Role.SOURCE:
        return config.source_lang
    if role is Role.TARGET:
        return config.target_lang
    raise ValueError(f"Cannot infer text language for speaker-grid role {role.value!r}.")


def _same_lang(value: object, expected: Lang) -> bool:
    if not isinstance(value, (Lang, str)):
        return False
    try:
        return remap_lang(value) is expected
    except (TypeError, ValueError):
        return False


def _validate_config(config: Config, store: Path) -> None:
    if not store.is_dir():
        raise FileNotFoundError(store)
    _positive_int(config.log_every, name="log_every")


def _close(dataset: AnyDataset) -> None:
    close = getattr(dataset.dataset, "close", None)
    if callable(close):
        close()


def _lang(value: object) -> Lang:
    if not isinstance(value, (Lang, str)):
        raise argparse.ArgumentTypeError("language label must be a Lang or string.")
    try:
        return remap_lang(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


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
