"""Add TextMeta.LANG to existing Qwen TTS speaker-grid store manifests.

The migration uses speaker_grid_manifest.jsonl to recover each flat cell's
source/target role and rewrites only the samples manifest. Payload shards are
not decoded or rewritten.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from anydataset.store.manifest.io import read_samples_manifest, write_samples_manifest
from anydataset.store.manifest.schema import SampleManifestEntry
from anydataset.store.paths import samples_parquet_path
from anydataset.store.reader import read_store_dataset
from anydataset.types import Lang, Modality, Role, TextMeta, remap_lang

from zhuyin.datasets._qwen_tts_grid import (
    SPEAKER_GRID_MANIFEST_NAME,
    load_speaker_grid_manifest,
)


@dataclass(frozen=True)
class Config:
    store: Path
    text_role: Role = Role.DEFAULT
    source_lang: Lang = Lang.ZH
    target_lang: Lang = Lang.EN
    overwrite: bool = False
    backup: Path | None = None
    dry_run: bool = False
    log_every: int = 10_000


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = config_from_args(args)
    summary = migrate(config)
    print(json.dumps(summary, indent=2, sort_keys=True))


def migrate(config: Config) -> dict[str, object]:
    store = config.store.expanduser().resolve()
    _validate_config(config, store)
    roles = _flat_roles(store)
    stats = _scan(store, config=config, roles=roles)
    summary: dict[str, object] = {
        "store": str(store),
        "manifest": str(store / SPEAKER_GRID_MANIFEST_NAME),
        "text_ref": [config.text_role.value, Modality.TEXT.value],
        "source_lang": config.source_lang.value,
        "target_lang": config.target_lang.value,
        "pending_text_items": stats["pending"],
        "updated_text_items": 0,
        "skipped_text_items": stats["skipped"],
        "mismatched_text_items": stats["mismatched"],
        "dry_run": config.dry_run,
        "backup": None,
    }
    if stats["mismatched"] and not config.overwrite:
        raise ValueError(
            "Qwen TTS speaker-grid text language metadata has mismatches; "
            "rerun with --overwrite to replace existing lang values."
        )
    if stats["pending"] == 0 or config.dry_run:
        return summary

    backup = config.backup
    if backup is not None:
        backup = backup.expanduser().resolve()
        if backup.exists():
            raise FileExistsError(backup)
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(samples_parquet_path(store), backup)
        summary["backup"] = str(backup)

    write_stats = {"updated": 0}
    write_samples_manifest(
        store,
        _entries(store, config=config, roles=roles, stats=write_stats),
    )
    read_store_dataset(store, views=())
    summary["updated_text_items"] = write_stats["updated"]
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument(
        "--text-role",
        choices=tuple(role.value for role in Role),
        default=Role.DEFAULT.value,
        help="text item role to patch in each flat speaker-grid sample",
    )
    parser.add_argument("--source-lang", type=_lang, default=Lang.ZH)
    parser.add_argument("--target-lang", type=_lang, default=Lang.EN)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing language metadata instead of only filling gaps",
    )
    parser.add_argument("--backup", type=Path, help="manifest backup path")
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="rewrite the manifest without retaining a backup",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log-every", type=_positive_int, default=10_000)
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> Config:
    if args.no_backup and args.backup is not None:
        raise ValueError("--backup and --no-backup cannot be used together.")
    backup = None
    if not args.no_backup:
        backup = args.backup or _default_backup(args.store)
    return Config(
        store=args.store,
        text_role=Role(args.text_role),
        source_lang=args.source_lang,
        target_lang=args.target_lang,
        overwrite=args.overwrite,
        backup=backup,
        dry_run=args.dry_run,
        log_every=args.log_every,
    )


def _scan(
    store: Path,
    *,
    config: Config,
    roles: Sequence[Role],
) -> dict[str, int]:
    stats = {"pending": 0, "skipped": 0, "mismatched": 0}
    lang_key = TextMeta.LANG.value
    text_ref = (config.text_role, Modality.TEXT)
    for entry in read_samples_manifest(store):
        expected = _expected_lang(entry.sample_index, roles=roles, config=config)
        item = entry.item(text_ref)
        if item is None:
            raise ValueError(
                f"Sample {entry.sample_index} is missing text item {text_ref!r}."
            )
        current = item[1].get(lang_key)
        if current is None:
            stats["pending"] += 1
            continue
        if _same_lang(current, expected):
            if config.overwrite:
                stats["pending"] += 1
            else:
                stats["skipped"] += 1
            continue
        stats["mismatched"] += 1
        if config.overwrite:
            stats["pending"] += 1
    return stats


def _entries(
    store: Path,
    *,
    config: Config,
    roles: Sequence[Role],
    stats: dict[str, int],
) -> Iterator[SampleManifestEntry]:
    lang_key = TextMeta.LANG.value
    text_ref = (config.text_role, Modality.TEXT)
    for position, entry in enumerate(read_samples_manifest(store)):
        expected = _expected_lang(entry.sample_index, roles=roles, config=config)
        items = []
        found = False
        for ref, meta in entry.items:
            values = dict(meta)
            if ref == text_ref:
                found = True
                current = values.get(lang_key)
                if current is None or config.overwrite:
                    values[lang_key] = expected.value
                    stats["updated"] += 1
                elif not _same_lang(current, expected):
                    raise ValueError(
                        f"Sample {entry.sample_index} text lang {current!r} "
                        f"does not match expected {expected.value!r}."
                    )
            items.append((ref, values))
        if not found:
            raise ValueError(
                f"Sample {entry.sample_index} is missing text item {text_ref!r}."
            )
        if config.log_every and (position + 1) % config.log_every == 0:
            print(
                f"processed {position + 1} samples; updated {stats['updated']} text items",
                file=sys.stderr,
            )
        yield SampleManifestEntry(
            sample_id=entry.sample_id,
            sample_index=entry.sample_index,
            items=tuple(items),
        )


def _flat_roles(store: Path) -> tuple[Role, ...]:
    speaker_ids, rows = load_speaker_grid_manifest(store)
    return tuple(row.role for row in rows for _speaker_id in speaker_ids)


def _expected_lang(
    sample_index: int,
    *,
    roles: Sequence[Role],
    config: Config,
) -> Lang:
    if sample_index < 0 or sample_index >= len(roles):
        raise ValueError(
            f"Sample index {sample_index} is outside speaker-grid manifest size {len(roles)}."
        )
    role = roles[sample_index]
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


def _default_backup(store: Path) -> Path:
    return store / "samples.before-text-lang.parquet"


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
