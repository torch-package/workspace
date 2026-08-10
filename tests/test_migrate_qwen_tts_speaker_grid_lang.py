from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from anydataset.store import DatasetWriter
from anydataset.store.reader import read_store_dataset
from anydataset.types import Lang, Modality, Role, TextItem, TextMeta, TextView

from scripts.wmt19.qwen_tts import migrate_speaker_grid_lang as migration
from zhuyin.datasets.wmt19.qwen_tts import speaker_grid_manifest_path


@pytest.fixture(autouse=True)
def _anydataset_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset-home"))


def test_migration_adds_lang_without_rewriting_payload(tmp_path: Path) -> None:
    store = tmp_path / "grid"
    entries = (
        (0, Role.SOURCE, "Vivian"),
        (0, Role.SOURCE, "Ryan"),
        (0, Role.TARGET, "Vivian"),
        (0, Role.TARGET, "Ryan"),
    )
    DatasetWriter(store, dataset_id="grid").write(
        [
            _sample(text, source_index=source_index, speaker_id=speaker_id)
            for text, (source_index, _role, speaker_id) in zip(
                ("你好", "你好", "hello", "hello"),
                entries,
                strict=True,
            )
        ]
    )
    _write_manifest(store, entries)
    payload = next((store / "default" / "text" / "text" / "shards").iterdir())
    before = payload.read_bytes()

    summary = migration.migrate(
        migration.Config(store=store, backup=store / "backup.parquet")
    )

    dataset = read_store_dataset(store)
    first = cast(TextItem, dataset[0][Role.DEFAULT, Modality.TEXT])
    third = cast(TextItem, dataset[2][Role.DEFAULT, Modality.TEXT])
    assert first.meta[TextMeta.LANG] is Lang.ZH
    assert third.meta[TextMeta.LANG] is Lang.EN
    assert payload.read_bytes() == before
    assert summary["pending_text_items"] == 4
    assert summary["updated_text_items"] == 4
    assert (store / "backup.parquet").is_file()


def test_dry_run_reports_pending_without_rewriting_manifest(tmp_path: Path) -> None:
    store = tmp_path / "grid"
    entries = (
        (0, Role.SOURCE, "Vivian"),
        (0, Role.TARGET, "Vivian"),
    )
    DatasetWriter(store, dataset_id="grid").write(
        [
            _sample("你好", source_index=0, speaker_id="Vivian"),
            _sample("hello", source_index=0, speaker_id="Vivian"),
        ]
    )
    _write_manifest(store, entries)

    summary = migration.migrate(
        migration.Config(
            store=store,
            dry_run=True,
            backup=store / "backup.parquet",
        )
    )

    text = cast(
        TextItem,
        read_store_dataset(store)[0][Role.DEFAULT, Modality.TEXT],
    )
    assert TextMeta.LANG not in text.meta
    assert summary["pending_text_items"] == 2
    assert summary["updated_text_items"] == 0
    assert not (store / "backup.parquet").exists()


def test_existing_mismatched_lang_requires_overwrite(tmp_path: Path) -> None:
    store = tmp_path / "grid"
    entries = ((0, Role.SOURCE, "Vivian"),)
    DatasetWriter(store, dataset_id="grid").write(
        [
            _sample(
                "你好",
                source_index=0,
                speaker_id="Vivian",
                language=Lang.EN,
            )
        ]
    )
    _write_manifest(store, entries)

    with pytest.raises(ValueError, match="mismatches"):
        migration.migrate(migration.Config(store=store, backup=None))

    summary = migration.migrate(
        migration.Config(store=store, overwrite=True, backup=None)
    )

    text = cast(
        TextItem,
        read_store_dataset(store)[0][Role.DEFAULT, Modality.TEXT],
    )
    assert text.meta[TextMeta.LANG] is Lang.ZH
    assert summary["mismatched_text_items"] == 1
    assert summary["updated_text_items"] == 1


def test_parser_defaults_to_backup_and_standard_languages(tmp_path: Path) -> None:
    config = migration.config_from_args(
        migration.parse_args([str(tmp_path), "--source-lang", "zh-CN"])
    )

    assert config.backup == tmp_path / "samples.before-text-lang.parquet"
    assert config.source_lang is Lang.ZH
    assert config.target_lang is Lang.EN


def _sample(
    text: str,
    *,
    source_index: int,
    speaker_id: str,
    language: Lang | None = None,
):
    meta: dict[TextMeta, object] = {TextMeta.SOURCE_INDEX: source_index}
    if language is not None:
        meta[TextMeta.LANG] = language
    return {
        (Role.DEFAULT, Modality.TEXT): TextItem(
            views={
                TextView.TEXT: text,
                TextView.SPEAKERS: speaker_id,
            },
            meta=meta,
        )
    }


def _write_manifest(
    root: Path,
    entries: tuple[tuple[int, Role, str], ...],
) -> None:
    with speaker_grid_manifest_path(root).open("w", encoding="utf-8") as handle:
        for flat_index, (source_index, role, speaker_id) in enumerate(entries):
            handle.write(
                json.dumps(
                    {
                        "flat_index": flat_index,
                        "source_index": source_index,
                        "role": role.value,
                        "speaker_id": speaker_id,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
