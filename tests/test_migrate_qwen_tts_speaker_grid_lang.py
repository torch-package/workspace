from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest
from anydataset.dataset import MapStyleABC
from anydataset.store import DatasetWriter
from anydataset.store.reader import read_store_dataset
from anydataset.types import Lang, Modality, Role, TextItem, TextMeta, TextView

from scripts.wmt19.qwen_tts import migrate_speaker_grid_lang as migration
from zhuyin.datasets.wmt19._qwen_tts_resource import speaker_grid_manifest_path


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

    summary = migration.migrate(migration.Config(store=store))

    dataset = read_store_dataset(store)
    first = cast(TextItem, dataset[0][Role.DEFAULT, Modality.TEXT])
    third = cast(TextItem, dataset[2][Role.DEFAULT, Modality.TEXT])
    assert first.meta[TextMeta.LANG] is Lang.ZH
    assert third.meta[TextMeta.LANG] is Lang.EN
    assert payload.read_bytes() == before
    assert summary["pending_text_items"] == 4
    assert summary["updated_text_items"] == 4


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
        )
    )

    text = cast(
        TextItem,
        read_store_dataset(store)[0][Role.DEFAULT, Modality.TEXT],
    )
    assert TextMeta.LANG not in text.meta
    assert summary["pending_text_items"] == 2
    assert summary["updated_text_items"] == 0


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
        migration.migrate(migration.Config(store=store))

    summary = migration.migrate(migration.Config(store=store, overwrite=True))

    text = cast(
        TextItem,
        read_store_dataset(store)[0][Role.DEFAULT, Modality.TEXT],
    )
    assert text.meta[TextMeta.LANG] is Lang.ZH
    assert summary["mismatched_text_items"] == 1
    assert summary["updated_text_items"] == 1


def test_parser_defaults_to_standard_languages(tmp_path: Path) -> None:
    config = migration.config_from_args(
        migration.parse_args([str(tmp_path), "--source-lang", "zh-CN"])
    )

    assert config.source_lang is Lang.ZH
    assert config.target_lang is Lang.EN


def test_parser_rejects_removed_log_every_option(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        migration.parse_args([str(tmp_path), "--log-every", "1"])


def test_new_manifest_rejects_store_sample_id_drift(tmp_path: Path) -> None:
    store = tmp_path / "grid"
    sample = _sample("你好", source_index=0, speaker_id="Vivian")
    DatasetWriter(store, dataset_id="grid").write(
        dataset_factory=_StableFactory((sample,), ("wrong-cell-id",))
    )
    _write_manifest(
        store,
        ((0, Role.SOURCE, "Vivian"),),
        source_sample_id="source-a",
    )

    with pytest.raises(ValueError, match="does not match manifest identity"):
        migration.migrate(migration.Config(store=store, dry_run=True))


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
    *,
    source_sample_id: str | None = None,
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
                        **({} if source_sample_id is None else {"sample_id": source_sample_id}),
                    },
                    sort_keys=True,
                )
                + "\n"
            )


@dataclass(frozen=True)
class _StableFactory:
    samples: tuple[Any, ...]
    sample_ids: tuple[str, ...]

    def __call__(self) -> _StableDataset:
        return _StableDataset(self.samples, self.sample_ids)


@dataclass(frozen=True)
class _StableDataset(MapStyleABC):
    samples: tuple[Any, ...]
    sample_ids: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        return self.samples[index]

    def sample_id(self, index: int) -> str:
        return self.sample_ids[index]
