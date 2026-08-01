from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from scripts import _wmt19_tts_io as io


@dataclass(frozen=True)
class FakeStoreManifest:
    sample_count: int


def test_stage_summarizes_new_materialization(tmp_path: Path) -> None:
    store = tmp_path / "wmt19_tts" / "base"

    summary = io.stage(
        "tts",
        store,
        seconds=1.25,
        sample_count=42,
    )

    assert summary == {
        "name": "tts",
        "path": str(store),
        "reused": False,
        "seconds": 1.25,
        "sample_count": 42,
    }


def test_ready_stage_reads_sample_count_from_store_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = tmp_path / "wmt19_tts" / "base"
    calls: list[Path] = []

    def fake_read_store_manifest(path: Path) -> FakeStoreManifest:
        calls.append(path)
        return FakeStoreManifest(sample_count=7)

    monkeypatch.setattr(io, "read_store_manifest", fake_read_store_manifest)

    summary = io.ready_stage("tts", store)

    assert calls == [store]
    assert summary == {
        "name": "tts",
        "path": str(store),
        "reused": True,
        "seconds": None,
        "sample_count": 7,
    }


def test_store_sample_count_reads_store_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = tmp_path / "wmt19_tts" / "base"
    calls: list[Path] = []

    def fake_read_store_manifest(path: Path) -> FakeStoreManifest:
        calls.append(path)
        return FakeStoreManifest(sample_count=3)

    monkeypatch.setattr(io, "read_store_manifest", fake_read_store_manifest)

    assert io.store_sample_count(store) == 3
    assert calls == [store]


def test_is_ready_store_checks_path_ready_marker_and_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = tmp_path / "wmt19_tts" / "base"
    calls: list[Path] = []

    def fake_read_store_manifest(path: Path) -> FakeStoreManifest:
        calls.append(path)
        return FakeStoreManifest(sample_count=5)

    monkeypatch.setattr(io, "read_store_manifest", fake_read_store_manifest)

    assert io.is_ready_store(store) is False
    assert calls == []

    store.mkdir(parents=True)
    assert io.is_ready_store(store) is False
    assert calls == []

    (store / ".ready").touch()
    assert io.is_ready_store(store) is True
    assert calls == [store]


def test_is_ready_store_propagates_manifest_errors_for_broken_ready_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = tmp_path / "wmt19_tts" / "base"
    store.mkdir(parents=True)
    (store / ".ready").touch()

    def fake_read_store_manifest(_path: Path) -> FakeStoreManifest:
        raise ValueError("broken manifest")

    monkeypatch.setattr(io, "read_store_manifest", fake_read_store_manifest)

    with pytest.raises(ValueError, match="broken manifest"):
        io.is_ready_store(store)


def test_write_json_sorts_keys_preserves_unicode_and_appends_newline(tmp_path: Path) -> None:
    output = tmp_path / "reports" / "summary.json"

    io.write_json(output, {"z": "猫", "a": 2})

    assert output.read_text(encoding="utf-8") == '{\n  "a": 2,\n  "z": "猫"\n}\n'
    assert json.loads(output.read_text(encoding="utf-8")) == {"a": 2, "z": "猫"}


def test_write_metrics_jsonl_and_preview_metrics(tmp_path: Path) -> None:
    output = tmp_path / "reports" / "metrics.jsonl"
    rows = (
        {"b": 1, "a": "猫"},
        {"index": 2, "score": 0.5},
        {"index": 3, "score": 0.25},
    )

    io.write_metrics_jsonl(output, iter(rows))

    assert output.read_text(encoding="utf-8") == (
        '{"a": "猫", "b": 1}\n'
        '{"index": 2, "score": 0.5}\n'
        '{"index": 3, "score": 0.25}\n'
    )
    assert io.preview_metrics(output, limit=0) == []
    assert io.preview_metrics(output, limit=2) == [
        {"a": "猫", "b": 1},
        {"index": 2, "score": 0.5},
    ]


def test_preview_metrics_returns_empty_list_for_empty_file(tmp_path: Path) -> None:
    output = tmp_path / "reports" / "metrics.jsonl"
    output.parent.mkdir(parents=True)
    output.touch()

    assert io.preview_metrics(output, limit=10) == []
