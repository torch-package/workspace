from __future__ import annotations

import json
from pathlib import Path

import pytest
from anydataset.store.manifest.io import (
    read_samples_manifest_row_group,
    write_samples_manifest,
)
from anydataset.store.manifest.schema import SampleManifestEntry

from zhuyin.datasets._localize import MIRROR_HOME_ENV, mirrored_store_root


def _store(root: Path, *, samples: int = 3) -> None:
    """Create one minimal materialized-store layout with real manifests."""

    (root / "default" / "audio" / "codes" / "shards").mkdir(parents=True, exist_ok=True)
    (root / "dataset.json").write_text("{}", encoding="utf-8")
    (root / ".ready").touch()
    write_samples_manifest(
        root,
        (
            SampleManifestEntry(sample_id=f"sample-{index}", sample_index=index)
            for index in range(samples)
        ),
    )
    view = root / "default" / "audio" / "codes"
    (view / "manifest.parquet").write_bytes(b"view-manifest")
    (view / ".ready").touch()
    (view / "shards" / "000000").write_bytes(b"payload")
    (view / "shards" / "000000.index.json").write_text("{}", encoding="utf-8")


def test_disabled_without_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(MIRROR_HOME_ENV, raising=False)
    root = tmp_path / "store"
    assert mirrored_store_root(root) == root


def test_empty_env_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(MIRROR_HOME_ENV, "")
    with pytest.raises(ValueError, match="must not be empty"):
        mirrored_store_root(tmp_path / "store")


def test_missing_store_defers_to_opener(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(MIRROR_HOME_ENV, str(tmp_path / "mirror"))
    root = tmp_path / "store"
    root.mkdir()
    assert mirrored_store_root(root) == root


def test_mirror_copies_metadata_and_links_shards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(MIRROR_HOME_ENV, str(tmp_path / "mirror"))
    root = tmp_path / "store"
    _store(root)
    (root / ".metadata-patch.lock").touch()

    mirror = mirrored_store_root(root)

    assert mirror != root
    assert (mirror / ".localized").is_file()
    assert (mirror / "dataset.json").read_text(encoding="utf-8") == "{}"
    assert (mirror / ".ready").is_file()
    assert (mirror / "samples.parquet").is_file()
    view = mirror / "default" / "audio" / "codes"
    assert (view / "manifest.parquet").read_bytes() == b"view-manifest"
    assert not (mirror / ".metadata-patch.lock").exists()
    shards = view / "shards"
    assert shards.is_symlink()
    assert shards.resolve() == (root / "default" / "audio" / "codes" / "shards").resolve()
    assert (shards / "000000").read_bytes() == b"payload"


def test_mirror_reads_samples_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(MIRROR_HOME_ENV, str(tmp_path / "mirror"))
    root = tmp_path / "store"
    _store(root, samples=5)

    mirror = mirrored_store_root(root)
    rows = read_samples_manifest_row_group(mirror, 0)

    assert len(rows) == 5


def test_mirror_reused_while_store_is_frozen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(MIRROR_HOME_ENV, str(tmp_path / "mirror"))
    root = tmp_path / "store"
    _store(root)

    first = mirrored_store_root(root)
    marker_mtime = (first / ".localized").stat().st_mtime_ns
    second = mirrored_store_root(root)

    assert second == first
    assert (second / ".localized").stat().st_mtime_ns == marker_mtime


def test_store_update_syncs_fresh_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(MIRROR_HOME_ENV, str(tmp_path / "mirror"))
    root = tmp_path / "store"
    _store(root, samples=3)
    first = mirrored_store_root(root)

    _store(root, samples=7)
    second = mirrored_store_root(root)

    assert second != first
    assert (second / ".localized").is_file()
    assert len(read_samples_manifest_row_group(second, 0)) == 7
    # Recent versions are kept: a running job may still read the old mirror.
    assert (first / ".localized").is_file()


def test_interrupted_sync_is_resumed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(MIRROR_HOME_ENV, str(tmp_path / "mirror"))
    root = tmp_path / "store"
    _store(root)

    mirror = mirrored_store_root(root)
    (mirror / ".localized").unlink()
    (mirror / "samples.parquet").unlink()

    assert mirrored_store_root(root) == mirror
    assert (mirror / ".localized").is_file()
    assert len(read_samples_manifest_row_group(mirror, 0)) == 3


def _catalog_store(root: Path, *, segments: int = 2) -> None:
    """Create one segment-catalog store with committed segment stores."""

    entries = []
    for index in range(segments):
        name = f"{index:08d}-{index * 1024:012d}-{(index + 1) * 1024:012d}"
        _store(root / "segments" / name)
        entries.append(
            {
                "revision": index,
                "sample_count": 1024,
                "start": index * 1024,
                "store_path": f"segments/{name}",
            }
        )
    (root / "catalog.json").write_text(
        json.dumps({"dataset_id": "fake", "entries": entries}), encoding="utf-8"
    )


def test_mirror_catalog_store_links_segment_shards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(MIRROR_HOME_ENV, str(tmp_path / "mirror"))
    root = tmp_path / "store"
    _catalog_store(root)

    mirror = mirrored_store_root(root)

    assert mirror != root
    assert (mirror / ".localized").is_file()
    assert (mirror / "catalog.json").is_file()
    segment = next(iter(sorted((mirror / "segments").iterdir())))
    assert (segment / "samples.parquet").is_file()
    assert (segment / "dataset.json").is_file()
    shards = segment / "default" / "audio" / "codes" / "shards"
    assert shards.is_symlink()
    assert (shards / "000000").read_bytes() == b"payload"
    rows = read_samples_manifest_row_group(segment, 0)
    assert len(rows) == 3


def test_catalog_fingerprint_tracks_catalog_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(MIRROR_HOME_ENV, str(tmp_path / "mirror"))
    root = tmp_path / "store"
    _catalog_store(root, segments=2)
    first = mirrored_store_root(root)

    _catalog_store(root, segments=3)
    second = mirrored_store_root(root)

    assert second != first
    assert len(list((second / "segments").iterdir())) == 3
