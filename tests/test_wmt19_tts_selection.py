from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import pytest
from anydataset.dataset import MapStyleABC
from anydataset.store import DatasetWriter
from anydataset.store.reader import read_store_manifest
from anydataset.types import Modality, Role, Sample, TextItem, TextView

from zhuyin.datasets import _wmt19_tts_selection as selection

_STORE_DIR = "waveform"
_REVISION = "speech-filter-v1"
_SPLIT = "train"


class _Dataset(MapStyleABC):
    def __init__(self, values: Sequence[str]) -> None:
        self._values = tuple(values)

    def __len__(self) -> int:
        return len(self._values)

    def __getitem__(self, index: int) -> Sample:
        return _sample(self._values[index])


@pytest.fixture(autouse=True)
def _anydataset_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset-home"))


def test_selection_read_and_load_apply_indices_to_exact_store(tmp_path: Path) -> None:
    root = tmp_path / "wmt19_tts"
    _write_store(root, sample_count=3)
    _write_selection(root, indices=(0, 2))

    manifest, indices = selection.read(
        root,
        store_dir=_STORE_DIR,
        revision=_REVISION,
        split=_SPLIT,
    )
    selected = selection.load(
        _Dataset(("zero", "one", "two")),
        root=root,
        store_dir=_STORE_DIR,
        revision=_REVISION,
        split=_SPLIT,
    )

    assert manifest["store"]["sample_count"] == 3
    assert indices == (0, 2)
    assert selected.indices == (0, 2)
    assert len(selected) == 2
    item = cast(TextItem, selected[1][Role.DEFAULT, Modality.TEXT])
    assert item.views[TextView.TEXT] == "two"


def test_selection_read_rejects_indices_checksum_mismatch(tmp_path: Path) -> None:
    root = tmp_path / "wmt19_tts"
    _write_store(root, sample_count=3)
    directory = _write_selection(root, indices=(0, 2))
    (directory / selection.INDICES_FILE).write_text("[0, 1]", encoding="utf-8")

    with pytest.raises(ValueError, match="indices checksum mismatch"):
        selection.read(
            root,
            store_dir=_STORE_DIR,
            revision=_REVISION,
            split=_SPLIT,
        )


def test_selection_read_rejects_index_outside_store_sample_count(tmp_path: Path) -> None:
    root = tmp_path / "wmt19_tts"
    _write_store(root, sample_count=3)
    _write_selection(root, indices=(0, 3))

    with pytest.raises(ValueError, match="index exceeds the store sample count"):
        selection.read(
            root,
            store_dir=_STORE_DIR,
            revision=_REVISION,
            split=_SPLIT,
        )


def test_selection_read_rejects_revision_path_mismatch(tmp_path: Path) -> None:
    root = tmp_path / "wmt19_tts"
    _write_store(root, sample_count=3)
    _write_selection(
        root,
        revision="path-revision",
        mutate_manifest=lambda manifest: manifest.update(revision="manifest-revision"),
    )

    with pytest.raises(ValueError, match="revision does not match its path"):
        selection.read(
            root,
            store_dir=_STORE_DIR,
            revision="path-revision",
            split=_SPLIT,
        )


def test_selection_load_rejects_store_sample_count_mismatch(tmp_path: Path) -> None:
    root = tmp_path / "wmt19_tts"
    _write_store(root, sample_count=3)
    _write_selection(
        root,
        indices=(0, 2),
        mutate_manifest=lambda manifest: cast(dict[str, Any], manifest["store"]).update(
            sample_count=4
        ),
    )

    with pytest.raises(ValueError, match="store sample_count mismatch"):
        selection.load(
            _Dataset(("zero", "one", "two")),
            root=root,
            store_dir=_STORE_DIR,
            revision=_REVISION,
            split=_SPLIT,
        )


def test_selection_load_rejects_store_snapshot_mismatch(tmp_path: Path) -> None:
    root = tmp_path / "wmt19_tts"
    store = _write_store(root, sample_count=3)
    _write_selection(root, indices=(0, 2))
    with (store / "samples.parquet").open("ab") as handle:
        handle.write(b"changed-after-selection")

    with pytest.raises(ValueError, match="selected store snapshot"):
        selection.load(
            _Dataset(("zero", "one", "two")),
            root=root,
            store_dir=_STORE_DIR,
            revision=_REVISION,
            split=_SPLIT,
        )


def test_selection_validate_manifest_rejects_selection_count_above_store_count() -> None:
    manifest = _manifest(
        store_dir=_STORE_DIR,
        revision=_REVISION,
        split=_SPLIT,
        store_snapshot="0" * 64,
        sample_count=2,
        indices=(0, 1, 2),
    )

    with pytest.raises(ValueError, match="selection index count exceeds"):
        selection.validate_manifest(manifest)


def _sample(text: str) -> Sample:
    return {(Role.DEFAULT, Modality.TEXT): TextItem(views={TextView.TEXT: text})}


def _write_store(root: Path, *, sample_count: int) -> Path:
    store = root / _STORE_DIR
    DatasetWriter(store, dataset_id="wmt19_tts_unit", split=_SPLIT).write(
        [_sample(f"sample-{index}") for index in range(sample_count)]
    )
    return store


def _write_selection(
    root: Path,
    *,
    store_dir: str = _STORE_DIR,
    revision: str = _REVISION,
    split: str = _SPLIT,
    indices: Sequence[int] = (0, 2),
    mutate_manifest: Callable[[dict[str, Any]], None] | None = None,
) -> Path:
    store = root / store_dir
    manifest = _manifest(
        store_dir=store_dir,
        revision=revision,
        split=split,
        store_snapshot=selection.snapshot(store),
        sample_count=read_store_manifest(store).sample_count,
        indices=indices,
    )
    if mutate_manifest is not None:
        mutate_manifest(manifest)

    directory = selection.selection_dir(root, store_dir, revision, split)
    directory.mkdir(parents=True)
    (directory / selection.INDICES_FILE).write_bytes(_indices_payload(indices))
    (directory / selection.MANIFEST_FILE).write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (directory / selection.READY_FILE).touch()
    return directory


def _manifest(
    *,
    store_dir: str,
    revision: str,
    split: str,
    store_snapshot: str,
    sample_count: int,
    indices: Sequence[int],
) -> dict[str, Any]:
    payload = _indices_payload(indices)
    return {
        "schema_version": selection.SCHEMA_VERSION,
        "dataset": "wmt19_tts",
        "store_dir": store_dir,
        "revision": revision,
        "split": split,
        "store": {
            "snapshot": store_snapshot,
            "dataset_id": "wmt19_tts_unit",
            "sample_count": sample_count,
            "provenance": {},
        },
        "policy": {"name": "unit-test"},
        "selection": {
            "path": selection.INDICES_FILE,
            "count": len(indices),
            "sha256": hashlib.sha256(payload).hexdigest(),
        },
    }


def _indices_payload(indices: Sequence[int]) -> bytes:
    return json.dumps(list(indices), separators=(",", ":")).encode("utf-8")
