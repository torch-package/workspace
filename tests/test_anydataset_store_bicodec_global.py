from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
import torch
from anydataset.dataset import MapStyleABC
from anydataset.store import DatasetWriter
from anydataset.store.manifest.io import read_samples_manifest
from anydataset.store.reader import read_store_dataset, read_store_manifest
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    Modality,
    Role,
    TextItem,
    TextMeta,
    TextView,
)

from scripts.anydataset_store import bicodec_global as migration
from zhuyin._audio_tokenizer_bindings import audio_tokenizer_binding
from zhuyin.datasets.wmt19._qwen_tts_resource import (
    speaker_grid_manifest_path,
    speaker_grid_summary_manifest_path,
)

BICODEC_PROVIDER_ID = audio_tokenizer_binding("bicodec").provider_id


@pytest.fixture(autouse=True)
def _anydataset_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset-home"))


def test_migration_rewrites_only_bicodec_fields_and_preserves_store_contract(
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "legacy"
    output_dir = tmp_path / "global"
    DatasetWriter(
        input_dir,
        dataset_id="wmt19-bicodec",
        split="train",
        provenance=_provenance(),
    ).write([_paired_sample(_legacy_value())])
    before = _files(input_dir)
    input_sample_id = next(read_samples_manifest(input_dir)).sample_id

    summary = migration.migrate(migration.Config(input_dir=input_dir, output_dir=output_dir))

    assert _files(input_dir) == before
    source_dataset = read_store_dataset(input_dir)
    source_item = cast(
        AudioItem,
        source_dataset[0][Role.SOURCE, Modality.AUDIO],
    )
    assert set(source_item.views[AudioView.BICODEC]) == {"semantic", "acoustic"}

    dataset = read_store_dataset(output_dir)
    source = cast(AudioItem, dataset[0][Role.SOURCE, Modality.AUDIO])
    target = cast(AudioItem, dataset[0][Role.TARGET, Modality.AUDIO])
    text = cast(TextItem, dataset[0][Role.SOURCE, Modality.TEXT])
    for audio in (source, target):
        value = audio.views[AudioView.BICODEC]
        assert set(value) == {"semantic", "global"}
        assert torch.equal(value["semantic"], torch.tensor([[1], [2]]))
        assert torch.equal(value["global"], torch.tensor([[3], [4], [5]]))
        assert audio.meta[AudioMeta.SPEAKER_ID] == "speaker"
    assert text.views[TextView.TEXT] == "hello"
    assert text.meta[TextMeta.SOURCE_INDEX] == 7

    manifest = read_store_manifest(output_dir)
    assert manifest.dataset_id == "wmt19-bicodec"
    assert manifest.split == "train"
    assert manifest.sample_count == 1
    assert manifest.provenance == {
        "input_id": "wmt19-base",
        "provider_id": BICODEC_PROVIDER_ID,
        "output_id": "view-v1:legacy-bicodec",
    }
    assert next(read_samples_manifest(output_dir)).sample_id == input_sample_id
    assert summary["bicodec_items"] == 2
    assert summary["copied_sidecars"] == []
    assert summary["copied_selections"] is False


def test_migration_copies_qwen_manifests_but_not_snapshot_selections(
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "legacy-grid"
    output_dir = tmp_path / "global-grid"
    DatasetWriter(
        input_dir,
        dataset_id="qwen-grid",
        split="train",
        provenance=_provenance(),
    ).write(
        [_default_sample(_legacy_value())]
    )
    speaker_grid_manifest_path(input_dir).write_text(
        json.dumps(
            {
                "flat_index": 0,
                "source_index": 11,
                "role": Role.SOURCE.value,
                "speaker_id": "vivian",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    speaker_grid_summary_manifest_path(input_dir).write_text(
        json.dumps({"sample_count": 1}) + "\n",
        encoding="utf-8",
    )
    selection = input_dir / ".selections" / "quality-v1" / "train"
    selection.mkdir(parents=True)
    (selection / ".ready").touch()

    summary = migration.migrate(migration.Config(input_dir=input_dir, output_dir=output_dir))

    assert speaker_grid_manifest_path(output_dir).read_bytes() == (
        speaker_grid_manifest_path(input_dir).read_bytes()
    )
    assert speaker_grid_summary_manifest_path(output_dir).read_bytes() == (
        speaker_grid_summary_manifest_path(input_dir).read_bytes()
    )
    assert not (output_dir / ".selections").exists()
    assert summary["copied_sidecars"] == [
        "speaker_grid_manifest.json",
        "speaker_grid_manifest.jsonl",
    ]
    assert summary["dropped_sidecars"] == [".selections"]


@pytest.mark.parametrize(
    "value, message",
    [
        (
            {
                "semantic": torch.tensor([[1]]),
                "global": torch.tensor([[2]]),
            },
            "already uses",
        ),
        (
            {
                "semantic": torch.tensor([[1]]),
                "acoustic": torch.tensor([[2]]),
                "global": torch.tensor([[2]]),
            },
            "mixes legacy",
        ),
    ],
)
def test_migration_rejects_current_or_mixed_schema(
    tmp_path: Path,
    value: dict[str, torch.Tensor],
    message: str,
) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    DatasetWriter(
        input_dir,
        dataset_id="bicodec",
        provenance=_provenance(),
    ).write([_default_sample(value)])

    with pytest.raises(ValueError, match=message):
        migration.migrate(migration.Config(input_dir=input_dir, output_dir=output_dir))

    assert not output_dir.exists()


def test_migration_rejects_in_place_output(tmp_path: Path) -> None:
    store = tmp_path / "store"
    DatasetWriter(store, dataset_id="bicodec").write([_default_sample(_legacy_value())])

    with pytest.raises(ValueError, match="must differ"):
        migration.migrate(migration.Config(input_dir=store, output_dir=store))


def test_migration_preserves_inherited_non_default_sample_ids(tmp_path: Path) -> None:
    input_dir = tmp_path / "legacy"
    output_dir = tmp_path / "global"
    source = _InheritedDataset([_default_sample(_legacy_value())], ["lineage:cell-7"])
    DatasetWriter(
        input_dir,
        dataset_id="qwen-grid",
        provenance=_provenance(),
    ).write(source)

    migration.migrate(migration.Config(input_dir=input_dir, output_dir=output_dir))

    assert next(read_samples_manifest(output_dir)).sample_id == "lineage:cell-7"


def test_migration_rejects_unproven_backend_and_unknown_sidecars(tmp_path: Path) -> None:
    input_dir = tmp_path / "legacy"
    output_dir = tmp_path / "global"
    DatasetWriter(
        input_dir,
        dataset_id="qwen-grid",
        provenance={**_provenance(), "provider_id": "unproven-bicodec"},
    ).write([_default_sample(_legacy_value())])

    with pytest.raises(ValueError, match="cannot prove"):
        migration.migrate(migration.Config(input_dir=input_dir, output_dir=output_dir))
    assert not output_dir.exists()

    input_dir = tmp_path / "legacy-with-sidecar"
    DatasetWriter(
        input_dir,
        dataset_id="qwen-grid",
        provenance=_provenance(),
    ).write([_default_sample(_legacy_value())])
    (input_dir / "unknown.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="unknown sidecar"):
        migration.migrate(migration.Config(input_dir=input_dir, output_dir=output_dir))
    assert not output_dir.exists()


def _legacy_value() -> dict[str, torch.Tensor]:
    return {
        "semantic": torch.tensor([[1], [2]]),
        "acoustic": torch.tensor([[3], [4], [5]]),
    }


def _default_sample(value: dict[str, torch.Tensor]):
    return {
        (Role.DEFAULT, Modality.AUDIO): AudioItem(
            views={AudioView.BICODEC: value},
            meta={AudioMeta.SPEAKER_ID: "speaker"},
        )
    }


def _paired_sample(value: dict[str, torch.Tensor]):
    return {
        (Role.SOURCE, Modality.AUDIO): AudioItem(
            views={AudioView.BICODEC: value},
            meta={AudioMeta.SPEAKER_ID: "speaker"},
        ),
        (Role.TARGET, Modality.AUDIO): AudioItem(
            views={AudioView.BICODEC: {name: tensor.clone() for name, tensor in value.items()}},
            meta={AudioMeta.SPEAKER_ID: "speaker"},
        ),
        (Role.SOURCE, Modality.TEXT): TextItem(
            views={TextView.TEXT: "hello"},
            meta={TextMeta.SOURCE_INDEX: 7},
        ),
    }


def _files(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _provenance() -> dict[str, str]:
    return {
        "input_id": "wmt19-base",
        "provider_id": BICODEC_PROVIDER_ID,
        "output_id": "view-v1:legacy-bicodec",
    }


class _InheritedDataset(MapStyleABC):
    def __init__(self, samples, sample_ids: list[str]) -> None:
        self.samples = samples
        self.sample_ids = sample_ids

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        return self.samples[index]

    def sample_id(self, index: int) -> str:
        return self.sample_ids[index]
