from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
import torch
from anydataset.store import DatasetWriter
from anydataset.store.reader import read_store_dataset, read_store_manifest
from anydataset.types import (
    AudioItem,
    AudioView,
    Lang,
    Modality,
    Role,
    TextItem,
    TextMeta,
    TextView,
)

from scripts.anydataset_store import migrate_wmt19_longcat as migration
from zhuyin._audio_tokenizer_bindings import audio_tokenizer_binding
from zhuyin.datasets.wmt19 import WMT19


def test_migration_writes_current_longcat_contract_without_changing_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))
    source = tmp_path / "legacy"
    output = tmp_path / "video/datasets/wmt19/moss_tts/longcat/train"
    DatasetWriter(source, dataset_id="wmt19_tts", split="train").write(
        [_legacy_sample("hello", "你好")]
    )
    before = sorted(path.relative_to(source).as_posix() for path in source.rglob("*"))

    summary = migration.migrate(migration.Config(source, output))

    assert summary["sample_count"] == 1
    assert summary["inferred_durations"] == 2
    assert sorted(path.relative_to(source).as_posix() for path in source.rglob("*")) == before

    binding = WMT19(split="train").synthesize("moss").tokenize("longcat", root=output)._binding()
    manifest = read_store_manifest(output)
    assert manifest.dataset_id == "train"
    assert manifest.split == "train"
    assert manifest.provenance == {
        "input_id": binding.input_id,
        "provider_id": audio_tokenizer_binding("longcat").provider_id,
        "output_id": binding._materializer()._output_id,
    }
    with read_store_dataset(output) as dataset:
        for role in (Role.SOURCE, Role.TARGET):
            item = cast(AudioItem, dataset[0][role, Modality.AUDIO])
            assert torch.equal(
                item.views[AudioView.LONGCAT],
                torch.tensor([[1, 3, 4, 5], [2, 6, 7, 8]]),
            )
            assert item.meta


def _legacy_sample(source_text: str, target_text: str):
    def audio():
        return AudioItem(
            views={
                AudioView.LONGCAT: {
                    "semantic_codes": torch.tensor([1, 2]),
                    "acoustic_codes": torch.tensor([[3, 6], [4, 7], [5, 8]]),
                }
            },
            meta={},
        )

    return {
        (Role.SOURCE, Modality.TEXT): TextItem(
            views={TextView.TEXT: source_text},
            meta={TextMeta.LANG: Lang.EN},
        ),
        (Role.TARGET, Modality.TEXT): TextItem(
            views={TextView.TEXT: target_text},
            meta={TextMeta.LANG: Lang.ZH},
        ),
        (Role.SOURCE, Modality.AUDIO): audio(),
        (Role.TARGET, Modality.AUDIO): audio(),
    }
