from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from anydataset import AnyDataset
from anydataset.dataset import MapStyleABC
from anydataset.types import Lang, Modality, Role, Sample, TextItem, TextMeta, TextView

from zhuyin.datasets.wmt19 import translation_seed, wmt19


class _Pairs(MapStyleABC):
    def __init__(self, samples: list[Sample], global_indices: list[int] | None = None) -> None:
        self.samples = samples
        self.global_indices = list(range(len(samples))) if global_indices is None else global_indices

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Sample:
        return self.samples[index]

    def global_index(self, index: int) -> int:
        return self.global_indices[index]


def test_bidirectional_seed_dataset_doubles_pairs_without_exposing_reference_target() -> None:
    dataset = translation_seed.bidirectional(
        _Pairs(
            [_pair("你好", "hello"), _pair("再见", "goodbye")],
            global_indices=[11, 29],
        )
    )

    assert len(dataset) == 4
    assert _text(dataset[0], Role.SOURCE) == "你好"
    assert _language(dataset[0], Role.SOURCE) is Lang.ZH
    assert TextView.TEXT not in dataset[0][Role.TARGET, Modality.TEXT].views
    assert _language(dataset[0], Role.TARGET) is Lang.EN
    assert _text(dataset[1], Role.SOURCE) == "hello"
    assert _language(dataset[1], Role.SOURCE) is Lang.EN
    assert TextView.TEXT not in dataset[1][Role.TARGET, Modality.TEXT].views
    assert _language(dataset[1], Role.TARGET) is Lang.ZH
    assert dataset.reference_translation(0).views[TextView.TEXT] == "hello"
    assert dataset.reference_translation(1).views[TextView.TEXT] == "你好"
    assert dataset.reference_translation(2).views[TextView.TEXT] == "goodbye"
    assert dataset.reference_translation(3).views[TextView.TEXT] == "再见"
    assert _text(dataset[-1], Role.SOURCE) == "goodbye"
    assert dataset.source_index(0) == 11
    assert dataset.source_index(1) == 11
    assert [dataset.global_index(index) for index in range(4)] == [22, 23, 58, 59]
    for index in range(4):
        sample = dataset[index]
        assert _item(sample, Role.SOURCE).meta[TextMeta.SOURCE_INDEX] in {11, 29}
        assert _item(sample, Role.TARGET).meta[TextMeta.SOURCE_INDEX] in {11, 29}


def test_bidirectional_seed_dataset_writes_two_physical_samples_per_pair(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    dataset = translation_seed.bidirectional(_Pairs([_pair("你好", "hello")]))
    output = dataset.write(
        tmp_path / "store",
        dataset_id="wmt19-translation-seeds",
        split="train",
    )

    stored = AnyDataset.from_store(output, split="train")

    assert len(stored) == 2
    assert _text(stored[0], Role.SOURCE) == "你好"
    assert _text(stored[1], Role.SOURCE) == "hello"
    assert TextView.TEXT not in _item(stored[0], Role.TARGET).views
    assert TextView.TEXT not in _item(stored[1], Role.TARGET).views


def test_load_filters_pairs_before_bidirectional_expansion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pairs = _Pairs([_pair("你好", "hello")])
    calls: list[dict[str, object]] = []

    def fake_load(**kwargs: object) -> MapStyleABC:
        calls.append(kwargs)
        return pairs

    monkeypatch.setattr(wmt19, "load", fake_load)

    dataset = translation_seed.load(split="validation", filter=wmt19.Filter.MODEL_V1)

    assert len(dataset) == 2
    assert calls == [
        {
            "split": "validation",
            "source_lang": Lang.ZH,
            "target_lang": Lang.EN,
            "filter": wmt19.Filter.MODEL_V1,
        }
    ]


def test_bidirectional_seed_dataset_rejects_invalid_pair_contract() -> None:
    missing_language = dict(_pair("你好", "hello"))
    missing_language[Role.TARGET, Modality.TEXT] = TextItem(
        views={TextView.TEXT: "hello"}
    )
    dataset = translation_seed.bidirectional(_Pairs([cast(Sample, missing_language)]))

    with pytest.raises(TypeError, match="target text must declare one Lang"):
        dataset[0]
    with pytest.raises(TypeError, match="index must be an integer"):
        dataset[False]
    with pytest.raises(IndexError, match="out of range"):
        dataset[2]
    with pytest.raises(TypeError, match="index must be an integer"):
        dataset.reference_translation(False)
    with pytest.raises(IndexError, match="out of range"):
        dataset.reference_translation(2)


def _pair(source: str, target: str) -> Sample:
    return {
        (Role.SOURCE, Modality.TEXT): TextItem(
            views={TextView.TEXT: source},
            meta={TextMeta.LANG: Lang.ZH},
        ),
        (Role.TARGET, Modality.TEXT): TextItem(
            views={TextView.TEXT: target},
            meta={TextMeta.LANG: Lang.EN},
        ),
    }


def _text(sample: Sample, role: Role) -> str:
    value = _item(sample, role).views[TextView.TEXT]
    assert isinstance(value, str)
    return value


def _language(sample: Sample, role: Role) -> Lang:
    value = _item(sample, role).meta[TextMeta.LANG]
    assert isinstance(value, Lang)
    return value


def _item(sample: Sample, role: Role) -> TextItem:
    value = sample[role, Modality.TEXT]
    assert isinstance(value, TextItem)
    return value
