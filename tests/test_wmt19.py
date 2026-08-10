from __future__ import annotations

from typing import Any

import pytest
from anydataset import Lang, Preset
from anydataset.quality.rules import QualityLabel
from anydataset.quality.translation import TranslationQuality
from anydataset.types import Modality, Role, TextItem, TextView

from zhuyin.datasets.wmt19 import wmt19 as module


class _AnyDataset:
    calls: list[tuple[Preset, dict[str, Any]]] = []

    @classmethod
    def preset(cls, preset: Preset, **kwargs: Any) -> tuple[str, Preset, dict[str, Any]]:
        cls.calls.append((preset, kwargs))
        return ("raw", preset, kwargs)


class _FilterRule:
    calls: list[dict[str, Any]] = []

    def __init__(self, name: str, factory: Any) -> None:
        self.name = name
        self.factory = factory

    def apply(self, *, dataset_factory: Any, **kwargs: Any) -> dict[str, Any]:
        result = {
            "name": self.name,
            "predicate": self.factory(),
            "dataset": dataset_factory(),
            **kwargs,
        }
        self.calls.append(result)
        return result


@pytest.fixture(autouse=True)
def _reset_calls() -> None:
    _AnyDataset.calls.clear()
    _FilterRule.calls.clear()


def test_load_uses_default_anydataset_wmt19_quality_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert module.DEFAULT_FILTER_RULE == "translation_quality_rules_v2"
    monkeypatch.setattr(module, "AnyDataset", _AnyDataset)
    monkeypatch.setattr(module, "FilterRule", _FilterRule)

    module.load()
    dataset = _FilterRule.calls[-1]

    assert dataset["name"] == module.DEFAULT_FILTER_RULE
    assert dataset["labels"] == "accept"
    assert dataset["device"] == "cpu"
    assert dataset["dataset"] == (
        "raw",
        Preset.WMT19,
        {
            "split": "train",
            "source_lang": Lang.ZH,
            "target_lang": Lang.EN,
            "revision": module.DEFAULT_DATASET_REVISION,
        },
    )

    predicate = dataset["predicate"]
    assert isinstance(predicate, TranslationQuality)
    assert predicate.profile.source_lang == Lang.ZH
    assert predicate.profile.target_lang == Lang.EN
    assert predicate.profile.review_min_ratio == 0.2
    assert predicate.profile.review_max_ratio == 6.0
    assert predicate.profile.reject_min_ratio == 0.05
    assert predicate.profile.reject_max_ratio == 20.0
    assert predicate.profile.min_identical_script_chars == 4

    equivalent = predicate(_text_pair("人口达到6.8亿。", "The population reached 680 million."))
    mismatch = predicate(_text_pair("价值1.5亿美元。", "It was worth $1.5 trillion."))
    assert equivalent.label == QualityLabel.ACCEPT
    equivalent_flags = equivalent.metrics["flags"]
    assert isinstance(equivalent_flags, list)
    assert "number_surface_mismatch" in equivalent_flags
    assert mismatch.label == QualityLabel.REJECT
    mismatch_flags = mismatch.metrics["flags"]
    assert isinstance(mismatch_flags, list)
    assert "number_value_mismatch" in mismatch_flags


def test_load_forwards_split_and_hugging_face_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "AnyDataset", _AnyDataset)
    monkeypatch.setattr(module, "FilterRule", _FilterRule)

    module.load(split="validation", download_mode="reuse_dataset_if_exists")

    assert _AnyDataset.calls == [
        (
            Preset.WMT19,
            {
                "split": "validation",
                "source_lang": Lang.ZH,
                "target_lang": Lang.EN,
                "download_mode": "reuse_dataset_if_exists",
                "revision": module.DEFAULT_DATASET_REVISION,
            },
        )
    ]


def test_load_rejects_language_pair_without_default_filter() -> None:
    with pytest.raises(ValueError, match="only defined for zh-en"):
        module.load(source_lang=Lang.DE, target_lang=Lang.EN)


def test_raw_loads_unfiltered_preset_and_accepts_other_language_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "AnyDataset", _AnyDataset)

    dataset = module.raw(
        split="validation",
        source_lang="de",
        target_lang="en",
        download_mode="reuse_dataset_if_exists",
    )

    assert dataset == (
        "raw",
        Preset.WMT19,
        {
            "split": "validation",
            "source_lang": "de",
            "target_lang": "en",
            "download_mode": "reuse_dataset_if_exists",
            "revision": module.DEFAULT_DATASET_REVISION,
        },
    )


def _text_pair(source: str, target: str):
    return {
        (Role.SOURCE, Modality.TEXT): TextItem(views={TextView.TEXT: source}),
        (Role.TARGET, Modality.TEXT): TextItem(views={TextView.TEXT: target}),
    }


def test_model_v2_loads_from_raw_wmt19_without_lightweight_prefilter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class _ModelV2Rule:
        def apply(self, *, dataset_factory: Any, **kwargs: Any) -> dict[str, Any]:
            result = {"dataset": dataset_factory(), **kwargs}
            calls.append(result)
            return result

    monkeypatch.setattr(module, "AnyDataset", _AnyDataset)
    monkeypatch.setattr(module, "FilterRule", _FilterRule)
    monkeypatch.setattr(module, "model_v2_filter_rule", lambda: _ModelV2Rule())

    dataset = module.load(filter=module.Filter.MODEL_V2)

    assert _FilterRule.calls == []
    assert dataset == calls[0]
    assert calls[0]["labels"] == "accept"
    assert calls[0]["device"] == "auto"
    assert calls[0]["batch_size"] == 64
    assert calls[0]["dataset"] == (
        "raw",
        Preset.WMT19,
        {
            "split": "train",
            "source_lang": Lang.ZH,
            "target_lang": Lang.EN,
            "revision": module.DEFAULT_DATASET_REVISION,
        },
    )


@pytest.mark.parametrize(
    ("revision", "metrics"),
    [
        (module.Filter.DEFAULT, False),
        (module.Filter.MODEL_V2, True),
    ],
)
def test_decisions_bind_incremental_filter_policy(
    monkeypatch: pytest.MonkeyPatch,
    revision: module.Filter,
    metrics: bool,
) -> None:
    calls: list[dict[str, Any]] = []

    class _Rule:
        def bind(self, **kwargs: Any) -> str:
            calls.append(kwargs)
            return "decisions"

    monkeypatch.setattr(module, "AnyDataset", _AnyDataset)
    monkeypatch.setattr(module, "filter_rule", lambda value: _Rule())

    decisions = module.decisions(filter=revision, max_new_samples=2048)

    assert decisions == "decisions"
    assert len(calls) == 1
    assert calls[0]["labels"] == "accept"
    assert calls[0]["metrics"] is metrics
    assert calls[0]["max_new_samples"] == 2048
    assert isinstance(calls[0]["input_id"], str)
    assert calls[0]["dataset_factory"]() == (
        "raw",
        Preset.WMT19,
        {
            "split": "train",
            "source_lang": Lang.ZH,
            "target_lang": Lang.EN,
            "revision": module.DEFAULT_DATASET_REVISION,
        },
    )


def test_decisions_reject_model_v1_chain() -> None:
    with pytest.raises(ValueError, match="default lightweight and model_v2"):
        module.decisions(filter=module.Filter.MODEL_V1)
