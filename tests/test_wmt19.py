from __future__ import annotations

from typing import Any

import pytest
from anydataset import FilterRule, Lang, Preset
from anydataset.filter import BoundFilterPipeline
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


@pytest.fixture(autouse=True)
def reset_calls() -> None:
    _AnyDataset.calls.clear()


def test_resource_load_has_only_raw_source_semantics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "AnyDataset", _AnyDataset)

    dataset = module.WMT19().load()

    assert dataset == (
        "raw",
        Preset.WMT19,
        {
            "split": "train",
            "source_lang": Lang.ZH,
            "target_lang": Lang.EN,
            "revision": module.DEFAULT_DATASET_REVISION,
        },
    )


def test_resource_spec_is_pinned_without_loading_source() -> None:
    resource = module.WMT19(
        split="validation",
        source_lang="zh",
        target_lang="en",
        load_options=(("download_mode", "reuse_dataset_if_exists"),),
    )

    assert resource.spec.id == resource._dataset_factory().spec_id
    assert resource.spec.split == "validation"
    assert resource.spec.load_options == {
        "config_name": "zh-en",
        "download_mode": "reuse_dataset_if_exists",
        "revision": module.DEFAULT_DATASET_REVISION,
    }
    assert _AnyDataset.calls == []


def test_raw_facade_forwards_source_options_without_filtering(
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
            "revision": module.DEFAULT_DATASET_REVISION,
            "download_mode": "reuse_dataset_if_exists",
        },
    )


@pytest.mark.parametrize(
    ("revision", "keys", "metrics", "execution"),
    [
        (
            module.Filter.DEFAULT,
            ("lightweight",),
            (False,),
            (module.Execution.LIGHTWEIGHT,),
        ),
        (
            module.Filter.MODEL_V1,
            ("lightweight", "model_v1"),
            (False, True),
            (module.Execution.LIGHTWEIGHT, module.Execution.MODEL),
        ),
        (
            module.Filter.MODEL_V2,
            ("model_v2",),
            (True,),
            (module.Execution.MODEL,),
        ),
    ],
)
def test_policy_registry_has_exact_ordered_stages(
    revision: module.Filter,
    keys: tuple[str, ...],
    metrics: tuple[bool, ...],
    execution: tuple[module.Execution, ...],
) -> None:
    resolved = module.policy(revision)

    assert tuple(stage.key for stage in resolved.stages) == keys
    assert tuple(stage.labels for stage in resolved.stages) == tuple(
        (module.DEFAULT_FILTER_LABEL,) for _key in keys
    )
    assert tuple(stage.metrics for stage in resolved.stages) == metrics
    assert tuple(stage.execution for stage in resolved.stages) == execution
    assert tuple(stage.rule for stage in resolved.stages) == tuple(
        stage.rule for stage in resolved.pipeline.stages
    )


def test_published_rule_identities_remain_unchanged() -> None:
    default = module.policy(module.Filter.DEFAULT).stages[0].rule
    model_v1 = module.policy(module.Filter.MODEL_V1).stages[1].rule
    model_v2 = module.policy(module.Filter.MODEL_V2).stages[0].rule

    assert (default.name, default.rule_id, default.version, default.content_id) == (
        "translation_quality_rules_v2",
        "translation_quality_rules_v2",
        None,
        None,
    )
    assert (model_v1.name, model_v1.rule_id, model_v1.version) == (
        "wmt19_zh_en_model_quality_v1",
        "wmt19_zh_en_model_quality",
        "1",
    )
    assert (model_v2.name, model_v2.rule_id, model_v2.version) == (
        "wmt19_zh_en_model_quality_v2",
        "wmt19_zh_en_model_quality",
        "2",
    )
    assert model_v1.content_id is not None
    assert model_v2.content_id is not None


def test_default_policy_keeps_published_translation_quality_profile() -> None:
    predicate = module.policy(module.Filter.DEFAULT).stages[0].rule.factory()

    assert isinstance(predicate, TranslationQuality)
    assert predicate.profile.source_lang == Lang.ZH
    assert predicate.profile.target_lang == Lang.EN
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


def test_model_v1_selection_factory_freezes_source_and_catalog_contract() -> None:
    resource = module.WMT19(split="train[:2048]").with_policy(module.Filter.MODEL_V1)

    factory = resource._selection_factory()

    assert isinstance(factory, BoundFilterPipeline)
    assert factory.input_id == resource.spec.id
    assert factory.max_new_samples == module.DEFAULT_DECISION_SAMPLES
    assert tuple(stage.rule.name for stage in factory.pipeline.stages) == (
        "translation_quality_rules_v2",
        "wmt19_zh_en_model_quality_v1",
    )
    assert tuple(stage.metrics for stage in factory.pipeline.stages) == (False, True)


def test_filtered_facade_only_opens_committed_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[BoundFilterPipeline] = []
    expected = object()

    def open_pipeline(bound: BoundFilterPipeline) -> object:
        opened.append(bound)
        return expected

    monkeypatch.setattr(BoundFilterPipeline, "open", open_pipeline)

    result = module.load(filter=module.Filter.MODEL_V2)

    assert result is expected
    assert len(opened) == 1
    assert opened[0].input_id == module.WMT19().spec.id
    assert tuple(stage.metrics for stage in opened[0].pipeline.stages) == (True,)


def test_custom_filter_appends_shared_stage_with_explicit_metrics() -> None:
    rule = FilterRule("custom-wmt-rule", lambda: lambda _sample: True)

    resource = module.WMT19().filter(
        rule,
        labels=("accept", "review"),
        metrics=True,
    )

    assert len(resource.filters) == 1
    assert resource.filters[0].rule is rule
    assert resource.filters[0].labels == ("accept", "review")
    assert resource.filters[0].metrics is True


def test_policy_decisions_bind_every_stage_to_same_pinned_source() -> None:
    resource = module.WMT19(split="train[:2048]")

    bound = module.decisions(
        split=resource.split,
        filter=module.Filter.MODEL_V1,
        max_new_samples=2048,
    )

    assert tuple(view.rule.name for view in bound) == (
        "translation_quality_rules_v2",
        "wmt19_zh_en_model_quality_v1",
    )
    assert tuple(view.input_id for view in bound) == (resource.spec.id, resource.spec.id)
    assert tuple(view.metrics for view in bound) == (False, True)
    assert tuple(view.max_new_samples for view in bound) == (2048, 2048)


def test_filter_rule_rejects_multi_stage_policy() -> None:
    with pytest.raises(ValueError, match="multiple stages"):
        module.filter_rule(module.Filter.MODEL_V1)

    assert module.filter_rule(module.Filter.MODEL_V2).name == module.MODEL_V2_FILTER_RULE


def test_published_policy_rejects_unsupported_language_pair() -> None:
    with pytest.raises(ValueError, match="only defined for zh-en"):
        module.WMT19(source_lang=Lang.DE, target_lang=Lang.EN).with_policy()


def test_resource_rejects_duplicate_and_reserved_load_options() -> None:
    with pytest.raises(ValueError, match="keys must be unique"):
        module.WMT19(load_options=(("download_mode", "first"), ("download_mode", "second")))
    with pytest.raises(ValueError, match="reserve revision"):
        module.WMT19(load_options=(("revision", "other"),))


def _text_pair(source: str, target: str) -> dict[Any, Any]:
    return {
        (Role.SOURCE, Modality.TEXT): TextItem(views={TextView.TEXT: source}),
        (Role.TARGET, Modality.TEXT): TextItem(views={TextView.TEXT: target}),
    }
