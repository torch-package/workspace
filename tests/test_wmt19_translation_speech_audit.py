from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, NoReturn, cast

import pytest
from anydataset.dataset import MapStyleABC
from anydataset.filter import DecisionStatus
from anydataset.store import MaterializationStatus
from anydataset.types import Sample

from scripts.wmt19 import translation_speech_audit as script
from zhuyin.datasets.wmt19 import translations

# pyright: reportPrivateUsage=false


def test_parse_args_accepts_resource_default_cycle_v1_root() -> None:
    defaults = script.parse_args(["status"])
    args = script.parse_args(
        [
            "status",
            "--root",
            "/data/speech",
            "--branch",
            "zh-en",
            "--samples",
            "32",
        ]
    )

    assert defaults.root is None
    assert args.root == Path("/data/speech")
    assert args.branch == "zh-en"
    assert args.samples == 32


def test_status_uses_typed_config_without_execution_options() -> None:
    args = script.parse_args(["status", "--branch", "zh-en"])
    config = script.config_from_args(args)

    assert isinstance(config, script.StatusConfig)
    assert config.resource.branches == ("zh-en",)
    assert not hasattr(args, "device")
    assert not hasattr(args, "batch_size")
    assert not hasattr(args, "num_workers")
    assert not hasattr(args, "reports_dir")


def test_parse_args_uses_profiled_filter_defaults() -> None:
    args = script.parse_args(["audit", "--root", "/data/speech"])
    config = script.config_from_args(args)

    assert isinstance(config, script.AuditConfig)
    assert args.batch_size == 16
    assert args.num_workers == 1
    assert args.prefetch_factor is None


def test_cycle_v1_reader_matches_published_zh_en_input_identity(tmp_path: Path) -> None:
    source = translations(
        root=tmp_path / "translation",
        filter=None,
    ).language("en")
    speech = source.synthesize(
        "qwen",
        root=tmp_path / "speech",
        qwen_lineage="cycle_v1",
    )

    assert speech.dataset_id.endswith(":zh-en")
    assert speech.input_id == (
        "wmt19-translation-speech-v1:"
        "e202cc195c3ebb5017cc42e7aef6b3abc1835aff0ac3459ce4f286571f02c68c"
    )


def test_speech_filter_rule_has_pinned_identity() -> None:
    first = script.speech_filter_rule()
    second = script.speech_filter_rule()

    assert first == second
    assert first.name == script.SPEECH_FILTER_NAME
    assert first.rule_id == script.SPEECH_FILTER_RULE_ID
    assert first.version == script.SPEECH_FILTER_VERSION
    assert first.content_id is not None


def test_translation_decisions_bind_generated_translation_branch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = translations(
        root=tmp_path / "translation",
        filter=None,
    ).language("en")
    captured: dict[str, object] = {}
    expected = object()

    class _Stage:
        def bind(self, **kwargs: object) -> object:
            captured.update(kwargs)
            return expected

    monkeypatch.setattr(script, "_translation_stage", lambda: _Stage())
    monkeypatch.setattr(
        script.WMT19TranslationLanguage,
        "input_id",
        property(lambda _self: "translation"),
    )

    result = script._translation_decisions(source)

    assert result is expected
    factory = captured["dataset_factory"]
    assert isinstance(factory, script._TranslationBranchFactory)
    assert factory.source is source
    assert captured["input_id"] == "translation"
    assert captured["max_new_samples"] == script.TRANSLATION_DECISION_SAMPLES


def test_status_reports_four_layers_without_constructing_evaluator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = script.SpeechDatasetFactory(
        branch="zh-en",
        translation_root=None,
        translation_staging_dir=None,
        speech_root=None,
        split="train",
        samples=3,
    )
    selected = _Dataset(4)
    source = _StatusSource()
    speech = _StatusSpeech()

    def source_factory(_factory: script.SpeechDatasetFactory) -> _StatusSource:
        return source

    def speech_factory(_factory: script.SpeechDatasetFactory) -> _StatusSpeech:
        return speech

    def selected_factory(_factory: script.SpeechDatasetFactory) -> _Dataset:
        return selected

    def translation_decisions(_source: object) -> _StatusDecisions:
        return _StatusDecisions(5, 4, {"accept": 4})

    def audit_decisions(_factory: script.SpeechDatasetFactory) -> _StatusDecisions:
        return _StatusDecisions(3, 2, {"accept": 1, "reject": 1})

    def evaluator(_factory: script.SpeechQualityFactory) -> NoReturn:
        pytest.fail("status constructed the speech evaluator")

    def resolve_status(*_args: object, **_kwargs: object) -> NoReturn:
        pytest.fail("status resolved a runtime")

    monkeypatch.setattr(script.SpeechDatasetFactory, "source", source_factory)
    monkeypatch.setattr(script.SpeechDatasetFactory, "speech", speech_factory)
    monkeypatch.setattr(script.SpeechDatasetFactory, "open_selected", selected_factory)
    monkeypatch.setattr(script, "_translation_decisions", translation_decisions)
    monkeypatch.setattr(script, "_audit_decisions", audit_decisions)
    monkeypatch.setattr(script.SpeechQualityFactory, "__call__", evaluator)
    monkeypatch.setattr(script._runtime, "resolve", resolve_status)

    report = script._status({"zh-en": factory})["zh-en"]

    assert report["translation"] == {
        "expected_samples": 5,
        "completed_samples": 5,
        "sealed": True,
    }
    assert report["speech"] == {
        "expected_samples": 5,
        "completed_samples": 4,
        "sealed": False,
    }
    selection = cast(dict[str, object], report["selection"])
    audit = cast(dict[str, object], report["audit"])
    assert selection["available_samples"] == 4
    assert selection["requested_samples"] == 3
    assert selection["ready"] is True
    assert audit["completed_samples"] == 2
    assert audit["expected_samples"] == 3
    assert audit["complete"] is False
    assert selected.closed is True


def test_audit_resolves_evaluator_once_and_shares_frozen_runtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    factories = {
        "zh-en": _AuditFactory("zh-en"),
        "en-zh": _AuditFactory("en-zh"),
    }
    decisions = {branch: _AuditDecisions() for branch in factories}
    selected_factory = object()
    resolve_calls: list[tuple[str, object]] = []
    bind_calls: list[tuple[str, object]] = []

    def resolve(entry: Any, devices: object, **_kwargs: object) -> SimpleNamespace:
        resolve_calls.append((entry.key, devices))
        return SimpleNamespace(
            devices=("cuda:4",),
            implementations=(selected_factory,),
        )

    def bind(factory: _AuditFactory, *, quality_factory: object) -> _AuditDecisions:
        bind_calls.append((factory.branch, quality_factory))
        return decisions[factory.branch]

    def configured_factories(
        _resource: script.AuditResourceConfig,
    ) -> dict[str, _AuditFactory]:
        return factories

    def summary(_decisions: object) -> dict[str, object]:
        return {}

    def write_json(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(
        script.AuditResourceConfig,
        "factories",
        configured_factories,
    )
    monkeypatch.setattr(script._runtime, "resolve", resolve)
    monkeypatch.setattr(script, "_audit_decisions", bind)
    monkeypatch.setattr(script, "_summary", summary)
    monkeypatch.setattr(script, "write_json", write_json)

    config = script.AuditConfig(
        script.AuditResourceConfig(branches=("zh-en", "en-zh"), samples=1),
        script.AuditOptions(device="auto", reports_dir=tmp_path),
    )
    script.audit(config)

    assert resolve_calls == [("wmt19.translation_speech.audit", "auto")]
    assert bind_calls == [
        ("zh-en", selected_factory),
        ("en-zh", selected_factory),
    ]
    assert all(
        item.produce_calls == [("cuda:4",)]
        for item in decisions.values()
    )


def test_audit_input_identity_includes_branch_and_sample_limit(tmp_path: Path) -> None:
    def factory(branch: str, samples: int) -> script.SpeechDatasetFactory:
        return script.SpeechDatasetFactory(
            branch=branch,
            translation_root=tmp_path / "translation",
            translation_staging_dir=None,
            speech_root=tmp_path / "speech",
            split="train",
            samples=samples,
        )

    zh_en = factory("zh-en", 1_000)
    en_zh = factory("en-zh", 1_000)
    shorter = factory("zh-en", 100)

    assert zh_en.input_id != en_zh.input_id
    assert zh_en.input_id != shorter.input_id


def test_audit_dataset_requires_the_requested_sample_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _Dataset(3)
    factory = script.SpeechDatasetFactory(
        branch="zh-en",
        translation_root=None,
        translation_staging_dir=None,
        speech_root=None,
        split="train",
        samples=4,
    )

    def open_selected(_factory: script.SpeechDatasetFactory) -> _Dataset:
        return dataset

    monkeypatch.setattr(script.SpeechDatasetFactory, "open_selected", open_selected)

    with pytest.raises(
        RuntimeError,
        match="requested 4 samples, but only 3 are available",
    ):
        factory()

    assert dataset.closed is True


def test_ordered_view_keeps_the_exact_requested_prefix() -> None:
    dataset = script.OrderedIndexView(_Dataset(5), (0, 1, 2))

    try:
        assert len(dataset) == 3
        assert dataset.global_index(2) == 2
        with pytest.raises(IndexError):
            dataset[3]
    finally:
        dataset.close()


def test_numeric_summary_rejects_non_finite_metrics() -> None:
    with pytest.raises(ValueError, match="values must be finite"):
        script._numeric_summary((1.0, float("nan")))


def test_nearest_rank_quantile_uses_ceiling_rank() -> None:
    values = (1.0, 2.0, 3.0, 4.0)

    assert script._quantile(values, 0.10) == 1.0
    assert script._quantile(values, 0.50) == 2.0
    assert script._quantile(values, 0.90) == 4.0


class _Dataset(MapStyleABC):
    def __init__(self, samples: int) -> None:
        self.samples = samples
        self.closed = False

    def __len__(self) -> int:
        return self.samples

    def __getitem__(self, index: int) -> Sample:
        if index < 0 or index >= self.samples:
            raise IndexError(index)
        return {}

    def sample_id(self, index: int) -> str:
        if index < 0 or index >= self.samples:
            raise IndexError(index)
        return f"sample-{index}"

    def close(self) -> None:
        self.closed = True


class _StatusSource:
    branch_id = "zh-en"

    def status(self) -> MaterializationStatus:
        return MaterializationStatus(Path("/translation"), 5, 5, True)


class _StatusSpeech:
    input_id = "speech-input"

    def status(self) -> MaterializationStatus:
        return MaterializationStatus(Path("/speech"), 5, 4, False)


class _StatusDecisions:
    def __init__(self, total: int, completed: int, counts: dict[str, int]) -> None:
        self.value = DecisionStatus(total, completed, counts)

    def status(self) -> DecisionStatus:
        return self.value


class _AuditFactory:
    def __init__(self, branch: str) -> None:
        self.branch = branch
        self.input_id = f"audit-{branch}"

    def __call__(self) -> _Dataset:
        return _Dataset(1)


class _AuditDecisions:
    def __init__(self) -> None:
        self.completed = 0
        self.produce_calls: list[tuple[str, ...]] = []

    def status(self) -> DecisionStatus:
        return DecisionStatus(1, self.completed, {"accept": self.completed})

    def produce(self, **kwargs: object) -> DecisionStatus:
        devices = kwargs["device"]
        assert isinstance(devices, tuple)
        self.produce_calls.append(cast(tuple[str, ...], devices))
        self.completed = 1
        return self.status()

    def open(self) -> _Dataset:
        return _Dataset(1)


def test_audit_decision_injects_factory_without_changing_rule_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = script.SpeechDatasetFactory(
        branch="zh-en",
        translation_root=None,
        translation_staging_dir=None,
        speech_root=None,
        split="train",
        samples=1,
    )
    selected = script.SpeechQualityFactory()

    def input_id(_factory: script.SpeechDatasetFactory) -> str:
        return "audit-input"

    monkeypatch.setattr(
        script.SpeechDatasetFactory,
        "input_id",
        property(input_id),
    )

    decisions = script._audit_decisions(factory, quality_factory=selected)
    baseline = script.speech_filter_rule()

    assert decisions.rule.factory is selected
    assert decisions.rule == baseline
