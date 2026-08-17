from __future__ import annotations

from pathlib import Path
from typing import Protocol, cast

import pytest
from anydataset.dataset import MapStyleABC
from anydataset.filter import DecisionStatus
from anydataset.store import MaterializationStatus
from anydataset.types import Sample

from scripts._materialization import FollowOptions
from scripts.wmt19 import translation_speech_audit as script
from scripts.wmt19.translation_speech import (
    TranslationSpeechConfig,
)

# pyright: reportPrivateUsage=false


class _SpeechResource(Protocol):
    provider: str


def _resource_value(
    _resource: TranslationSpeechConfig,
    _speech: _SpeechResource,
) -> dict[str, object]:
    return {"provider": "qwen"}


def _resource_id(
    _resource: TranslationSpeechConfig,
    _speech: _SpeechResource,
) -> str:
    return "qwen-quality-identity"


def test_parse_args_uses_provider_neutral_resource_defaults() -> None:
    defaults = script.parse_args(["status"])
    args = script.parse_args(
        [
            "status",
            "--speech-root",
            "/data/speech",
            "--branch",
            "zh-en",
            "--provider",
            "qwen",
            "--qwen-lineage",
            "cycle_v1",
            "--samples",
            "32",
        ]
    )

    assert defaults.provider == "cosyvoice3"
    assert defaults.speech_root is None
    assert args.speech_root == Path("/data/speech")
    assert args.branch == "zh-en"
    assert args.provider == "qwen"
    assert args.qwen_lineage == "cycle_v1"
    assert args.samples == 32


def test_status_uses_typed_config_without_execution_options() -> None:
    args = script.parse_args(["status", "--branch", "zh-en"])
    config = script.config_from_args(args)

    assert isinstance(config, script.StatusConfig)
    assert config.resource.branches == ("zh-en",)
    assert config.resource.resources[0].provider == "cosyvoice3"
    assert not hasattr(args, "device")
    assert not hasattr(args, "batch_size")
    assert not hasattr(args, "num_workers")
    assert not hasattr(args, "reports_dir")


def test_parse_args_uses_profiled_filter_defaults() -> None:
    args = script.parse_args(["audit", "--speech-root", "/data/speech"])
    config = script.config_from_args(args)

    assert isinstance(config, script.AuditConfig)
    assert args.batch_size == 16
    assert args.num_workers == 1
    assert args.prefetch_factor is None


def test_follow_has_explicit_growth_policy_without_a_fixed_sample_budget() -> None:
    args = script.parse_args(
        [
            "follow",
            "--branch",
            "zh-en",
            "--provider",
            "qwen",
            "--poll-interval",
            "2.5",
            "--recent-events",
            "3",
            "--max-new-samples",
            "2000",
        ]
    )
    config = script.config_from_args(args)

    assert isinstance(config, script.FollowConfig)
    assert not hasattr(args, "samples")
    assert config.follow == FollowOptions(
        max_new_samples=2_000,
        poll_interval=2.5,
        recent_events=3,
    )


def test_follow_requires_one_explicit_branch() -> None:
    with pytest.raises(SystemExit):
        script.parse_args(["follow", "--provider", "qwen"])
    with pytest.raises(SystemExit):
        script.parse_args(["follow", "--branch", "both", "--provider", "qwen"])


def test_explicit_qwen_audit_matches_published_zh_en_input_identity(tmp_path: Path) -> None:
    config = script.config_from_args(
        script.parse_args(
            [
                "status",
                "--branch",
                "zh-en",
                "--provider",
                "qwen",
                "--qwen-lineage",
                "cycle_v1",
                "--translation-root",
                str(tmp_path / "translation"),
                "--speech-root",
                str(tmp_path / "speech"),
            ]
        )
    )

    assert isinstance(config, script.StatusConfig)
    speech = config.resource.factories()["zh-en"].speech()
    assert speech.dataset_id.endswith(":zh-en")
    assert speech.input_id == (
        "wmt19-translation-speech-v1:"
        "e202cc195c3ebb5017cc42e7aef6b3abc1835aff0ac3459ce4f286571f02c68c"
    )


def test_status_reports_four_layers_without_constructing_evaluator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = script.SpeechDatasetFactory(
        TranslationSpeechConfig(branch="zh-en", provider="qwen"),
    )
    source = _StatusSource()
    speech = _StatusSpeech()

    def source_factory(_factory: script.SpeechDatasetFactory) -> _StatusSource:
        return source

    def speech_factory(_factory: script.SpeechDatasetFactory) -> _StatusSpeech:
        return speech

    def audit_decisions(_factory: script.SpeechDatasetFactory) -> _StatusDecisions:
        return _StatusDecisions(4, 2, {"accept": 1, "reject": 1})

    monkeypatch.setattr(script.SpeechDatasetFactory, "source", source_factory)
    monkeypatch.setattr(script.SpeechDatasetFactory, "speech", speech_factory)
    monkeypatch.setattr(script, "_audit_decisions", audit_decisions)

    report = script._status({"zh-en": factory}, samples=3)["zh-en"]

    assert report["translation"] == {
        "expected_samples": 5,
        "completed_samples": 5,
        "sealed": True,
    }
    assert report["speech"] == {
        "output_dir": "/speech",
        "provider": "qwen",
        "qwen_lineage": "cycle_v1",
        "load_vllm": False,
        "max_concurrency": 1,
        "speaker_ids": ["vivian", "ryan"],
        "status": {
            "expected_samples": 5,
            "completed_samples": 4,
            "sealed": False,
        },
    }
    selection = cast(dict[str, object], report["selection"])
    audit = cast(dict[str, object], report["audit"])
    assert selection["available_samples"] == 4
    assert selection["requested_samples"] == 3
    assert selection["ready"] is True
    assert audit["completed_samples"] == 2
    assert audit["expected_samples"] == 3
    assert audit["complete"] is False


def test_audit_resolves_devices_once_for_all_branches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    factories = {
        "zh-en": _AuditFactory("zh-en"),
        "en-zh": _AuditFactory("en-zh"),
    }
    decisions = {branch: _AuditDecisions() for branch in factories}
    device_calls: list[object] = []
    bind_calls: list[str] = []

    def resolve_devices(devices: object) -> tuple[str, ...]:
        device_calls.append(devices)
        return ("cuda:4",)

    def bind(factory: _AuditFactory) -> _AuditDecisions:
        bind_calls.append(factory.branch)
        return decisions[factory.branch]

    def configured_factories(
        _resource: script.AuditResourceConfig,
    ) -> dict[str, _AuditFactory]:
        return factories

    def summary(_decisions: object, **_kwargs: object) -> dict[str, object]:
        return {}

    def write_json(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(
        script.AuditResourceConfig,
        "factories",
        configured_factories,
    )
    monkeypatch.setattr(script, "resolve_devices", resolve_devices)
    monkeypatch.setattr(script, "_audit_decisions", bind)
    monkeypatch.setattr(script, "_summary", summary)
    monkeypatch.setattr(script, "write_json", write_json)
    monkeypatch.setattr(
        script,
        "resource_value",
        _resource_value,
    )
    monkeypatch.setattr(
        script,
        "resource_id",
        _resource_id,
    )

    config = script.AuditConfig(
        _audit_resource("zh-en", "en-zh"),
        script.AuditOptions(device="auto", reports_dir=tmp_path),
        samples=1,
    )
    script.audit(config)

    assert device_calls == ["auto"]
    assert bind_calls == ["zh-en", "en-zh"]
    assert all(item.produce_calls == [("cuda:4",)] for item in decisions.values())


def test_audit_input_identity_excludes_the_execution_budget(tmp_path: Path) -> None:
    def factory(branch: str) -> script.SpeechDatasetFactory:
        return script.SpeechDatasetFactory(
            TranslationSpeechConfig(
                branch=branch,
                provider="qwen",
                translation_root=tmp_path / "translation",
                speech_root=tmp_path / "speech",
                qwen_lineage="cycle_v1",
            ),
        )

    zh_en = factory("zh-en")
    en_zh = factory("en-zh")
    shorter = factory("zh-en")

    assert zh_en.input_id != en_zh.input_id
    assert zh_en.input_id == shorter.input_id


def test_audit_resource_id_ignores_speech_root() -> None:
    speech = _StatusSpeech()
    first = TranslationSpeechConfig(
        branch="zh-en",
        provider="qwen",
        speech_root=Path("/speech-a"),
    )
    second = TranslationSpeechConfig(
        branch="zh-en",
        provider="qwen",
        speech_root=Path("/speech-b"),
    )

    assert script.resource_id(first, speech) == script.resource_id(second, speech)


def test_audit_samples_target_a_prefix_without_waiting_for_full_catalog(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    factory = _AuditFactory("zh-en", samples=2)
    decisions = _BudgetDecisions(total=5, step=2)
    summary_calls: list[int | None] = []

    def configured_factories(
        _resource: script.AuditResourceConfig,
    ) -> dict[str, _AuditFactory]:
        return {"zh-en": factory}

    def bind(_factory: _AuditFactory) -> _BudgetDecisions:
        return decisions

    def summary(_decisions: object, *, max_samples: int | None = None) -> dict[str, object]:
        summary_calls.append(max_samples)
        return {}

    monkeypatch.setattr(script.AuditResourceConfig, "factories", configured_factories)
    monkeypatch.setattr(script, "_audit_decisions", bind)
    monkeypatch.setattr(script, "_summary", summary)

    def resolve_devices(_devices: object) -> tuple[str, ...]:
        return ("cuda:0",)

    def write_json(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(script, "resolve_devices", resolve_devices)
    monkeypatch.setattr(script, "write_json", write_json)
    monkeypatch.setattr(
        script,
        "resource_value",
        _resource_value,
    )
    monkeypatch.setattr(
        script,
        "resource_id",
        _resource_id,
    )

    report = script.audit(
        script.AuditConfig(
            _audit_resource("zh-en"),
            script.AuditOptions(device="auto", reports_dir=tmp_path),
            samples=2,
        )
    )

    assert decisions.produce_calls == 1
    assert summary_calls == [2]
    branch = cast(dict[str, object], cast(dict[str, object], report["branches"])["zh-en"])
    assert branch["requested_samples"] == 2


def test_audit_prefix_target_allows_fixed_window_overproduction(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    factory = _AuditFactory("zh-en", samples=2)
    decisions = _BudgetDecisions(total=2_000, step=1_000)

    def configured_factories(
        _resource: script.AuditResourceConfig,
    ) -> dict[str, _AuditFactory]:
        return {"zh-en": factory}

    def bind(_factory: _AuditFactory) -> _BudgetDecisions:
        return decisions

    def summary(_decisions: object, *, max_samples: int | None = None) -> dict[str, object]:
        assert max_samples == 2
        return {}

    def resolve_devices(_devices: object) -> tuple[str, ...]:
        return ("cuda:0",)

    def write_json(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(script.AuditResourceConfig, "factories", configured_factories)
    monkeypatch.setattr(script, "_audit_decisions", bind)
    monkeypatch.setattr(script, "_summary", summary)
    monkeypatch.setattr(script, "resolve_devices", resolve_devices)
    monkeypatch.setattr(script, "write_json", write_json)
    monkeypatch.setattr(
        script,
        "resource_value",
        _resource_value,
    )
    monkeypatch.setattr(
        script,
        "resource_id",
        _resource_id,
    )

    report = script.audit(
        script.AuditConfig(
            _audit_resource("zh-en"),
            script.AuditOptions(device="auto", reports_dir=tmp_path),
            samples=2,
        )
    )

    branch = cast(dict[str, object], cast(dict[str, object], report["branches"])["zh-en"])
    assert decisions.produce_calls == 1
    assert branch["requested_samples"] == 2
    assert branch["completed_samples"] == 1_000


def test_audit_delegates_to_the_resource_quality_decisions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = script.SpeechDatasetFactory(
        TranslationSpeechConfig(branch="zh-en", provider="qwen"),
    )
    expected = object()

    class _Speech:
        @staticmethod
        def quality_decisions(_profile: object) -> object:
            return expected

    def speech(_self: script.SpeechDatasetFactory) -> _Speech:
        return _Speech()

    monkeypatch.setattr(script.SpeechDatasetFactory, "speech", speech)

    assert script._audit_decisions(factory) is expected


def test_follow_waits_for_and_publishes_new_upstream_samples(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    speech = _GrowingSpeech(total=2)
    factory = _FollowFactory(speech)
    decisions = _GrowingDecisions(speech)
    events: list[dict[str, object]] = []
    sleeps: list[float] = []
    summary_samples: list[int | None] = []

    def configured_factories(
        _resource: script.AuditResourceConfig,
    ) -> dict[str, _FollowFactory]:
        return {"zh-en": factory}

    def wait(seconds: float) -> None:
        sleeps.append(seconds)
        speech.total = 3
        speech.sealed = True

    def summary(_decisions: object, *, max_samples: int | None = None) -> dict[str, object]:
        summary_samples.append(max_samples)
        return {}

    def bind(_factory: _FollowFactory) -> _GrowingDecisions:
        return decisions

    def resolve_devices(_device: object) -> tuple[str, ...]:
        return ("cuda:0",)

    def write_json(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(script.AuditResourceConfig, "factories", configured_factories)
    monkeypatch.setattr(script, "_audit_decisions", bind)
    monkeypatch.setattr(script, "_summary", summary)
    monkeypatch.setattr(script, "_event", events.append)
    monkeypatch.setattr(script, "resolve_devices", resolve_devices)
    monkeypatch.setattr(script, "resource_value", _resource_value)
    monkeypatch.setattr(script, "resource_id", _resource_id)
    monkeypatch.setattr(script, "write_json", write_json)

    report = script.follow(
        script.FollowConfig(
            _audit_resource("zh-en"),
            script.AuditOptions(device="auto", reports_dir=tmp_path),
            FollowOptions(poll_interval=0.25, recent_events=2),
        ),
        clock=lambda: 10.0,
        sleep=wait,
    )

    assert decisions.produce_calls == 2
    assert sleeps == [0.25]
    assert summary_samples == [3]
    assert report["published_samples"] == 3
    assert report["iterations"] == 3
    assert len(cast(list[object], report["recent_events"])) == 2
    assert events[-1]["sealed"] is True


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
    provider = "qwen"
    output_dir = Path("/speech")
    resolved_qwen_lineage = "cycle_v1"
    input_id = "speech-input"
    quality_input_id = "quality-input"

    def status(self) -> MaterializationStatus:
        return MaterializationStatus(Path("/speech"), 5, 4, False)


class _StatusDecisions:
    def __init__(self, total: int, completed: int, counts: dict[str, int]) -> None:
        self.value = DecisionStatus(total, completed, counts)

    def status(self) -> DecisionStatus:
        return self.value


class _AuditFactory:
    def __init__(self, branch: str, *, samples: int = 1) -> None:
        self.branch = branch
        self.samples = samples
        self.input_id = f"audit-{branch}"
        self.resource = TranslationSpeechConfig(
            branch=branch,
            provider="qwen",
            qwen_lineage="cycle_v1",
        )

    def speech(self) -> _StatusSpeech:
        return _StatusSpeech()

    def source(self) -> _StatusSource:
        return _StatusSource()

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


class _BudgetDecisions:
    def __init__(self, *, total: int, step: int) -> None:
        self.total = total
        self.step = step
        self.completed = 0
        self.produce_calls = 0

    def status(self) -> DecisionStatus:
        return DecisionStatus(self.total, self.completed, {"accept": self.completed})

    def produce(self, **_kwargs: object) -> DecisionStatus:
        self.produce_calls += 1
        self.completed = min(self.total, self.completed + self.step)
        return self.status()

    def open(self) -> _Dataset:
        return _Dataset(self.completed)


class _GrowingSpeech:
    provider = "qwen"
    output_dir = Path("/speech")
    resolved_qwen_lineage = "cycle_v1"
    input_id = "speech-input"
    quality_input_id = "quality-input"

    def __init__(self, *, total: int) -> None:
        self.total = total
        self.sealed = False

    def status(self) -> MaterializationStatus:
        return MaterializationStatus(
            self.output_dir,
            self.total if self.sealed else None,
            self.total,
            self.sealed,
        )


class _FollowFactory:
    branch = "zh-en"
    input_id = "quality-input"
    resource = TranslationSpeechConfig(
        branch="zh-en",
        provider="qwen",
        qwen_lineage="cycle_v1",
    )

    def __init__(self, speech: _GrowingSpeech) -> None:
        self._speech = speech

    def speech(self) -> _GrowingSpeech:
        return self._speech


class _GrowingDecisions:
    def __init__(self, speech: _GrowingSpeech) -> None:
        self.speech = speech
        self.completed = 0
        self.produce_calls = 0

    def status(self) -> DecisionStatus:
        return DecisionStatus(
            self.speech.total,
            self.completed,
            {"accept": self.completed},
        )

    def produce(self, **_kwargs: object) -> DecisionStatus:
        self.produce_calls += 1
        self.completed = self.speech.total
        return self.status()


def _audit_resource(*branches: str) -> script.AuditResourceConfig:
    return script.AuditResourceConfig(
        tuple(
            TranslationSpeechConfig(
                branch=branch,
                provider="qwen",
                qwen_lineage="cycle_v1",
            )
            for branch in branches
        ),
    )
