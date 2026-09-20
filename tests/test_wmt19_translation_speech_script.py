from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from anydataset.dataset import CostBatching
from anydataset.store import MaterializationStatus

from scripts._materialization import FollowOptions
from scripts.wmt19 import translation_speech as script


def test_status_uses_typed_subcommand_without_production_arguments() -> None:
    args = script.parse_args(
        [
            "status",
            "--branch",
            "zh-en",
            "--provider",
            "qwen",
        ]
    )
    config = script.config_from_args(args)

    assert isinstance(config, script.SpeechStatusConfig)
    assert config.resource.direction().target_language.value == "en"
    assert not hasattr(args, "device")
    assert not hasattr(args, "batch_size")
    assert not hasattr(args, "cache_dir")


@pytest.mark.parametrize(
    ("provider", "extra", "expected"),
    [
        ("cosyvoice2", [], {"reference_seconds": 3.0}),
        ("cosyvoice3", [], {"reference_seconds": 3.0}),
        ("moss", [], {"reference_seconds": 3.0}),
        (
            "spark",
            ["--reference-audio", "/tmp/reference.wav", "--reference-text", "hello"],
            {"reference_seconds": None},
        ),
        (
            "qwen",
            ["--qwen-lineage", "random_v2", "--speaker-seed", "7"],
            {"qwen_lineage": "random_v2", "speaker_seed": 7},
        ),
    ],
)
def test_all_speech_providers_build_provider_neutral_resource_config(
    provider: str,
    extra: list[str],
    expected: dict[str, object],
) -> None:
    config = script.config_from_args(
        script.parse_args(["status", "--branch", "en-zh", "--provider", provider, *extra])
    )

    assert isinstance(config, script.SpeechStatusConfig)
    assert config.resource.provider == provider
    for name, value in expected.items():
        assert getattr(config.resource, name) == value


def test_produce_defaults_to_auto_and_shared_follow_policy(tmp_path: Path) -> None:
    config = script.config_from_args(
        script.parse_args(
            [
                "produce",
                "--branch",
                "zh-en",
                "--provider",
                "qwen",
                "--max-batch-memory",
                "768",
                "--planning-window",
                "64",
                "--cache-dir",
                str(tmp_path / "cache"),
                "--recent-events",
                "3",
            ]
        )
    )

    assert isinstance(config, script.SpeechProduceConfig)
    assert config.options.device == "auto"
    assert config.options.follow == FollowOptions(poll_interval=30.0, recent_events=3)
    assert config.options.cost_batching == CostBatching(planning_window=64)
    assert config.options.cache_dir == tmp_path / "cache"


@pytest.mark.parametrize(
    ("device_args", "expected"),
    [
        ([], "auto"),
        (["--device", "cuda:2"], "cuda:2"),
        (["--devices", "cuda:0", "cuda:1"], ("cuda:0", "cuda:1")),
    ],
)
def test_produce_supports_auto_single_and_multi_device(
    device_args: list[str],
    expected: str | tuple[str, ...],
) -> None:
    config = script.config_from_args(
        script.parse_args(
            [
                "produce",
                "--branch",
                "zh-en",
                "--provider",
                "qwen",
                *device_args,
            ]
        )
    )

    assert isinstance(config, script.SpeechProduceConfig)
    assert config.options.device == expected


def test_non_qwen_cost_budget_is_rejected() -> None:
    args = script.parse_args(
        [
            "produce",
            "--branch",
            "zh-en",
            "--provider",
            "moss",
            "--max-batch-memory",
            "100",
        ]
    )

    with pytest.raises(ValueError, match="only supported by the Qwen"):
        script.config_from_args(args)


def test_production_rejects_cpu_but_status_does_not_parse_device() -> None:
    with pytest.raises(SystemExit):
        script.parse_args(
            [
                "produce",
                "--branch",
                "zh-en",
                "--provider",
                "qwen",
                "--device",
                "cpu",
            ]
        )

    with pytest.raises(SystemExit):
        script.parse_args(
            [
                "produce",
                "--branch",
                "zh-en",
                "--provider",
                "qwen",
                "--devices",
                "auto",
                "cuda:1",
            ]
        )

    with pytest.raises(SystemExit):
        script.parse_args(
            [
                "produce",
                "--branch",
                "zh-en",
                "--provider",
                "qwen",
                "--devices",
                "cuda:0",
                "cpu",
            ]
        )


def test_positive_float_parser_rejects_non_finite_values() -> None:
    with pytest.raises(SystemExit):
        script.parse_args(
            [
                "produce",
                "--branch",
                "zh-en",
                "--reference-seconds",
                "nan",
            ]
        )
    with pytest.raises(SystemExit):
        script.parse_args(
            [
                "status",
                "--branch",
                "zh-en",
                "--provider",
                "qwen",
                "--device",
                "auto",
            ]
        )


@pytest.mark.parametrize("value", ["-0.1", "nan", "inf"])
def test_non_negative_float_parser_rejects_invalid_padding_ratio(value: str) -> None:
    with pytest.raises(SystemExit):
        script.parse_args(
            [
                "produce",
                "--branch",
                "zh-en",
                "--max-padding-ratio",
                value,
            ]
        )


def test_status_never_loads_prompt_estimator(monkeypatch: pytest.MonkeyPatch) -> None:
    translation_status = MaterializationStatus(Path("translation"), 8, 5, False)
    speech_status = MaterializationStatus(Path("speech"), 8, 4, False)
    prompt_calls = 0

    class FakeSpeech:
        input_id = "test-input"
        provider = "qwen"
        output_dir = Path("speech")
        resolved_qwen_lineage = "cycle_v1"

        def status(self) -> MaterializationStatus:
            return speech_status

        def prompt_costs(self, **_kwargs: object) -> object:
            nonlocal prompt_calls
            prompt_calls += 1
            return object()

    resource = script.TranslationSpeechConfig(branch="zh-en", provider="qwen")
    monkeypatch.setattr(
        script.TranslationSpeechConfig,
        "resources",
        lambda _self: (SimpleNamespace(status=lambda: translation_status), FakeSpeech()),
    )

    report = script.status(script.SpeechStatusConfig(resource))

    speech_status_value = cast(dict[str, object], report["speech_status"])
    speech_value = cast(dict[str, object], report["speech"])
    assert speech_status_value["completed_samples"] == 4
    assert speech_value["qwen_lineage"] == "cycle_v1"
    assert prompt_calls == 0


def test_produce_uses_resource_cost_factory_and_resolved_lineage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    translation_status = MaterializationStatus(Path("translation"), 3, 3, True)
    upstream = MaterializationStatus(Path("translation"), 2, 2, True)
    before = MaterializationStatus(Path("speech"), 2, 0, False)
    after = MaterializationStatus(Path("speech"), 2, 2, True)
    prompt_options: list[dict[str, object]] = []
    produce_options: list[dict[str, object]] = []

    class Cost:
        identity = "qwen-cost-v1:test"

    class FakeSpeech:
        input_id = "test-input"
        provider = "qwen"
        output_dir = Path("speech")
        resolved_qwen_lineage = "cycle_v1"

        def __init__(self) -> None:
            self.current = before

        def status(self) -> MaterializationStatus:
            return self.current

        def production_input_status(self) -> MaterializationStatus:
            return upstream

        def prompt_costs(self, **kwargs: object) -> Cost:
            prompt_options.append(kwargs)
            return Cost()

        def produce(self, **kwargs: object) -> MaterializationStatus:
            produce_options.append(kwargs)
            self.current = after
            return after

    speech = FakeSpeech()
    resource = script.TranslationSpeechConfig(branch="zh-en", provider="qwen")
    monkeypatch.setattr(
        script.TranslationSpeechConfig,
        "resources",
        lambda _self: (SimpleNamespace(status=lambda: translation_status), speech),
    )
    config = script.SpeechProduceConfig(
        resource,
        script.SpeechProduceOptions(
            max_batch_memory=512,
            follow=FollowOptions(once=True),
        ),
    )

    from scripts.wmt19.costs import PromptCostPlan
    monkeypatch.setattr(
        script, "read_costs",
        lambda path, *, input_id, estimator_id: PromptCostPlan(input_id, estimator_id, (10, 20)),
    )
    report = script.produce(config)

    assert prompt_options == [{"cache_dir": None, "local_files_only": True}]
    assert cast(Any, produce_options[0]["costs"]).identity == "qwen-cost-v1:test"
    assert produce_options[0]["max_new_samples"] == 2
    recent = cast(list[dict[str, Any]], report["recent_events"])
    assert recent[0]["upstream"]["completed_samples"] == 2
    speech_value = cast(dict[str, object], report["speech"])
    assert speech_value["qwen_lineage"] == "cycle_v1"
    assert report["cost_estimator_id"] == "qwen-cost-v1:test"


def test_resource_report_omits_qwen_fields_for_other_providers() -> None:
    config = script.TranslationSpeechConfig(
        branch="zh-en",
        provider="spark",
        reference_audio=Path("reference.wav"),
        reference_text="hello",
        reference_id="spark-reference-v1",
    )
    speech = SimpleNamespace(
        provider="spark",
        output_dir=Path("speech"),
        resolved_qwen_lineage=None,
    )

    value = script.resource_value(
        config,
        cast(script.SpeechReportResource, speech),
    )

    assert value == {
        "output_dir": "speech",
        "provider": "spark",
        "reference_audio": "reference.wav",
        "reference_id": "spark-reference-v1",
        "reference_text": "hello",
    }
