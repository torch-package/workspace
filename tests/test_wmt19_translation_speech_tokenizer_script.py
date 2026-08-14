from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from anydataset.filter import DecisionStatus
from anydataset.store import MaterializationStatus

from scripts._materialization import FollowOptions
from scripts.wmt19 import translation_speech_tokenizer as script


@pytest.mark.parametrize("provider", ["cosyvoice2", "cosyvoice3", "qwen", "moss"])
def test_status_supports_all_reference_free_provider_configs(provider: str) -> None:
    config = script.config_from_args(
        script.parse_args(
            [
                "status",
                "--branch",
                "zh-en",
                "--provider",
                provider,
                "--tokenizer",
                "bicodec",
            ]
        )
    )

    assert isinstance(config, script.TokenizerStatusConfig)
    assert config.resource.provider == provider


def test_status_supports_spark_and_has_no_production_arguments() -> None:
    args = script.parse_args(
        [
            "status",
            "--branch",
            "en-zh",
            "--provider",
            "spark",
            "--reference-audio",
            "/tmp/reference.wav",
            "--reference-text",
            "hello",
            "--tokenizer",
            "longcat",
        ]
    )
    config = script.config_from_args(args)

    assert isinstance(config, script.TokenizerStatusConfig)
    assert config.tokenizer == "longcat"
    assert not hasattr(args, "device")
    assert not hasattr(args, "batch_size")
    assert not hasattr(args, "poll_interval")


@pytest.mark.parametrize("tokenizer", ["bicodec", "glm4", "longcat"])
def test_all_pinned_tokenizers_use_neutral_batch_default(tokenizer: str) -> None:
    config = script.config_from_args(
        script.parse_args(
            [
                "produce",
                "--branch",
                "zh-en",
                "--provider",
                "qwen",
                "--tokenizer",
                tokenizer,
                "--once",
            ]
        )
    )

    assert isinstance(config, script.TokenizerProduceConfig)
    assert config.options.batch_size == 1
    assert config.options.device == "auto"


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
                "--tokenizer",
                "glm4",
                *device_args,
            ]
        )
    )

    assert isinstance(config, script.TokenizerProduceConfig)
    assert config.options.device == expected


def test_produce_rejects_cpu_device() -> None:
    with pytest.raises(SystemExit):
        script.parse_args(
            [
                "produce",
                "--branch",
                "zh-en",
                "--provider",
                "qwen",
                "--tokenizer",
                "glm4",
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
                "--tokenizer",
                "longcat",
                "--devices",
                "auto",
                "cuda:1",
            ]
        )


def test_produce_reports_provider_lineage_and_tokenizer_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    speech_status = MaterializationStatus(Path("speech"), 3, 3, True)
    selected_speech_status = MaterializationStatus(Path("speech"), 2, 2, True)
    token_before = MaterializationStatus(Path("tokens"), 2, 0, False)
    token_after = MaterializationStatus(Path("tokens"), 2, 2, True)
    quality_status = DecisionStatus(3, 3, {"accept": 2, "reject": 1})
    produce_options: list[dict[str, object]] = []

    class FakeView:
        def __init__(self) -> None:
            self.current = token_before

        def status(self) -> MaterializationStatus:
            return self.current

        def produce(self, **kwargs: object) -> MaterializationStatus:
            produce_options.append(kwargs)
            self.current = token_after
            return token_after

    view = FakeView()

    class FakeSpeech:
        provider = "qwen"
        output_dir = Path("speech")
        resolved_qwen_lineage = "cycle_v1"

        @staticmethod
        def status() -> MaterializationStatus:
            return speech_status

        @staticmethod
        def selection_status() -> MaterializationStatus:
            return selected_speech_status

        def quality(self) -> FakeSpeech:
            return self

        @staticmethod
        def quality_decisions() -> SimpleNamespace:
            return SimpleNamespace(status=lambda: quality_status)

        @staticmethod
        def tokenize(_tokenizer: str, *, root: Path | None = None) -> FakeView:
            assert root is None
            return view

    resource = script.TranslationSpeechConfig(branch="zh-en", provider="qwen")
    monkeypatch.setattr(
        script.TranslationSpeechConfig,
        "resources",
        lambda _self: (SimpleNamespace(), FakeSpeech()),
    )
    config = script.TokenizerProduceConfig(
        resource,
        "longcat",
        None,
        script.TokenizerProduceOptions(
            device=("cuda:0", "cuda:1"),
            follow=FollowOptions(once=True),
        ),
    )

    report = script.produce(config)

    assert produce_options[0]["device"] == ("cuda:0", "cuda:1")
    assert produce_options[0]["max_new_samples"] == 2
    speech_value = cast(dict[str, object], report["speech"])
    tokenizer_value = cast(dict[str, object], report["tokenizer"])
    quality_value = cast(dict[str, object], report["quality_gate"])
    assert speech_value["qwen_lineage"] == "cycle_v1"
    assert quality_value["completed_samples"] == 3
    assert quality_value["counts"] == {"accept": 2, "reject": 1}
    recent_events = cast(list[dict[str, Any]], report["recent_events"])
    assert recent_events[0]["upstream"]["completed_samples"] == 2
    assert tokenizer_value["name"] == "longcat"
    assert str(tokenizer_value["provider_id"]).startswith("audio-tokenizer-v1:")
    assert tokenizer_value["output_view"] == "longcat"


def test_status_reports_quality_selected_physical_token_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    speech_status = MaterializationStatus(Path("speech"), 3, 3, True)
    selected_speech_status = MaterializationStatus(Path("speech"), 2, 2, True)
    token_status = MaterializationStatus(Path("tokens"), 2, 2, True)
    quality_status = DecisionStatus(3, 3, {"accept": 2, "reject": 1})

    class FakeView:
        @staticmethod
        def status() -> MaterializationStatus:
            return token_status

    class FakeSpeech:
        provider = "qwen"
        output_dir = Path("speech")
        resolved_qwen_lineage = "cycle_v1"

        @staticmethod
        def status() -> MaterializationStatus:
            return speech_status

        @staticmethod
        def selection_status() -> MaterializationStatus:
            return selected_speech_status

        def quality(self) -> FakeSpeech:
            return self

        @staticmethod
        def quality_decisions() -> SimpleNamespace:
            return SimpleNamespace(status=lambda: quality_status)

        @staticmethod
        def tokenize(_tokenizer: str, *, root: Path | None = None) -> FakeView:
            assert root is None
            return FakeView()

    resource = script.TranslationSpeechConfig(branch="zh-en", provider="qwen")
    monkeypatch.setattr(
        script.TranslationSpeechConfig,
        "resources",
        lambda _self: (SimpleNamespace(), FakeSpeech()),
    )

    report = script.status(script.TokenizerStatusConfig(resource, "longcat"))

    speech_value = cast(dict[str, object], report["speech_status"])
    token_value = cast(dict[str, object], report["tokenizer_status"])
    quality_value = cast(dict[str, object], report["quality_gate"])
    assert speech_value["completed_samples"] == 3
    assert token_value["completed_samples"] == 2
    assert quality_value["counts"] == {"accept": 2, "reject": 1}
