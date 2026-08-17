from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from anydataset.store import MaterializationStatus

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


@pytest.mark.parametrize("tokenizer", ["bicodec", "dac", "glm4", "longcat"])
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


def test_produce_defaults_to_both_translation_directions() -> None:
    config = script.config_from_args(
        script.parse_args(
            [
                "produce",
                "--provider",
                "qwen",
                "--tokenizer",
                "bicodec",
                "--once",
            ]
        )
    )

    assert isinstance(config, script.TokenizerProduceConfig)
    assert tuple(resource.branch for resource in config.resources) == (
        "zh-en",
        "en-zh",
    )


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
    token_before = MaterializationStatus(Path("tokens"), 3, 0, False)
    produce_options: list[dict[str, object]] = []
    service_options: list[tuple[str, object]] = []
    views: dict[str, FakeView] = {}

    class FakeView:
        def __init__(self) -> None:
            self.current = token_before

        def status(self) -> MaterializationStatus:
            return self.current

    @contextmanager
    def fake_service(name: str, device: object) -> Iterator[SimpleNamespace]:
        service_options.append((name, device))
        yield SimpleNamespace()

    def fake_produce(view: FakeView, _service: object, **kwargs: object) -> MaterializationStatus:
        produce_options.append(kwargs)
        samples = cast(int, kwargs["max_new_samples"])
        view.current = MaterializationStatus(Path("tokens"), 3, samples, samples == 3)
        return view.current

    class FakeSpeech:
        provider = "qwen"
        output_dir = Path("speech")
        resolved_qwen_lineage = "cycle_v1"

        def __init__(self, branch: str) -> None:
            self.branch = branch

        @staticmethod
        def status() -> MaterializationStatus:
            return speech_status

        @staticmethod
        def selection_status() -> MaterializationStatus:
            return speech_status

        def tokenize(self, _tokenizer: str, *, root: Path | None = None) -> FakeView:
            assert root is None
            return views[self.branch]

    for branch in ("zh-en", "en-zh"):
        views[branch] = FakeView()
    monkeypatch.setattr(
        script.TranslationSpeechConfig,
        "resources",
        lambda self: (SimpleNamespace(), FakeSpeech(self.branch)),
    )
    monkeypatch.setattr(script, "audio_tokenizer_service", fake_service)
    monkeypatch.setattr(script, "produce_audio_tokens", fake_produce)
    config = script.config_from_args(
        script.parse_args(
            [
                "produce",
                "--provider",
                "qwen",
                "--tokenizer",
                "longcat",
                "--devices",
                "cuda:0",
                "cuda:1",
                "--once",
            ]
        )
    )
    assert isinstance(config, script.TokenizerProduceConfig)

    report = script.produce(config)

    assert service_options == [("longcat", ("cuda:0", "cuda:1"))]
    assert [options["max_new_samples"] for options in produce_options] == [3, 3]
    branches = cast(dict[str, dict[str, object]], report["branches"])
    speech_value = cast(dict[str, object], branches["zh-en"]["speech"])
    tokenizer_value = cast(dict[str, object], report["tokenizer"])
    assert speech_value["qwen_lineage"] == "cycle_v1"
    recent_events = cast(list[dict[str, Any]], report["recent_events"])
    assert {event["target"] for event in recent_events} == {"zh-en", "en-zh"}
    assert recent_events[0]["upstream"]["completed_samples"] == 3
    assert tokenizer_value["name"] == "longcat"
    assert str(tokenizer_value["provider_id"]).startswith("audio-tokenizer-v1:")
    assert tokenizer_value["output_view"] == "longcat"


def test_status_reports_physical_token_coverage_without_quality_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    speech_status = MaterializationStatus(Path("speech"), 3, 3, True)
    token_status = MaterializationStatus(Path("tokens"), 3, 3, True)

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
            return speech_status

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
    assert speech_value["completed_samples"] == 3
    assert token_value["completed_samples"] == 3
    assert "quality_gate" not in report
