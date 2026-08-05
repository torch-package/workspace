from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, ClassVar, cast

import pytest
import torch
from anydataset.filter import FilterDecision
from anydataset.filter.cache.storage import PartitionWriter
from anydataset.store import DatasetWriter
from anydataset.types import AudioItem, AudioView, Modality, Role, TextItem, TextView

from scripts.wmt19_tts import filter_speech as speech_filter
from scripts.wmt19_tts import filter_speech_translation as speech_translation_filter
from scripts.wmt19_tts import filter_translation as translation_filter
from zhuyin.datasets import _wmt19_tts_selection as selection_artifact


class FakeApplyReport:
    def __init__(
        self,
        *,
        logs_dir: Path,
        elapsed_seconds: float,
        sample_count: int,
        samples_per_second: float,
    ) -> None:
        self.logs_dir = logs_dir
        self.elapsed_seconds = elapsed_seconds
        self.sample_count = sample_count
        self.samples_per_second = samples_per_second


class FakeApplyResult:
    def __init__(
        self,
        *,
        dataset: FakeFilteredResult,
        report: FakeApplyReport,
    ) -> None:
        self.dataset = dataset
        self.report = report


class FakeSelection:
    def __init__(self, dataset_factory: object, indices: tuple[int, ...]) -> None:
        self.dataset_factory = dataset_factory
        self._indices = indices

    def iter_indices(self) -> Iterator[int]:
        return iter(self._indices)


class FakeFilteredResult:
    def __init__(
        self,
        *,
        counts: Mapping[str, int],
        labels: tuple[str, ...],
        cache_path: Path,
        metrics_path: Path | None,
        metrics: tuple[Mapping[str, Any], ...],
        logs_dir: Path,
        elapsed_seconds: float = 0.0,
        base_count: int = 0,
        samples_per_second: float = 0.0,
        selected_factory: object | None = None,
        indices: tuple[int, ...] = (),
    ) -> None:
        self.counts = dict(counts)
        self.labels = labels
        self.cache_path = cache_path
        self.metrics_path = metrics_path
        self.report = FakeApplyReport(
            logs_dir=logs_dir,
            elapsed_seconds=elapsed_seconds,
            sample_count=base_count,
            samples_per_second=samples_per_second,
        )
        self._metrics = metrics
        self._selected_factory = selected_factory
        self._indices = indices
        self.selected_calls: list[tuple[str, ...]] = []

    def iter_metrics(self) -> Iterator[Mapping[str, Any]]:
        return iter(self._metrics)

    def iter_indices(self) -> Iterator[int]:
        return iter(self._indices)

    def select_by(self, *labels: str) -> FakeSelection:
        self.selected_calls.append(labels)
        return FakeSelection(self._selected_factory, self._indices)


class FakeRule:
    results: ClassVar[list[FakeFilteredResult]] = []
    calls: ClassVar[list[dict[str, Any]]] = []

    def __init__(self, name: str, quality_factory: object, **identity: str) -> None:
        self.name = name
        self.quality_factory = quality_factory
        self.identity = dict(identity)

    def apply(self, **_kwargs: Any) -> FakeFilteredResult:
        raise AssertionError("WMT19 filter scripts must collect apply reports.")

    def apply_with_report(self, **kwargs: Any) -> FakeApplyResult:
        self.calls.append(
            {
                "rule_name": self.name,
                "quality_factory": self.quality_factory,
                "identity": self.identity,
                "kwargs": kwargs,
            }
        )
        result = self.results.pop(0)
        return FakeApplyResult(dataset=result, report=result.report)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        cast(dict[str, Any], json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def _install_fake_rule(
    monkeypatch: pytest.MonkeyPatch,
    module: object,
    results: list[FakeFilteredResult],
) -> type[FakeRule]:
    class Rule(FakeRule):
        pass

    Rule.results = list(results)
    Rule.calls = []
    monkeypatch.setattr(module, "FilterRule", Rule)
    return Rule


def test_translation_filter_writes_metrics_report_and_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "wmt19_tts"
    dataset_factory = object()
    store_calls: list[tuple[Path | None, str]] = []

    def store_factory(root_arg: Path | None, split: str) -> object:
        store_calls.append((root_arg, split))
        return dataset_factory

    result = FakeFilteredResult(
        counts={"accept": 2, "review": 1, "reject": 3},
        labels=("accept", "review", "reject"),
        cache_path=tmp_path / "cache",
        metrics_path=tmp_path / "cache" / "metrics.parquet",
        logs_dir=tmp_path / "cache" / "logs",
        elapsed_seconds=1.25,
        base_count=6,
        samples_per_second=4.8,
        metrics=(
            {"index": 0, "label": "accept", "ratio": 1.0},
            {"index": 1, "label": "review", "ratio": 0.2},
        ),
    )
    rule = _install_fake_rule(monkeypatch, translation_filter, [result])
    monkeypatch.setattr(translation_filter, "StoreFactory", store_factory)

    args = translation_filter.parse_args(
        [
            "--root",
            str(root),
            "--split",
            "dev",
            "--selected-labels",
            "accept",
            "review",
            "--preview-metrics",
            "1",
            "--batch-size",
            "4",
            "--gpu-sample-interval",
            "0",
        ]
    )
    config = translation_filter.config_from_args(args)

    summary = translation_filter.apply_translation_filter(config)

    metrics_report = root / "reports" / "translation_quality_metrics.jsonl"
    assert store_calls == [(root, "dev")]
    assert rule.calls[0]["rule_name"] == "wmt19_zh_en_translation_quality_rules_v1"
    assert rule.calls[0]["quality_factory"] is config.quality_factory
    assert rule.calls[0]["kwargs"] == {
        "dataset_factory": dataset_factory,
        "metrics": True,
        "device": "cpu",
        "batch_size": 4,
        "num_workers": 0,
        "prefetch_factor": None,
        "commit_samples": 100_000,
        "max_shard_samples": 100_000,
        "write_workers": 1,
        "write_prefetch": None,
    }
    assert _jsonl(metrics_report) == [
        {"index": 0, "label": "accept", "ratio": 1.0},
        {"index": 1, "label": "review", "ratio": 0.2},
    ]
    assert summary["counts"] == {"accept": 2, "review": 1, "reject": 3}
    assert summary["labels"] == ["accept", "review", "reject"]
    assert summary["selected_labels"] == ["accept", "review"]
    assert summary["selected_count"] == 3
    assert summary["logs_dir"] == str(tmp_path / "cache" / "logs")
    assert summary["elapsed_seconds"] == 1.25
    assert summary["base_count"] == 6
    assert summary["samples_per_second"] == 4.8
    assert summary["gpu"]["available"] is False
    assert summary["gpu"]["reason"] == "disabled"
    assert summary["metrics_path"] == str(tmp_path / "cache" / "metrics.parquet")
    assert summary["metrics_jsonl"] == str(metrics_report)
    assert summary["preview"] == [{"index": 0, "label": "accept", "ratio": 1.0}]


def test_translation_filter_real_runtime_summary_includes_observability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "wmt19_tts"
    sample = {
        (Role.SOURCE, Modality.AUDIO): AudioItem(
            views={AudioView.WAVEFORM: (torch.zeros(1, 16), 16_000)}
        ),
        (Role.TARGET, Modality.AUDIO): AudioItem(
            views={AudioView.WAVEFORM: (torch.zeros(1, 16), 16_000)}
        ),
        (Role.SOURCE, Modality.TEXT): TextItem(views={TextView.TEXT: "你好"}),
        (Role.TARGET, Modality.TEXT): TextItem(views={TextView.TEXT: "hello"}),
    }
    DatasetWriter(
        root / "base",
        dataset_id="workspace-wmt19-filter-smoke",
        split="dev",
    ).write([sample, sample, sample])
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset-home"))

    def predicate(_sample: Any) -> FilterDecision:
        return FilterDecision("accept", {"has_target_text": True})

    def quality_factory() -> Any:
        return predicate

    config = translation_filter.TranslationFilterConfig(
        root=root,
        root_explicit=True,
        reports_dir=root / "reports",
        split="dev",
        source_lang="zh",
        target_lang="en",
        filter_rule_name="workspace_wmt19_translation_observability_smoke",
        filter_device="cpu",
        selected_labels=("accept",),
        batch_size=1,
        num_workers=0,
        read_prefetch=None,
        write_workers=1,
        write_prefetch=None,
        filter_commit_samples=2,
        max_shard_samples=2,
        preview_metrics=2,
        gpu_sample_interval=0.0,
        quality_factory=cast(
            translation_filter.TranslationQualityFactory,
            quality_factory,
        ),
    )

    summary = translation_filter.apply_translation_filter(config)

    logs_dir = Path(cast(str, summary["logs_dir"]))
    assert logs_dir.parent == tmp_path / "anydataset-home" / "logs"
    assert (logs_dir / "run.json").is_file()
    assert summary["base_count"] == 3
    assert summary["elapsed_seconds"] >= 0.0
    assert summary["samples_per_second"] > 0.0
    assert summary["gpu"]["available"] is False
    assert summary["gpu"]["reason"] == "disabled"
    assert summary["counts"] == {"accept": 3}
    assert summary["selected_count"] == 3
    assert Path(cast(str, summary["metrics_jsonl"])).is_file()
    assert summary["preview"] == [
        {
            "index": 0,
            "label": "accept",
            "metrics": {"has_target_text": True},
        },
        {
            "index": 1,
            "label": "accept",
            "metrics": {"has_target_text": True},
        },
    ]


def test_speech_filter_writes_metrics_report_and_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "wmt19_tts"
    dataset_factory = object()
    store_calls: list[tuple[Path | None, str]] = []

    def store_factory(root_arg: Path | None, split: str) -> object:
        store_calls.append((root_arg, split))
        return dataset_factory

    result = FakeFilteredResult(
        counts={"accept": 5, "reject": 2},
        labels=("accept", "reject"),
        cache_path=tmp_path / "speech-cache",
        metrics_path=None,
        logs_dir=tmp_path / "speech-cache" / "logs",
        elapsed_seconds=2.5,
        base_count=7,
        samples_per_second=2.8,
        metrics=(
            {"index": 0, "label": "accept", "utmos": 3.2},
            {"index": 1, "label": "reject", "utmos": 2.1},
        ),
    )
    rule = _install_fake_rule(monkeypatch, speech_filter, [result])
    monkeypatch.setattr(speech_filter, "StoreFactory", store_factory)
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    monkeypatch.setenv("ANYTRAIN_WHISPER_ROOT", str(tmp_path / "whisper"))

    args = speech_filter.parse_args(
        [
            "--root",
            str(root),
            "--split",
            "dev",
            "--preview-metrics",
            "1",
            "--num-workers",
            "2",
            "--gpu-sample-interval",
            "0",
        ]
    )
    config = speech_filter.config_from_args(args)

    summary = speech_filter.apply_speech_filter(config)

    metrics_report = root / "reports" / "speech_quality_metrics.jsonl"
    assert store_calls == [(root, "dev")]
    assert rule.calls[0]["rule_name"] == (
        "wmt19_zh_en_tts_speech_quality_v2_utmos28_chrf50_len4_peak005_zhsimp"
    )
    assert rule.calls[0]["quality_factory"] is config.quality_factory
    assert rule.calls[0]["identity"] == {}
    assert rule.calls[0]["kwargs"] == {
        "dataset_factory": dataset_factory,
        "metrics": True,
        "device": "auto",
        "num_workers": 2,
        "prefetch_factor": None,
        "commit_samples": 16,
        "max_shard_samples": 100_000,
        "write_workers": 1,
        "write_prefetch": None,
    }
    assert _jsonl(metrics_report) == [
        {"index": 0, "label": "accept", "utmos": 3.2},
        {"index": 1, "label": "reject", "utmos": 2.1},
    ]
    assert summary["counts"] == {"accept": 5, "reject": 2}
    assert summary["accepted"] == 5
    assert summary["rejected"] == 2
    assert summary["logs_dir"] == str(tmp_path / "speech-cache" / "logs")
    assert summary["elapsed_seconds"] == 2.5
    assert summary["base_count"] == 7
    assert summary["samples_per_second"] == 2.8
    assert summary["gpu"]["available"] is False
    assert summary["gpu"]["reason"] == "disabled"
    assert summary["metrics_path"] is None
    assert summary["metrics_jsonl"] == str(metrics_report)
    assert summary["preview"] == [{"index": 0, "label": "accept", "utmos": 3.2}]


def test_speech_duration_cap_enters_profile_run_config_and_cache_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    monkeypatch.setenv("ANYTRAIN_WHISPER_ROOT", str(tmp_path / "whisper"))
    args = speech_filter.parse_args(
        [
            "--root",
            str(tmp_path / "wmt19_tts"),
            "--max-duration-seconds",
            "45.5",
            "--filter-rule-name",
            "wmt19_zh_en_tts_speech_quality_v3_duration455",
            "--quality-device",
            "cpu",
        ]
    )
    config = speech_filter.config_from_args(args)

    predicate = config.quality_factory()
    rule = speech_filter.quality_rule(config.filter_rule_name, config.quality_factory)
    run = speech_filter.run_config(config)

    assert predicate.profile.max_duration_seconds == 45.5
    assert run["thresholds"]["max_duration_seconds"] == 45.5
    assert rule.content_id == speech_filter.quality_content_id(config.quality_factory)
    assert rule.content_id is not None

    other_args = speech_filter.parse_args(
        [
            "--root",
            str(tmp_path / "wmt19_tts"),
            "--max-duration-seconds",
            "46.0",
            "--filter-rule-name",
            "wmt19_zh_en_tts_speech_quality_v3_duration455",
        ]
    )
    other = speech_filter.config_from_args(other_args)
    assert speech_filter.quality_content_id(other.quality_factory) != rule.content_id


def test_speech_duration_cap_requires_explicit_new_rule_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))

    with pytest.raises(ValueError, match="--filter-rule-name"):
        speech_filter.config_from_args(
            speech_filter.parse_args(
                [
                    "--root",
                    str(tmp_path / "wmt19_tts"),
                    "--max-duration-seconds",
                    "45.5",
                ]
            )
        )


def test_speech_translation_duration_cap_requires_explicit_new_rule_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))

    with pytest.raises(ValueError, match="--speech-rule-name"):
        speech_translation_filter.config_from_args(
            speech_translation_filter.parse_args(
                [
                    "--root",
                    str(tmp_path / "wmt19_tts"),
                    "--max-duration-seconds",
                    "45.5",
                ]
            )
        )


def test_speech_translation_filter_chains_factories_and_writes_stage_reports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "wmt19_tts"
    source_factory = object()
    translation_selected_factory = object()
    speech_selected_factory = object()
    store_calls: list[tuple[Path | None, str]] = []

    def store_factory(root_arg: Path | None, split: str) -> object:
        store_calls.append((root_arg, split))
        return source_factory

    translation_result = FakeFilteredResult(
        counts={"accept": 3, "review": 1},
        labels=("accept", "review"),
        cache_path=tmp_path / "translation-cache",
        metrics_path=tmp_path / "translation-cache" / "metrics.parquet",
        logs_dir=tmp_path / "translation-cache" / "logs",
        elapsed_seconds=3.0,
        base_count=4,
        samples_per_second=1.33,
        metrics=(
            {"index": 0, "label": "accept"},
            {"index": 1, "label": "review"},
        ),
        selected_factory=translation_selected_factory,
    )
    speech_result = FakeFilteredResult(
        counts={"accept": 2, "reject": 1},
        labels=("accept", "reject"),
        cache_path=tmp_path / "speech-cache",
        metrics_path=None,
        logs_dir=tmp_path / "speech-cache" / "logs",
        elapsed_seconds=4.0,
        base_count=3,
        samples_per_second=0.75,
        metrics=(
            {"index": 0, "label": "accept"},
            {"index": 1, "label": "reject"},
        ),
        selected_factory=speech_selected_factory,
    )
    rule = _install_fake_rule(
        monkeypatch,
        speech_translation_filter,
        [translation_result, speech_result],
    )
    monkeypatch.setattr(speech_translation_filter, "StoreFactory", store_factory)
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    monkeypatch.setenv("ANYTRAIN_WHISPER_ROOT", str(tmp_path / "whisper"))

    args = speech_translation_filter.parse_args(
        [
            "--root",
            str(root),
            "--split",
            "dev",
            "--preview-metrics",
            "1",
            "--translation-labels",
            "accept",
            "review",
            "--gpu-sample-interval",
            "0",
        ]
    )
    config = speech_translation_filter.config_from_args(args)

    summaries = speech_translation_filter.apply_filters(config)

    assert store_calls == [(root, "dev")]
    assert [call["rule_name"] for call in rule.calls] == [
        "wmt19_zh_en_translation_quality_rules_v1",
        "wmt19_zh_en_tts_speech_quality_v2_utmos28_chrf50_len4_peak005_zhsimp",
    ]
    assert rule.calls[0]["kwargs"]["dataset_factory"] is source_factory
    assert rule.calls[0]["kwargs"]["batch_size"] == 1
    assert rule.calls[1]["kwargs"]["dataset_factory"] is translation_selected_factory
    assert "batch_size" not in rule.calls[1]["kwargs"]
    assert translation_result.selected_calls == [("accept", "review")]
    assert speech_result.selected_calls == [("accept",)]

    translation_metrics = (
        root / "reports" / "speech_translation" / "translation_quality_metrics.jsonl"
    )
    speech_metrics = root / "reports" / "speech_translation" / "speech_quality_metrics.jsonl"
    assert _jsonl(translation_metrics) == [
        {"index": 0, "label": "accept"},
        {"index": 1, "label": "review"},
    ]
    assert _jsonl(speech_metrics) == [
        {"index": 0, "label": "accept"},
        {"index": 1, "label": "reject"},
    ]
    assert summaries[0]["name"] == "translation"
    assert summaries[0]["selected_labels"] == ["accept", "review"]
    assert summaries[0]["selected_count"] == 4
    assert summaries[0]["logs_dir"] == str(tmp_path / "translation-cache" / "logs")
    assert summaries[0]["elapsed_seconds"] == 3.0
    assert summaries[0]["base_count"] == 4
    assert summaries[0]["samples_per_second"] == 1.33
    assert summaries[0]["gpu"]["available"] is False
    assert summaries[0]["gpu"]["reason"] == "disabled"
    assert summaries[0]["preview"] == [{"index": 0, "label": "accept"}]
    assert summaries[1]["name"] == "speech"
    assert summaries[1]["selected_labels"] == ["accept"]
    assert summaries[1]["selected_count"] == 2
    assert summaries[1]["logs_dir"] == str(tmp_path / "speech-cache" / "logs")
    assert summaries[1]["elapsed_seconds"] == 4.0
    assert summaries[1]["base_count"] == 3
    assert summaries[1]["samples_per_second"] == 0.75
    assert summaries[1]["gpu"]["available"] is False
    assert summaries[1]["gpu"]["reason"] == "disabled"
    assert summaries[1]["preview"] == [{"index": 0, "label": "accept"}]


def test_speech_translation_publish_selection_uses_final_indices(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "wmt19_tts"
    DatasetWriter(
        root / "base",
        dataset_id="workspace-wmt19-filter-publish",
        split="dev",
    ).write([_text_sample(f"sample-{index}") for index in range(4)])
    source_factory = object()
    translation_selected_factory = object()
    speech_selected_factory = object()

    def store_factory(root_arg: Path | None, split: str) -> object:
        assert root_arg == root
        assert split == "dev"
        return source_factory

    translation_result = FakeFilteredResult(
        counts={"accept": 3, "reject": 1},
        labels=("accept", "reject"),
        cache_path=tmp_path / "translation-cache",
        metrics_path=tmp_path / "translation-cache" / "metrics.parquet",
        logs_dir=tmp_path / "translation-cache" / "logs",
        base_count=4,
        metrics=(),
        selected_factory=translation_selected_factory,
        indices=(0, 1, 2),
    )
    speech_result = FakeFilteredResult(
        counts={"accept": 2, "reject": 1},
        labels=("accept", "reject"),
        cache_path=tmp_path / "speech-cache",
        metrics_path=None,
        logs_dir=tmp_path / "speech-cache" / "logs",
        base_count=3,
        metrics=(),
        selected_factory=speech_selected_factory,
        indices=(0, 2),
    )
    rule = _install_fake_rule(
        monkeypatch,
        speech_translation_filter,
        [translation_result, speech_result],
    )
    monkeypatch.setattr(speech_translation_filter, "StoreFactory", store_factory)
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    monkeypatch.setenv("ANYTRAIN_WHISPER_ROOT", str(tmp_path / "whisper"))

    args = speech_translation_filter.parse_args(
        [
            "--root",
            str(root),
            "--split",
            "dev",
            "--publish-revision",
            "speech_translation_duration_v1",
            "--max-duration-seconds",
            "45.5",
            "--speech-rule-name",
            "wmt19_zh_en_tts_speech_quality_v3_duration455",
            "--gpu-sample-interval",
            "0",
        ]
    )
    config = speech_translation_filter.config_from_args(args)

    stages, final = speech_translation_filter.apply_filters_with_final(config)
    summary = speech_translation_filter.publish_selection(config, stages, final)
    manifest, indices = selection_artifact.read(
        root,
        store_dir="base",
        revision="speech_translation_duration_v1",
        split="dev",
    )

    assert indices == (0, 2)
    assert summary["revision"] == "speech_translation_duration_v1"
    assert summary["store_dir"] == "base"
    assert summary["split"] == "dev"
    assert summary["count"] == 2
    assert Path(cast(str, summary["path"])).is_dir()
    assert manifest["policy"]["task"] == "speech_translation"
    assert manifest["policy"]["order"] == ["translation", "speech"]
    assert manifest["policy"]["speech"]["thresholds"]["max_duration_seconds"] == 45.5
    assert manifest["policy"]["final"] == {
        "stage": "speech",
        "selected_labels": ["accept"],
        "selected_count": 2,
    }
    assert rule.calls[1]["identity"]["content_id"] == speech_filter.quality_content_id(
        config.speech_quality_factory
    )
    assert manifest["store"]["sample_count"] == 4


def test_speech_translation_main_publishes_from_ready_cache_without_filtering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "wmt19_tts"
    DatasetWriter(
        root / "base",
        dataset_id="workspace-wmt19-filter-cache-publish",
        split="dev",
    ).write([_text_sample(f"sample-{index}") for index in range(4)])
    cache = tmp_path / "final-cache"
    cache.mkdir()
    writer = PartitionWriter(cache, max_shard_samples=2)
    writer.write_partitions({"accept": (0, 2), "reject": (1, 3)})
    writer.close()
    (cache / ".ready").write_text("ready\n", encoding="utf-8")

    def store_factory(_root: Path | None, _split: str) -> object:
        raise AssertionError("cache-only selection publishing must not run filters")

    monkeypatch.setattr(speech_translation_filter, "StoreFactory", store_factory)
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    monkeypatch.setenv("ANYTRAIN_WHISPER_ROOT", str(tmp_path / "whisper"))

    speech_translation_filter.main(
        [
            "--root",
            str(root),
            "--split",
            "dev",
            "--publish-revision",
            "speech_translation_v1",
            "--publish-cache-path",
            str(cache),
        ]
    )
    manifest, indices = selection_artifact.read(
        root,
        store_dir="base",
        revision="speech_translation_v1",
        split="dev",
    )
    summary = json.loads(
        (root / "reports" / "speech_translation" / "summary.json").read_text(
            encoding="utf-8"
        )
    )

    assert indices == (0, 2)
    assert manifest["policy"]["final"] == {
        "stage": "cache",
        "selected_labels": ["accept"],
        "selected_count": 2,
    }
    assert summary["selection"]["cache_path"] == str(cache)
    assert summary["selection"]["count"] == 2


def test_speech_translation_publish_rejects_not_ready_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "wmt19_tts"
    DatasetWriter(
        root / "base",
        dataset_id="workspace-wmt19-filter-cache-not-ready",
        split="dev",
    ).write([_text_sample(f"sample-{index}") for index in range(4)])
    cache = tmp_path / "final-cache"
    cache.mkdir()
    writer = PartitionWriter(cache, max_shard_samples=2)
    writer.write_partitions({"accept": (0, 2), "reject": (1, 3)})
    writer.close()

    def store_factory(_root: Path | None, _split: str) -> object:
        raise AssertionError("cache-only selection publishing must not run filters")

    monkeypatch.setattr(speech_translation_filter, "StoreFactory", store_factory)
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    monkeypatch.setenv("ANYTRAIN_WHISPER_ROOT", str(tmp_path / "whisper"))

    with pytest.raises(ValueError, match="not ready"):
        speech_translation_filter.main(
            [
                "--root",
                str(root),
                "--split",
                "dev",
                "--publish-revision",
                "speech_translation_v1",
                "--publish-cache-path",
                str(cache),
            ]
        )

    assert not (
        root / "selections" / "base" / "speech_translation_v1" / "dev"
    ).exists()


def test_speech_translation_publish_requires_cache_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "wmt19_tts"
    DatasetWriter(
        root / "base",
        dataset_id="workspace-wmt19-filter-cache-required",
        split="dev",
    ).write([_text_sample("sample")])

    def store_factory(_root: Path | None, _split: str) -> object:
        raise AssertionError("publish without cache path must not run filters")

    monkeypatch.setattr(speech_translation_filter, "StoreFactory", store_factory)
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    monkeypatch.setenv("ANYTRAIN_WHISPER_ROOT", str(tmp_path / "whisper"))

    with pytest.raises(ValueError, match="--publish-cache-path"):
        speech_translation_filter.main(
            [
                "--root",
                str(root),
                "--split",
                "dev",
                "--publish-revision",
                "speech_translation_v1",
            ]
        )


def _text_sample(text: str) -> dict[tuple[Role, Modality], TextItem]:
    return {(Role.DEFAULT, Modality.TEXT): TextItem(views={TextView.TEXT: text})}
