from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from anydataset.dataset import MapStyleABC
from anydataset.filter import DecisionRecord, DecisionStatus, DecisionView, FilterPipeline
from anydataset.types import Lang, Modality, Role, Sample, TextItem, TextMeta, TextView

from scripts.wmt19 import filter as script
from zhuyin.datasets.wmt19._filter_policy import Policy, policy


def test_config_preserves_auto_and_explicit_device_contract(tmp_path: Path) -> None:
    automatic = script.config_from_args(
        script.parse_args(["--reports-dir", str(tmp_path / "auto")])
    )
    explicit = script.config_from_args(
        script.parse_args(
            [
                "--reports-dir",
                str(tmp_path / "explicit"),
                "--devices",
                "cuda:0,cuda:1",
            ]
        )
    )

    assert automatic.devices == "auto"
    assert explicit.devices == ("cuda:0", "cuda:1")


def test_config_selects_model_v2_report_root() -> None:
    config = script.config_from_args(
        script.parse_args(
            [
                "--filter",
                "model_v2",
                "--split",
                "train[:100000]",
                "--devices",
                "cuda:0",
            ]
        )
    )

    assert config.filter == script.wmt19.Filter.MODEL_V2
    assert config.reports_dir.parts[-2:] == ("model_v2", "train__100000_")


def test_cli_removes_semantic_identity_and_cache_rebuild_overrides() -> None:
    with pytest.raises(SystemExit):
        script.parse_args(["--input-id", "forged"])
    with pytest.raises(SystemExit):
        script.parse_args(["--rebuild"])
    with pytest.raises(SystemExit):
        script.parse_args(["--no-metrics"])


def test_config_limits_bicleaner_audit_to_model_v2(tmp_path: Path) -> None:
    args = script.parse_args(
        [
            "--reports-dir",
            str(tmp_path),
            "--audit-samples-per-label",
            "2",
        ]
    )

    with pytest.raises(ValueError, match="only defined for model_v2"):
        script.config_from_args(args)

    model_v2 = script.config_from_args(
        script.parse_args(
            [
                "--reports-dir",
                str(tmp_path),
                "--filter",
                "model_v2",
                "--audit-samples-per-label",
                "2",
            ]
        )
    )
    assert model_v2.audit_samples_per_label == 2


@pytest.mark.parametrize(
    "arguments",
    [
        ["--light-processes", "0"],
        ["--batch-size", "0"],
        ["--num-workers", "-1"],
        ["--read-prefetch", "0"],
        ["--write-workers", "-1"],
        ["--gpu-sample-interval", "-0.1"],
    ],
)
def test_cli_rejects_invalid_numeric_options(arguments: list[str]) -> None:
    with pytest.raises(SystemExit):
        script.parse_args(arguments)


def test_producer_uses_complete_policy_and_one_pinned_source_contract(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    resolved = policy(script.wmt19.Filter.MODEL_V1)
    resource = script.wmt19.WMT19(split="train[:4]")
    config = _config(tmp_path)
    lightweight = _Decisions(total=4, windows=(4,))
    model = _Decisions(total=4, windows=(2, 4))
    bound: dict[str, object] = {}
    runtime_calls: list[tuple[str, object]] = []
    selected = _Dataset((_sample("一", "One"), _sample("二", "Two")))

    def resolve(entry: Any, devices: object, **_kwargs: object) -> SimpleNamespace:
        runtime_calls.append((entry.key, devices))
        if isinstance(devices, str):
            frozen = (devices,)
        elif isinstance(devices, tuple):
            frozen = devices
        else:
            raise TypeError("test resolver requires string or tuple devices")
        return SimpleNamespace(
            devices=frozen,
            implementations=(entry.base,) * len(frozen),
        )

    def decisions(_policy: Policy, **kwargs: object) -> tuple[DecisionView, ...]:
        bound["decisions"] = kwargs
        return cast(tuple[DecisionView, ...], (lightweight, model))

    def open_pipeline(_pipeline: FilterPipeline, **kwargs: object) -> MapStyleABC:
        bound["pipeline"] = kwargs
        return selected

    monkeypatch.setattr(Policy, "decisions", decisions)
    monkeypatch.setattr(FilterPipeline, "open", open_pipeline)
    monkeypatch.setattr(script._runtime, "resolve", resolve)

    produced = script.produce(resolved, resource, config)

    assert [key for key, _status in produced.statuses] == ["lightweight", "model_v1"]
    assert [status.completed_samples for _key, status in produced.statuses] == [4, 4]
    assert produced.selected_samples == 2
    assert selected.closed is True
    decision_contract = cast(dict[str, object], bound["decisions"])
    pipeline_contract = cast(dict[str, object], bound["pipeline"])
    assert decision_contract["input_id"] == resource.spec.id
    assert pipeline_contract["input_id"] == resource.spec.id
    assert decision_contract["max_new_samples"] == script.wmt19.DEFAULT_DECISION_SAMPLES
    assert pipeline_contract["max_new_samples"] == script.wmt19.DEFAULT_DECISION_SAMPLES
    assert runtime_calls == [
        ("wmt19.filter.lightweight", ("cpu", "cpu", "cpu")),
        ("wmt19.filter.model_v1", ("cuda:0", "cuda:1")),
    ]
    factories = cast(dict[str, object], decision_contract["factories"])
    assert set(factories) == {"lightweight", "model_v1"}
    assert lightweight.produce_calls == [
        {
            "batch_size": 1024,
            "commit_samples": 4096,
            "device": ("cpu", "cpu", "cpu"),
            "max_shard_samples": 250_000,
            "num_workers": 0,
            "prefetch_factor": None,
            "write_prefetch": 8,
            "write_workers": 4,
        }
    ]
    assert [call["device"] for call in model.produce_calls] == [
        ("cuda:0", "cuda:1"),
        ("cuda:0", "cuda:1"),
    ]
    assert all(call["batch_size"] == 64 for call in model.produce_calls)


def test_stage_production_fails_when_an_incomplete_window_makes_no_progress(
    tmp_path: Path,
) -> None:
    stage = policy(script.wmt19.Filter.MODEL_V2).stages[0]
    decisions = _Decisions(total=4, windows=(0,))

    with pytest.raises(RuntimeError, match="made no progress"):
        script.complete_stage(
            stage,
            cast(DecisionView, decisions),
            _config(tmp_path),
            devices=("cuda:0", "cuda:1"),
        )


def test_stage_runtime_freezes_auto_before_decision_production(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[object] = []
    stage = policy(script.wmt19.Filter.MODEL_V2).stages[0]
    config = _config(tmp_path)
    config = script.Config(**{**config.__dict__, "devices": "auto"})

    def resolve(entry: Any, devices: object, **_kwargs: object) -> SimpleNamespace:
        calls.append(devices)
        return SimpleNamespace(
            devices=("cuda:7",),
            implementations=(entry.base,),
        )

    monkeypatch.setattr(script._runtime, "resolve", resolve)

    runtime = script._stage_runtime(stage, config)

    assert calls == ["auto"]
    assert runtime.devices == ("cuda:7",)


def test_audit_joins_typed_metrics_to_raw_samples_by_sample_id(tmp_path: Path) -> None:
    dataset = _Dataset(
        (
            _sample("样本一", "Sample one."),
            _sample("样本二", "Sample two."),
            _sample("样本三", "Sample three."),
        )
    )
    decisions = _MetricDecisions(
        (
            DecisionRecord("sample-0", "accept", {"bicleaner_score": 0.9, "flags": []}),
            DecisionRecord(
                "sample-1",
                "review",
                {"bicleaner_score": 0.4, "flags": ["bicleaner_score_review"]},
            ),
            DecisionRecord(
                "sample-2",
                "reject",
                {"bicleaner_score": None, "flags": ["empty_text"]},
            ),
        )
    )

    summary = script.audit(
        cast(DecisionView, decisions),
        lambda: dataset,
        tmp_path,
        samples_per_label=1,
    )

    rows = [json.loads(line) for line in (tmp_path / "sample_audit.jsonl").read_text().splitlines()]
    assert [row["label"] for row in rows] == ["accept", "reject", "review"]
    assert rows[0]["sample_id"] == "sample-0"
    assert rows[0]["source"] == "样本一"
    assert rows[0]["target"] == "Sample one."
    assert summary["label_counts"] == {"accept": 1, "review": 1, "reject": 1}
    assert summary["scores"]["reject"]["missing"] == 1
    assert dataset.closed is True


def test_config_report_uses_resource_spec_as_input_identity(tmp_path: Path) -> None:
    resource = script.wmt19.WMT19(split="validation")

    payload = script.config_payload(_config(tmp_path), resource)

    assert payload["input_id"] == resource.spec.id
    assert payload["max_new_samples"] == script.wmt19.DEFAULT_DECISION_SAMPLES


def _config(tmp_path: Path) -> script.Config:
    return script.Config(
        split="train[:4]",
        filter=script.wmt19.Filter.MODEL_V1,
        reports_dir=tmp_path,
        light_processes=3,
        batch_size=64,
        devices=("cuda:0", "cuda:1"),
        num_workers=2,
        read_prefetch=4,
        commit_samples=4096,
        max_shard_samples=250_000,
        write_workers=4,
        write_prefetch=8,
        gpu_sample_interval=0.0,
        audit_samples_per_label=0,
    )


class _Decisions:
    def __init__(self, *, total: int, windows: Sequence[int]) -> None:
        self.total = total
        self.windows = list(windows)
        self.completed = 0
        self.produce_calls: list[dict[str, object]] = []

    def status(self) -> DecisionStatus:
        return DecisionStatus(self.total, self.completed, {"accept": self.completed})

    def produce(self, **kwargs: object) -> DecisionStatus:
        self.produce_calls.append(dict(kwargs))
        self.completed = self.windows.pop(0)
        return self.status()


class _MetricDecisions:
    def __init__(self, records: Sequence[DecisionRecord]) -> None:
        self.records = tuple(records)

    def iter_metrics(self):
        return iter(self.records)


class _Dataset(MapStyleABC):
    def __init__(self, samples: Sequence[Sample]) -> None:
        self.samples = tuple(samples)
        self.closed = False

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Sample:
        return self.samples[index]

    def sample_id(self, index: int) -> str:
        return f"sample-{index}"

    def close(self) -> None:
        self.closed = True


def _sample(source: str, target: str) -> Sample:
    return cast(
        Sample,
        {
            (Role.SOURCE, Modality.TEXT): TextItem(
                views={TextView.TEXT: source},
                meta={TextMeta.LANG: Lang.ZH},
            ),
            (Role.TARGET, Modality.TEXT): TextItem(
                views={TextView.TEXT: target},
                meta={TextMeta.LANG: Lang.EN},
            ),
        },
    )
