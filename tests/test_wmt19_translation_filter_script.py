from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from anydataset import FilterRule
from anydataset.filter import DecisionStatus
from anydataset.store import MaterializationStatus

from scripts.wmt19 import translation_filter as script
from zhuyin.datasets.wmt19.translation import WMT19TranslationDirection

# pyright: reportPrivateUsage=false


def test_commands_expose_only_relevant_options() -> None:
    produce = script.parse_args(["produce", "--branch", "zh-en"])
    status = script.parse_args(["status"])
    read = script.parse_args(["read"])

    assert produce.device == "auto"
    assert not hasattr(produce, "samples")
    assert not hasattr(produce, "timeout")
    assert not hasattr(produce, "decision_window")
    assert status.branch == "both"
    assert not hasattr(status, "device")
    assert not hasattr(status, "batch_size")
    assert read.samples == 2
    assert not hasattr(read, "device")
    assert not hasattr(read, "batch_size")


def test_production_window_is_not_a_cli_override() -> None:
    with pytest.raises(SystemExit):
        script.parse_args(["produce", "--branch", "zh-en", "--decision-window", "2048"])


def test_produce_accepts_auto_cpu_and_explicit_cuda() -> None:
    for device in ("auto", "cpu", "cuda:0"):
        args = script.parse_args(["produce", "--branch", "zh-en", "--device", device])
        assert args.device == device

    with pytest.raises(SystemExit):
        script.parse_args(["produce", "--branch", "zh-en", "--device", "cuda"])


def test_decisions_use_the_complete_policy_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rule = FilterRule("test", lambda: lambda _sample: "accept")
    stage = script.wmt19.Stage(
        key="model_v2",
        rule=rule,
        labels=("accept",),
        metrics=True,
        execution=script.wmt19.Execution.MODEL,
    )
    monkeypatch.setattr(
        script.wmt19,
        "policy",
        lambda _name: SimpleNamespace(stages=(stage,)),
    )
    direction = cast(WMT19TranslationDirection, SimpleNamespace(open_live=lambda: None))

    result = script._decisions(direction)

    assert result.rule is rule
    assert result.labels == ("accept",)
    assert result.metrics is True
    assert result.max_new_samples == script.DEFAULT_FRAGMENT_SAMPLES
    assert result.input_id is None


def test_live_workflow_rejects_unversioned_multi_stage_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage = SimpleNamespace(rule=object(), labels=("accept",), metrics=True)
    monkeypatch.setattr(
        script.wmt19,
        "policy",
        lambda _name: SimpleNamespace(stages=(stage, stage)),
    )
    direction = cast(WMT19TranslationDirection, SimpleNamespace(open_live=lambda: None))

    with pytest.raises(RuntimeError, match="single-stage policy"):
        script._decisions(direction)


def test_produce_closes_a_sealed_backlog_in_one_iteration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    decisions = _Decisions(
        before=DecisionStatus(2, 1, {"accept": 1}),
        after=DecisionStatus(2, 2, {"accept": 2}),
    )
    direction = _Direction(MaterializationStatus(tmp_path, 2, 2, sealed=True))
    device_calls: list[object] = []

    def resolve_devices(devices: object) -> tuple[str, ...]:
        device_calls.append(devices)
        return ("cuda:6",)

    decision_calls: list[dict[str, object]] = []

    def bind_decisions(_direction: object, **kwargs: object) -> _Decisions:
        decision_calls.append(kwargs)
        return decisions

    monkeypatch.setattr(script, "resolve_devices", resolve_devices)
    monkeypatch.setattr(script, "_decisions", bind_decisions)

    script._produce(
        cast(WMT19TranslationDirection, direction),
        _produce_args(),
    )

    assert len(decisions.produce_calls) == 1
    assert device_calls == ["auto"]
    assert decision_calls == [
        {
            "stage": script._stage(),
            "factory": script._stage().rule.factory,
        }
    ]
    assert decisions.produce_calls[0]["device"] == ("cuda:6",)
    event = json.loads(capsys.readouterr().out)
    assert event["branch"] == "zh-en"
    assert event["source"]["completed_samples"] == 2
    assert event["before"]["complete"] is False
    assert event["after"]["complete"] is True
    assert event["sealed"] is True


def test_produce_propagates_unexpected_missing_decision_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    decisions = _MissingDecisions(
        before=DecisionStatus(2, 1, {"accept": 1}),
        after=DecisionStatus(2, 2, {"accept": 2}),
    )
    direction = _Direction(MaterializationStatus(tmp_path, 2, 2, sealed=True))
    monkeypatch.setattr(script, "resolve_devices", lambda _value: ("cpu",))
    monkeypatch.setattr(script, "_decisions", lambda _direction, **_kwargs: decisions)

    with pytest.raises(FileNotFoundError, match="decision catalog is not published yet"):
        script._produce(
            cast(WMT19TranslationDirection, direction),
            _produce_args(),
        )

    assert decisions.status_calls == 1
    assert decisions.produce_calls == []
    assert capsys.readouterr().out == ""


def test_produce_does_not_report_sealed_for_unsealed_source(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    decisions = _Decisions(
        before=DecisionStatus(2, 2, {"accept": 2}),
        after=DecisionStatus(2, 2, {"accept": 2}),
    )
    direction = _Direction(MaterializationStatus(tmp_path, 2, 2, sealed=False))
    args = _produce_args()
    args.once = True
    monkeypatch.setattr(script, "resolve_devices", lambda _value: ("cpu",))
    monkeypatch.setattr(script, "_decisions", lambda _direction, **_kwargs: decisions)

    script._produce(cast(WMT19TranslationDirection, direction), args)

    event = json.loads(capsys.readouterr().out)
    assert event["caught_up"] is True
    assert event["sealed"] is False


def test_status_and_read_do_not_resolve_devices(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    decisions = _ReadDecisions(_Reader())
    direction = _Direction(MaterializationStatus(tmp_path, 1, 1, sealed=True))

    def fail(*_args: object, **_kwargs: object) -> None:
        pytest.fail("read-only translation filtering resolved devices")

    monkeypatch.setattr(script, "resolve_devices", fail)
    monkeypatch.setattr(script, "_decisions", lambda _direction: decisions)

    script._status(cast(dict[str, WMT19TranslationDirection], {"zh-en": direction}))
    script._read(
        cast(dict[str, WMT19TranslationDirection], {"zh-en": direction}),
        Namespace(timeout=1.0, poll_interval=0.1, samples=0),
    )


def test_read_closes_earlier_reader_when_later_open_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_reader = _Reader()
    first = object()
    second = object()

    def decisions(direction: object) -> _Open:
        if direction is first:
            return _Open(first_reader)
        return _Open(error=RuntimeError("second open failed"))

    monkeypatch.setattr(script, "_decisions", decisions)

    with pytest.raises(RuntimeError, match="second open failed"):
        script._read(
            cast(
                dict[str, WMT19TranslationDirection],
                {"zh-en": first, "en-zh": second},
            ),
            Namespace(timeout=1.0, poll_interval=0.1, samples=1),
        )

    assert first_reader.closed is True


class _Direction:
    branch_id = "zh-en"

    def __init__(self, status: MaterializationStatus) -> None:
        self._status = status

    def status(self) -> MaterializationStatus:
        return self._status


class _Decisions:
    def __init__(self, *, before: DecisionStatus, after: DecisionStatus) -> None:
        self.before = before
        self.after = after
        self.produce_calls: list[dict[str, object]] = []

    def status(self) -> DecisionStatus:
        return self.before

    def produce(self, **kwargs: object) -> DecisionStatus:
        self.produce_calls.append(dict(kwargs))
        return self.after


class _MissingDecisions(_Decisions):
    status_calls = 0

    def status(self) -> DecisionStatus:
        self.status_calls += 1
        raise FileNotFoundError("decision catalog is not published yet")


class _Open:
    def __init__(
        self,
        reader: _Reader | None = None,
        *,
        error: BaseException | None = None,
    ) -> None:
        self.reader = reader
        self.error = error

    def open_live(self, **_kwargs: object) -> _Reader:
        if self.error is not None:
            raise self.error
        assert self.reader is not None
        return self.reader


class _ReadDecisions(_Open):
    def status(self) -> DecisionStatus:
        return DecisionStatus(1, 1, {"accept": 1})


class _Reader:
    closed = False
    sealed = True

    def __len__(self) -> int:
        return 0

    def wait_until(self, _samples: int, *, timeout: float) -> None:
        assert timeout > 0

    def close(self) -> None:
        self.closed = True


def _produce_args() -> Any:
    return SimpleNamespace(
        device="auto",
        batch_size=64,
        num_workers=0,
        prefetch_factor=None,
        commit_samples=1024,
        max_shard_samples=100_000,
        write_workers=1,
        write_prefetch=None,
        once=False,
        poll_interval=0.01,
    )
