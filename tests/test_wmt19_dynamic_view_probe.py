from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
from anydataset.store import MaterializationStatus
from anydataset.types import AudioItem, AudioMeta, AudioView, Modality, Role, Sample

from scripts.wmt19_tts import moss_longcat_probe as probe


def test_probe_defaults_to_auto_device() -> None:
    config = probe.config_from_args(probe.parse_args([]))

    assert config.devices == "auto"


@dataclass
class _State:
    output_dir: Path
    expected: int = 2
    completed: int = 0
    finalized: bool = False

    def status(self) -> MaterializationStatus:
        return MaterializationStatus(
            output_dir=self.output_dir,
            expected_samples=self.expected,
            completed_samples=self.completed,
            sealed=self.finalized,
        )


class _Dataset:
    def __init__(
        self,
        sample: Sample,
        state: _State,
        *,
        on_close: Callable[[], None] | None,
        events: list[str],
        name: str,
    ) -> None:
        self._sample = sample
        self._state = state
        self._on_close = on_close
        self._events = events
        self._name = name
        self._closed = False

    def __len__(self) -> int:
        return self._state.expected

    def __getitem__(self, index: int) -> Sample:
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self._sample

    def __getitems__(self, indexes: list[int] | tuple[int, ...]) -> list[Sample]:
        return [self[index] for index in indexes]

    @property
    def completed_count(self) -> int:
        return min(1, self._state.expected)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._on_close is not None:
            self._on_close()
        self._events.append(f"{self._name}_close")


class _TokenView:
    def __init__(self, state: _State, events: list[str]) -> None:
        self._state = state
        self._events = events

    def status(self) -> MaterializationStatus:
        self._events.append("token_status")
        return self._state.status()

    def load(self) -> _Dataset:
        self._events.append(f"token_load:{self._state.finalized}")
        return _Dataset(
            _token_sample(),
            self._state,
            on_close=(None if self._state.finalized else self._complete),
            events=self._events,
            name="token",
        )

    def produce(self, **_options: Any) -> MaterializationStatus:
        self._events.append("token_produce")
        self._state.completed = min(self._state.expected, self._state.completed + 1)
        self._state.finalized = self._state.completed == self._state.expected
        self._state.output_dir.mkdir(parents=True, exist_ok=True)
        (self._state.output_dir / ".ready").write_text("ready", encoding="utf-8")
        return self._state.status()

    def _complete(self) -> None:
        self._state.completed = self._state.expected


class _SpeechView:
    def __init__(self, root: Path, split: str, events: list[str]) -> None:
        self._events = events
        self._state = _State(root / "waveform" / split)
        self._tokens = _TokenView(_State(root / "longcat" / split), events)

    def status(self) -> MaterializationStatus:
        self._events.append("speech_status")
        return self._state.status()

    def load(self) -> _Dataset:
        self._events.append(f"speech_load:{self._state.finalized}")
        return _Dataset(
            _waveform_sample(),
            self._state,
            on_close=(None if self._state.finalized else self._complete),
            events=self._events,
            name="speech",
        )

    def produce(self, **_options: Any) -> MaterializationStatus:
        self._events.append("speech_produce")
        self._state.completed = min(self._state.expected, self._state.completed + 1)
        self._state.finalized = self._state.completed == self._state.expected
        self._state.output_dir.mkdir(parents=True, exist_ok=True)
        (self._state.output_dir / ".ready").write_text("ready", encoding="utf-8")
        return self._state.status()

    def tokenize(self, tokenizer: str) -> _TokenView:
        assert tokenizer == "longcat"
        self._events.append("tokenize")
        return self._tokens

    def _complete(self) -> None:
        self._state.completed = self._state.expected


class _WMT19:
    def __init__(self, split: str, *, root: Path, events: list[str]) -> None:
        self._split = split
        self._root = root
        self._events = events

    def synthesize(self, provider: str, **options: Any) -> _SpeechView:
        assert provider == "moss"
        assert options["root"] == self._root
        self._events.append("synthesize")
        return _SpeechView(self._root, self._split, self._events)


def test_run_probe_covers_producer_and_ready_paths(
    tmp_path: Path,
    monkeypatch,
) -> None:
    events: list[str] = []
    root = tmp_path / "moss_tts"
    monkeypatch.setattr(
        probe,
        "WMT19",
        lambda split: _WMT19(split, root=root, events=events),
    )
    config = probe.ProbeConfig(
        root=root,
        report=tmp_path / "reports/summary.json",
        split="train[:2]",
        devices="cpu",
        reference_seconds=None,
        moss_batch_size=1,
        token_batch_size=2,
        commit_samples=2,
        write_workers=1,
        write_prefetch=None,
        access_samples=1,
        access_repeats=2,
        resume=False,
    )

    summary = probe.run_probe(config)

    assert summary["waveform_status"] == {
        "output_dir": str(root / "waveform/train[:2]"),
        "expected_samples": 2,
        "completed_samples": 2,
        "pending_samples": 0,
        "sealed": True,
    }
    assert summary["longcat_status"] == {
        "output_dir": str(root / "longcat/train[:2]"),
        "expected_samples": 2,
        "completed_samples": 2,
        "pending_samples": 0,
        "sealed": True,
    }
    stages = summary["stages"]
    assert isinstance(stages, list)
    assert [stage["name"] for stage in stages] == [
        "waveform_preflight_status",
        "waveform_produce",
        "waveform_ready_access",
        "longcat_preflight_status",
        "longcat_produce",
        "longcat_ready_access",
    ]
    assert events.index("speech_produce") < events.index("token_produce")
    assert events.count("speech_produce") == 2
    assert events.count("token_produce") == 2
    assert events.count("speech_load:True") == 1
    assert events.count("token_load:True") == 1
    ready_stages = [
        stage
        for stage in stages
        if stage["name"] in {"waveform_ready_access", "longcat_ready_access"}
    ]
    assert all(stage["access_samples"] == 1 for stage in ready_stages)


def test_ready_access_closes_dataset_when_sample_read_fails() -> None:
    closed = False

    class FailingDataset:
        def __len__(self) -> int:
            return 1

        def __getitem__(self, _index: int) -> Sample:
            raise RuntimeError("broken sample")

        def close(self) -> None:
            nonlocal closed
            closed = True

    with pytest.raises(RuntimeError, match="broken sample"):
        probe._ready_access_stage(
            "failing",
            FailingDataset,
            samples=1,
            repeats=1,
        )

    assert closed


def test_producer_must_increase_completed_coverage(tmp_path: Path) -> None:
    initial = MaterializationStatus(tmp_path, 2, 1, False)

    with pytest.raises(RuntimeError, match="made no progress"):
        probe._produce_until_sealed("stalled", initial, lambda: initial)


def _waveform_sample() -> Sample:
    return {
        (role, Modality.AUDIO): AudioItem(
            views={AudioView.WAVEFORM: (torch.ones(1, 4), 16_000)},
            meta={AudioMeta.DURATION: 4 / 16_000},
        )
        for role in (Role.SOURCE, Role.TARGET)
    }


def _token_sample() -> Sample:
    value = {
        "semantic": torch.ones(2, 1, dtype=torch.int64),
        "acoustic": torch.ones(2, 3, dtype=torch.int64),
    }
    return {
        (role, Modality.AUDIO): AudioItem(
            views={AudioView.LONGCAT: value},
            meta={AudioMeta.DURATION: 0.1},
        )
        for role in (Role.SOURCE, Role.TARGET)
    }
