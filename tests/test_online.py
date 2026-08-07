"""Tests for workspace online reject-replace helpers and filter= wiring."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from anydataset.dataset import MapStyleABC
from anydataset.types import AudioItem, AudioMeta, AudioView, Modality, Role, Sample

from zhuyin.datasets import online
from zhuyin.datasets.wmt19 import _wmt19_tts_store as module


class _Dataset(MapStyleABC):
    def __init__(self, durations: Sequence[tuple[float, float]]) -> None:
        self.durations = tuple(durations)

    def __len__(self) -> int:
        return len(self.durations)

    def __getitem__(self, index: int) -> Sample:
        source_s, target_s = self.durations[index]
        return {
            (Role.SOURCE, Modality.AUDIO): AudioItem(
                views={AudioView.WAVEFORM: index},
                meta={AudioMeta.DURATION: source_s},
            ),
            (Role.TARGET, Modality.AUDIO): AudioItem(
                views={AudioView.WAVEFORM: index},
                meta={AudioMeta.DURATION: target_s},
            ),
        }

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        del shuffle, seed, epoch
        yield range(rank, len(self), num_replicas)


class _MissingDurationDataset(MapStyleABC):
    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> Sample:
        del index
        return {
            (Role.SOURCE, Modality.AUDIO): AudioItem(
                views={AudioView.WAVEFORM: 0},
            ),
            (Role.TARGET, Modality.AUDIO): AudioItem(
                views={AudioView.WAVEFORM: 0},
                meta={AudioMeta.DURATION: 1.0},
            ),
        }

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        del shuffle, seed, epoch
        yield range(rank, len(self), num_replicas)


class BuiltDataset:
    def __init__(
        self,
        spec,
        parse_fn=None,
        transforms=None,
    ) -> None:
        self.spec = spec
        self.parse_fn = parse_fn
        self.transforms = transforms

    @classmethod
    def from_store(
        cls,
        path: Path,
        *,
        split: str,
        transforms: Any = None,
        views: Any = None,
        file_mode: str = "path",
    ) -> BuiltDataset:
        return cls(
            SimpleNamespace(
                path=str(path),
                split=split,
                load_options={"file_mode": file_mode},
            ),
            transforms=transforms,
        )


def _index(sample: Sample) -> int:
    return sample[Role.SOURCE, Modality.AUDIO].views[AudioView.WAVEFORM]


def test_max_duration_accepts_within_limit() -> None:
    predicate = online.max_duration(20.0)
    sample = _Dataset([(10.0, 19.0), (21.0, 1.0)])[0]

    assert predicate(sample) is True


def test_max_duration_rejects_when_either_side_exceeds() -> None:
    predicate = online.max_duration(20.0)
    dataset = _Dataset([(21.0, 1.0), (1.0, 21.0), (20.0, 20.0)])

    assert predicate(dataset[0]) is False
    assert predicate(dataset[1]) is False
    assert predicate(dataset[2]) is True


def test_max_duration_requires_duration_meta() -> None:
    predicate = online.max_duration(20.0)

    with pytest.raises(KeyError, match="duration"):
        predicate(_MissingDurationDataset()[0])


def test_reject_replace_looks_ahead_past_long_audio() -> None:
    wrapped = online.reject_replace(
        _Dataset([(25.0, 1.0), (5.0, 5.0), (6.0, 6.0)]),
        online.max_duration(20.0),
        name="wmt19_duration_le_20s",
        buffer_size=4,
        min_buffer=1,
        max_probe=4,
        seed=0,
    )

    assert len(wrapped) == 3
    assert _index(wrapped[0]) == 1
    assert _index(wrapped[1]) == 1


def test_reject_replace_requires_predicate() -> None:
    with pytest.raises(ValueError, match="at least one predicate"):
        online.reject_replace(_Dataset([(1.0, 1.0)]))


def test_wmt19_tts_fudan_default_filter_applies_offline_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loads: list[str] = []

    def fake_load(dataset, *, root, store_dir, revision, split):
        del root, store_dir, split
        loads.append(revision)
        return dataset

    monkeypatch.setenv("LOCATION", "fudan")
    monkeypatch.setattr(module, "AnyDataset", BuiltDataset)
    monkeypatch.setattr(module, "_load_selection", fake_load)

    dataset = module.waveform(root="/data/wmt19").load()

    assert dataset.spec.path == "/data/wmt19/base"
    assert loads == ["speech_translation_v1"]


def test_wmt19_tts_warns_when_location_has_no_filter_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCATION", "hz")
    monkeypatch.setenv("STATIC_HOME", "/data/static")
    monkeypatch.setenv("DYNAMIC_HOME", "/data/dynamic")
    monkeypatch.setattr(module, "AnyDataset", BuiltDataset)

    with pytest.warns(RuntimeWarning, match="location 'hz' has no WMT19 MOSS-TTS filter rules"):
        dataset = module.waveform(root="/data/wmt19").load()

    assert dataset.spec.path == "/data/wmt19/base"


def test_wmt19_tts_explicit_none_skips_location_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loads: list[str] = []

    def fake_load(dataset, *, root, store_dir, revision, split):
        del root, store_dir, split
        loads.append(revision)
        return dataset

    monkeypatch.setenv("LOCATION", "fudan")
    monkeypatch.setattr(module, "AnyDataset", BuiltDataset)
    monkeypatch.setattr(module, "_load_selection", fake_load)

    dataset = module.waveform(root="/data/wmt19").filter(None).load()

    assert dataset.spec.path == "/data/wmt19/base"
    assert loads == []


def test_wmt19_tts_filter_sequence_applies_offline_then_online(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loads: list[str] = []
    wraps: list[tuple[object, tuple[object, ...]]] = []

    def fake_load(dataset, *, root, store_dir, revision, split):
        del root, store_dir, split
        loads.append(revision)
        return dataset

    def fake_reject_replace(dataset, *predicates, **kwargs):
        del kwargs
        wraps.append((dataset, predicates))
        return ("wrapped", dataset)

    monkeypatch.setattr(module, "AnyDataset", BuiltDataset)
    monkeypatch.setattr(module, "_load_selection", fake_load)
    monkeypatch.setattr(module, "reject_replace", fake_reject_replace)
    predicate = online.max_duration(20.0)

    dataset = (
        module.waveform(root="/data/wmt19")
        .filter(("speech_translation_v1", predicate))
        .load()
    )

    assert dataset[0] == "wrapped"
    assert loads == ["speech_translation_v1"]
    assert len(wraps) == 1
    assert wraps[0][0].spec.path == "/data/wmt19/base"
    assert wraps[0][1] == (predicate,)


def test_wmt19_tts_filter_rejects_two_offline_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "AnyDataset", BuiltDataset)

    with pytest.raises(ValueError, match="at most one offline"):
        module.waveform(root="/data/wmt19").filter(("a", "b")).load()


def test_wmt19_tts_filter_rejects_invalid_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "AnyDataset", BuiltDataset)

    with pytest.raises(TypeError, match="offline revision name"):
        module.waveform(root="/data/wmt19").filter(20).load()  # type: ignore[arg-type]
