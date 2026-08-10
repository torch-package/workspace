"""Tests for workspace online reject-replace helpers and filter= wiring."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import pytest
from anydataset.dataset import MapStyleABC
from anydataset.types import AudioItem, AudioMeta, AudioView, Modality, Role, Sample

from zhuyin.datasets import online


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


def _index(sample: Sample) -> int:
    audio = sample[Role.SOURCE, Modality.AUDIO]
    assert isinstance(audio, AudioItem)
    value = audio.views[AudioView.WAVEFORM]
    assert isinstance(value, int)
    return value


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
