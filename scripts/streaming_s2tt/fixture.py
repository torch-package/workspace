"""Pickle-stable fixture source/provider for StreamingS2TT benchmarks."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, cast

from anydataset.dataset import MapStyleABC
from anydataset.types import (
    Lang,
    Modality,
    Role,
    Sample,
    TextItem,
    TextMeta,
    TextView,
)

from scripts._argparse import positive_int
from zhuyin.datasets.streaming_s2tt import target_item


class FixtureSource(MapStyleABC):
    """Pickle-safe source dataset with stable, moderately sized text rows."""

    def __init__(self, sample_count: int, text_chars: int) -> None:
        self.sample_count = positive_int(str(sample_count))
        self.text_chars = positive_int(str(text_chars))

    def __len__(self) -> int:
        return self.sample_count

    def __getitem__(self, index: int) -> Sample:
        if index < 0 or index >= self.sample_count:
            raise IndexError(index)
        prefix = f"streaming source sample {index:08d}: "
        text = (prefix + ("clause text with punctuation. " * self.text_chars))[: self.text_chars]
        return {
            (Role.SOURCE, Modality.TEXT): TextItem(
                views={TextView.TEXT: text},
                meta={TextMeta.LANG: Lang.EN},
            )
        }

    def sample_id(self, index: int) -> str:
        if index < 0 or index >= self.sample_count:
            raise IndexError(index)
        return f"fixture-{index:08d}"


@dataclass(frozen=True)
class FixtureProvider:
    """Cheap provider that exercises target serialization and view writing."""

    device: str
    output: ClassVar[TextView] = TextView.TEXT

    def __call__(self, sample: Sample) -> Sample:
        return self._output(sample, batch_size=1)

    def call_batch(self, samples: Sequence[Sample]) -> tuple[Sample, ...]:
        """Exercise AnyDataset's ordered sample-batch provider path."""

        batch_size = len(samples)
        if batch_size <= 0:
            raise ValueError("fixture provider batch must not be empty")
        return tuple(self._output(sample, batch_size=batch_size) for sample in samples)

    def _output(self, sample: Sample, *, batch_size: int) -> Sample:
        source = cast("TextItem", sample[Role.SOURCE, Modality.TEXT]).text()
        target = json.dumps(
            {
                "task": "S2TT_STREAMING",
                "provider": "fixture",
                "source_chars": len(source),
                "batch_size": batch_size,
                "text": source,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return {(Role.TARGET, Modality.TEXT): target_item(target, Lang.ZH)}


def fixture_source_factory(sample_count: int, text_chars: int) -> FixtureSource:
    """Build a source from a pickle-stable top-level function."""

    return FixtureSource(sample_count, text_chars)


def fixture_provider_factory(device: str) -> FixtureProvider:
    """Build a provider from a pickle-stable top-level function."""

    return FixtureProvider(device)


__all__ = [
    "FixtureProvider",
    "FixtureSource",
    "fixture_provider_factory",
    "fixture_source_factory",
]
