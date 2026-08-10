from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    Modality,
    Role,
    Sample,
    TextItem,
    TextView,
)

from zhuyin.datasets.wmt19._spark import PairedSparkProvider, SparkProviderFactory


@dataclass
class _Provider:
    prompt_text: str | None = None
    calls: list[tuple[str, str, AudioView]] = field(default_factory=list)

    def __call__(self, views: Mapping[Any, Any]) -> AudioItem:
        text = views[TextView.TEXT]
        assert isinstance(text, str)
        assert isinstance(self.prompt_text, str)
        reference_view = AudioView.FILE if AudioView.FILE in views else AudioView.WAVEFORM
        self.calls.append((text, self.prompt_text, reference_view))
        waveform = torch.tensor([[float(len(text))]])
        return AudioItem(
            views={AudioView.WAVEFORM: (waveform, 24_000)},
            meta={AudioMeta.DURATION: 1 / 24_000},
        )


def _sample(source: str = "source", target: str = "target") -> Sample:
    return {
        (Role.SOURCE, Modality.TEXT): TextItem(views={TextView.TEXT: source}),
        (Role.TARGET, Modality.TEXT): TextItem(views={TextView.TEXT: target}),
    }


def test_paired_spark_bootstraps_source_then_uses_source_as_target_ref() -> None:
    underlying = _Provider()
    provider = PairedSparkProvider(
        provider=underlying,
        reference_audio="/tmp/reference.wav",
        reference_text="reference transcript",
    )

    output = provider(_sample())

    assert underlying.calls == [
        ("source", "reference transcript", AudioView.FILE),
        ("target", "source", AudioView.WAVEFORM),
    ]
    assert set(output) == {
        (Role.SOURCE, Modality.AUDIO),
        (Role.TARGET, Modality.AUDIO),
    }
    assert all(AudioMeta.SPEAKER_ID not in item.meta for item in output.values())


def test_paired_spark_batch_preserves_pair_order() -> None:
    underlying = _Provider()
    provider = PairedSparkProvider(
        provider=underlying,
        reference_audio="/tmp/reference.wav",
        reference_text="reference transcript",
    )

    outputs = provider.call_batch(
        (
            _sample("source one", "target one"),
            _sample("source two", "target two"),
        )
    )

    assert len(outputs) == 2
    assert [call[0] for call in underlying.calls] == [
        "source one",
        "source two",
        "target one",
        "target two",
    ]


def test_spark_provider_identity_includes_reference_and_options() -> None:
    first = SparkProviderFactory(
        reference_audio="/tmp/reference.wav",
        reference_text="reference",
        top_k=20,
    )
    repeated = SparkProviderFactory(
        reference_audio="/tmp/reference.wav",
        reference_text="reference",
        top_k=20,
    )
    changed_reference = SparkProviderFactory(
        reference_audio="/tmp/other.wav",
        reference_text="reference",
        top_k=20,
    )
    changed_option = SparkProviderFactory(
        reference_audio="/tmp/reference.wav",
        reference_text="reference",
        top_k=30,
    )

    assert first.provider_id == repeated.provider_id
    assert first.provider_id != changed_reference.provider_id
    assert first.provider_id != changed_option.provider_id
