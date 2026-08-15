from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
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

from zhuyin.datasets.wmt19._spark import (
    DEFAULT_MODEL,
    DEFAULT_REVISION,
    PairedSparkProvider,
    SparkProviderFactory,
)


@dataclass
class _Provider:
    prompt_text: str | None = None
    calls: list[tuple[str, str, AudioView]] = field(default_factory=list)

    def synthesize(
        self,
        views: Mapping[Any, Any],
        *,
        prompt_text: str,
    ) -> AudioItem:
        text = views[TextView.TEXT]
        assert isinstance(text, str)
        reference_view = AudioView.FILE if AudioView.FILE in views else AudioView.WAVEFORM
        self.calls.append((text, prompt_text, reference_view))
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
    assert underlying.prompt_text is None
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


def test_spark_provider_identity_is_location_neutral_and_tracks_semantics() -> None:
    first = SparkProviderFactory(
        reference_audio="/machine-a/reference.wav",
        reference_text="reference",
        reference_id="speaker-a-v1",
        model_path="/machine-a/models/spark",
        cache_dir="/machine-a/cache",
        local_files_only=True,
        top_k=20,
    )
    repeated = SparkProviderFactory(
        reference_audio="/machine-b/reference.wav",
        reference_text="reference",
        reference_id="speaker-a-v1",
        model_path="/machine-b/models/spark",
        cache_dir="/machine-b/cache",
        local_files_only=False,
        top_k=20,
    )
    changed_reference_id = SparkProviderFactory(
        reference_audio="/machine-a/reference.wav",
        reference_text="reference",
        reference_id="speaker-b-v1",
        top_k=20,
    )
    changed_reference_text = SparkProviderFactory(
        reference_audio="/machine-a/reference.wav",
        reference_text="another reference",
        reference_id="speaker-a-v1",
        top_k=20,
    )
    changed_option = SparkProviderFactory(
        reference_audio="/machine-a/reference.wav",
        reference_text="reference",
        reference_id="speaker-a-v1",
        top_k=30,
    )
    changed_revision = SparkProviderFactory(
        reference_audio="/machine-a/reference.wav",
        reference_text="reference",
        reference_id="speaker-a-v1",
        revision="another-revision",
        top_k=20,
    )

    assert first.provider_id == repeated.provider_id
    assert first.provider_id.startswith("paired-spark-tts-v2:")
    assert "machine-a" not in first.provider_id
    assert first.provider_id != changed_reference_id.provider_id
    assert first.provider_id != changed_reference_text.provider_id
    assert first.provider_id != changed_option.provider_id
    assert first.provider_id != changed_revision.provider_id


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_spark_factory_rejects_non_finite_temperature(value: float) -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        SparkProviderFactory(
            reference_audio="reference.wav",
            reference_text="reference",
            reference_id="speaker-a-v1",
            temperature=value,
        )


def test_spark_provider_factory_passes_pinned_revision_to_backend(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import anydataset.provider as provider_module

    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeSparkTTSProvider:
        def __init__(self, model: str, **kwargs: Any) -> None:
            calls.append((model, kwargs))

        def synthesize(
            self,
            _views: Mapping[Any, Any],
            *,
            prompt_text: str,
        ) -> AudioItem:
            del prompt_text
            raise AssertionError("factory test must not synthesize")

    monkeypatch.setattr(provider_module, "SparkTTSProvider", FakeSparkTTSProvider)
    monkeypatch.setattr(
        SparkProviderFactory,
        "_model_source",
        lambda self: str(Path(self.model_path or tmp_path / "model")),
    )
    factory = SparkProviderFactory(
        reference_audio=tmp_path / "reference.wav",
        reference_text="reference",
        reference_id="speaker-a-v1",
        model_path=tmp_path / "model",
        cache_dir=tmp_path / "cache",
        local_files_only=True,
    )

    paired = factory("cuda:2")

    assert isinstance(paired, PairedSparkProvider)
    model, kwargs = calls[0]
    assert model == str(tmp_path / "model")
    assert kwargs["device"] == "cuda:2"
    assert kwargs["local_files_only"] is True
    assert kwargs["revision"] is None
    assert "prompt_text" not in kwargs


def test_spark_provider_factory_defaults_pin_logical_model() -> None:
    factory = SparkProviderFactory(
        reference_audio="reference.wav",
        reference_text="reference",
        reference_id="speaker-a-v1",
    )

    assert factory.model == DEFAULT_MODEL
    assert factory.revision == DEFAULT_REVISION
