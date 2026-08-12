"""Workspace allowlist of pinned shared audio-tokenizer bindings.

The shared AnyDataset descriptors own provider adaptation, semantic identity,
and lazy AnyTrain loading. This module only records which pinned bindings have
been validated for workspace resources. Importing it never imports AnyTrain or
loads a model.
"""

from __future__ import annotations

from types import MappingProxyType

from anydataset.provider import (
    AudioTokenizerSpec,
    AudioTokenizerStreamSpec,
    PinnedAudioTokenizerFactory,
)
from anydataset.types import AudioView

_BICODEC = PinnedAudioTokenizerFactory(
    preset="bicodec",
    artifact="SparkAudio/Spark-TTS-0.5B",
    revision="642071559bfc6346c2359d19dcb6be3f9dd8a05d",
    spec=AudioTokenizerSpec(
        sample_rate=16_000,
        streams=(
            AudioTokenizerStreamSpec("semantic", 8192, frame_rate=50.0),
            AudioTokenizerStreamSpec("global", 4096, fixed_units=32),
        ),
    ),
    output=AudioView.BICODEC,
)

_GLM4 = PinnedAudioTokenizerFactory(
    preset="glm4",
    artifact="zai-org/glm-4-voice-tokenizer",
    revision=(
        "a5f2404e63c84e92f5238908e1706316324ebafa"
        "+anytrain-batched-chunked-v1"
    ),
    spec=AudioTokenizerSpec(
        sample_rate=16_000,
        streams=(
            AudioTokenizerStreamSpec("rvq_0", 16_384, frame_rate=12.5),
        ),
    ),
    output=AudioView.GLM4,
    implementation_id="anytrain-glm4-chunked-padded-batch-v2",
)

_LONGCAT = PinnedAudioTokenizerFactory(
    preset="longcat",
    artifact="meituan-longcat/LongCat-Audio-Codec",
    revision="5c2493c6c68959bd9ad4b06cc3df9292fc1d670f",
    spec=AudioTokenizerSpec(
        sample_rate=16_000,
        streams=(
            AudioTokenizerStreamSpec("semantic", 8192, frame_rate=16_000 / 960),
            AudioTokenizerStreamSpec("rvq_0", 8100, frame_rate=16_000 / 960),
            AudioTokenizerStreamSpec("rvq_1", 8100, frame_rate=16_000 / 960),
            AudioTokenizerStreamSpec("rvq_2", 8100, frame_rate=16_000 / 960),
        ),
    ),
    output=AudioView.LONGCAT,
)

_BINDINGS = MappingProxyType(
    {
        binding.preset: binding
        for binding in (_BICODEC, _GLM4, _LONGCAT)
    }
)


def audio_tokenizer_binding(name: str) -> PinnedAudioTokenizerFactory:
    """Return one workspace-approved shared tokenizer binding."""

    if not isinstance(name, str):
        raise TypeError("Audio tokenizer name must be a string.")
    try:
        return _BINDINGS[name]
    except KeyError as error:
        available = ", ".join(audio_tokenizer_names())
        raise ValueError(
            f"Unsupported audio tokenizer {name!r}; available tokenizers: {available}."
        ) from error


def audio_tokenizer_names() -> tuple[str, ...]:
    """Return the deterministic workspace tokenizer allowlist."""

    return tuple(sorted(_BINDINGS))


__all__ = ["audio_tokenizer_binding", "audio_tokenizer_names"]
