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

from zhuyin.models import BICODEC, GLM4_VOICE_TOKENIZER, LONGCAT_AUDIO_CODEC

_DAC_CHECKPOINT = (
    "https://github.com/descriptinc/descript-audio-codec/releases/download/"
    "0.0.1/weights.pth"
)
_DAC_REVISION = "0.0.1"

_BICODEC = PinnedAudioTokenizerFactory(
    preset="bicodec",
    artifact=BICODEC.repo,
    revision=BICODEC.revision,
    spec=AudioTokenizerSpec(
        sample_rate=16_000,
        streams=(
            AudioTokenizerStreamSpec("semantic", 8192, frame_rate=50.0),
            AudioTokenizerStreamSpec("global", 4096, fixed_units=32),
        ),
    ),
    output=AudioView.BICODEC,
)

_DAC = PinnedAudioTokenizerFactory(
    preset="dac",
    artifact=_DAC_CHECKPOINT,
    revision=_DAC_REVISION,
    spec=AudioTokenizerSpec(
        sample_rate=44_100,
        streams=tuple(
            AudioTokenizerStreamSpec(
                f"rvq_{index}",
                1024,
                frame_rate=44_100 / 512,
            )
            for index in range(9)
        ),
    ),
    output=AudioView.DAC,
)

_GLM4 = PinnedAudioTokenizerFactory(
    preset="glm4",
    artifact=GLM4_VOICE_TOKENIZER.repo,
    revision=f"{GLM4_VOICE_TOKENIZER.revision}+anytrain-batched-chunked-v1",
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
    artifact=LONGCAT_AUDIO_CODEC.repo,
    revision=LONGCAT_AUDIO_CODEC.revision,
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
        for binding in (_BICODEC, _DAC, _GLM4, _LONGCAT)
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
