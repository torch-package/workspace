"""Declare workspace-pinned AnyTrain audio tokenizer contracts.

This private registry contains only immutable static descriptors. Importing it
does not load AnyTrain or a model backend. Dataset resources reuse the same
descriptor so ``provider_id`` remains global across datasets, filters and
samples; source identity is owned separately by each tokenization binding.
"""

from __future__ import annotations

from anydataset.types import AudioView

from zhuyin.datasets._tokenization import (
    AudioTokenizerSpec,
    PinnedAudioTokenizerFactory,
)

BICODEC = PinnedAudioTokenizerFactory(
    preset="bicodec",
    artifact="SparkAudio/Spark-TTS-0.5B",
    revision="642071559bfc6346c2359d19dcb6be3f9dd8a05d",
    spec=AudioTokenizerSpec(
        view=AudioView.BICODEC.value,
        names=("semantic", "global"),
        vocab_sizes=(8192, 4096),
        sample_rate=16_000,
        frame_rates=(50.0, None),
    ),
    output=AudioView.BICODEC,
)


LONGCAT = PinnedAudioTokenizerFactory(
    preset="longcat",
    artifact="meituan-longcat/LongCat-Audio-Codec",
    revision="5c2493c6c68959bd9ad4b06cc3df9292fc1d670f",
    spec=AudioTokenizerSpec(
        view=AudioView.LONGCAT.value,
        names=("semantic", "rvq_0", "rvq_1", "rvq_2"),
        vocab_sizes=(8192, 8100, 8100, 8100),
        sample_rate=16_000,
        frame_rates=(16_000 / 960,) * 4,
    ),
    output=AudioView.LONGCAT,
)

_TOKENIZERS = {
    descriptor.preset: descriptor
    for descriptor in (BICODEC, LONGCAT)
}


def audio_tokenizer(name: str) -> PinnedAudioTokenizerFactory:
    """Return one pinned tokenizer descriptor without loading its backend."""

    if not isinstance(name, str):
        raise TypeError("Audio tokenizer name must be a string.")
    try:
        return _TOKENIZERS[name]
    except KeyError as exc:
        available = ", ".join(sorted(_TOKENIZERS))
        raise ValueError(
            f"Unsupported audio tokenizer {name!r}; available tokenizers: {available}."
        ) from exc


__all__ = ["BICODEC", "LONGCAT", "audio_tokenizer"]
