"""Workspace-pinned GLM feature adapter.

Extraction and result contracts belong to AnyTrain; this module selects the
workspace model artifact and preserves existing public imports.
"""

from __future__ import annotations

from anytrain.audio.codec.glm4.features import (
    PRE_VQ_EXTRACTION_POINT,
    PRE_VQ_IMPLEMENTATION_ID,
    DeterminismReport,
    EncoderPrefix,
    FeatureExtractJob,
    GLM4PreVQTokenizer,
    PaddedPreVQTargets,
    WhisperVQGeometry,
    codebook_sha256,
    nearest_codebook_ids,
    official_codebook_ids,
    whisper_vq_geometry,
)

__all__ = [
    "PRE_VQ_EXTRACTION_POINT",
    "PRE_VQ_IMPLEMENTATION_ID",
    "DeterminismReport",
    "EncoderPrefix",
    "FeatureExtractJob",
    "GLM4PreVQTokenizer",
    "PaddedPreVQTargets",
    "WhisperVQGeometry",
    "codebook_sha256",
    "nearest_codebook_ids",
    "official_codebook_ids",
    "whisper_vq_geometry",
    "glm4_pre_vq_tokenizer",
]


def glm4_pre_vq_tokenizer(
    device: str = "auto",
    *,
    verify_forward_tokens: bool = True,
) -> GLM4PreVQTokenizer:
    """Load the workspace-pinned GLM backend and expose its pre-VQ target API."""

    from zhuyin._model_factories import audio_tokenizer_factory

    provider = audio_tokenizer_factory("glm4")(device)
    tokenizer = getattr(provider, "tokenizer", None)
    backend = getattr(tokenizer, "backend", None)
    if backend is None:
        raise RuntimeError("workspace GLM-4 provider does not expose its tokenizer backend.")
    return GLM4PreVQTokenizer(
        backend,
        verify_forward_tokens=verify_forward_tokens,
    )
