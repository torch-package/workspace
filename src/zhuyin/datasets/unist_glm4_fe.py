"""Read GLM Whisper features aligned to UniST reconstructions.

Production lives in scripts.unist.glm4_input_features. This resource owns
asset paths, read-only coverage, and feature-store construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from anydataset.types import Role

from zhuyin.tokenizers.glm4_fe_store import (
    INDEX_NAME,
    GLM4InputFeaturesMaterializationStatus,
    GLM4InputFeaturesStore,
)

from ._feature_sources import index_count
from .unist_reconstruction import UniSTDecodedWaveform

_TARGET_DEFINITION = "reconstructed"


@dataclass(frozen=True)
class UniSTGLM4InputFeatures:
    """Append-only reconstructed-waveform GLM input_features resource."""

    waveform: UniSTDecodedWaveform
    role: Role = Role.SOURCE
    root: Path | None = None
    feature_dtype: str = "float32"

    def __post_init__(self) -> None:
        if self.role not in {Role.SOURCE, Role.TARGET}:
            raise ValueError("GLM input-features role must be source or target.")
        if self.feature_dtype not in {"float32", "float16", "bfloat16"}:
            raise ValueError("input-features dtype must be float32, float16, or bfloat16.")

    @property
    def output_dir(self) -> Path:
        if self.root is not None:
            return self.root
        role = str(getattr(self.role, "value", self.role))
        return (
            self.waveform._resource_root()
            / "glm4_input_features"
            / _TARGET_DEFINITION
            / role
            / self.waveform.source.split
        )

    def open(self) -> GLM4InputFeaturesStore:
        """Open the currently committed input-features prefix by stable sample ID."""

        return GLM4InputFeaturesStore(self.output_dir)

    def load(self) -> GLM4InputFeaturesStore:
        """Compatibility alias for :meth:`open`."""

        return self.open()

    def status(self) -> GLM4InputFeaturesMaterializationStatus:
        upstream = self.waveform.status()
        completed = index_count(self.output_dir / INDEX_NAME)
        if completed > upstream.completed_samples:
            raise RuntimeError("input-features coverage exceeds decoded-waveform coverage.")
        return GLM4InputFeaturesMaterializationStatus(
            output_dir=self.output_dir,
            available_source_samples=upstream.completed_samples,
            completed_samples=completed,
            sealed=upstream.sealed and completed == upstream.completed_samples,
        )


__all__ = ["UniSTGLM4InputFeatures"]
