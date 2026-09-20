"""Read GLM Whisper features aligned to original Emilia waveforms.

Production lives in scripts.emilia.glm4_input_features. This resource owns
asset paths, read-only coverage, and feature-store construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from zhuyin.env import asset_root
from zhuyin.tokenizers.glm4_fe_store import (
    INDEX_NAME,
    GLM4InputFeaturesMaterializationStatus,
    GLM4InputFeaturesStore,
)

from ._feature_sources import close, index_count
from .emilia import Emilia

_TARGET_DEFINITION = "original"


@dataclass(frozen=True)
class EmiliaGLM4InputFeatures:
    """Append-only original-waveform GLM input_features resource."""

    source: Emilia
    bicodec_root: Path | None = None
    root: Path | None = None
    feature_dtype: str = "float32"

    def __post_init__(self) -> None:
        if self.feature_dtype not in {"float32", "float16", "bfloat16"}:
            raise ValueError("input-features dtype must be float32, float16, or bfloat16.")

    @property
    def output_dir(self) -> Path:
        if self.root is not None:
            return self.root
        return (
            asset_root("emilia/glm4_input_features")
            / _TARGET_DEFINITION
            / self.source.language_name
            / self.source.split
        )

    def open(self) -> GLM4InputFeaturesStore:
        return GLM4InputFeaturesStore(self.output_dir)

    def load(self) -> GLM4InputFeaturesStore:
        return self.open()

    def upstream_status(self) -> GLM4InputFeaturesMaterializationStatus:
        """Return committed BiCodec coverage without rebuilding a sealed catalog."""

        view = self.source.tokenize("bicodec", root=self.bicodec_root)
        live = view.open_live(timeout=None, poll_interval=1.0)
        try:
            completed = len(live)
            sealed = getattr(live, "catalog_sealed", None)
            if sealed is None:
                sealed = bool(getattr(live, "sealed", False))
            if type(sealed) is not bool:
                raise TypeError("BiCodec live reader sealed flag must be a boolean.")
            return GLM4InputFeaturesMaterializationStatus(
                output_dir=Path(view.output_dir),
                available_source_samples=completed,
                completed_samples=completed,
                sealed=sealed,
            )
        finally:
            close(live)

    def status(self) -> GLM4InputFeaturesMaterializationStatus:
        upstream = self.upstream_status()
        completed = index_count(self.output_dir / INDEX_NAME)
        if completed > upstream.completed_samples:
            raise RuntimeError("input-features coverage exceeds committed BiCodec coverage.")
        return GLM4InputFeaturesMaterializationStatus(
            output_dir=self.output_dir,
            available_source_samples=upstream.completed_samples,
            completed_samples=completed,
            sealed=upstream.sealed and completed == upstream.completed_samples,
        )


__all__ = ["EmiliaGLM4InputFeatures"]
