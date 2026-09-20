"""Read original-waveform Emilia pre-VQ targets and aligned teacher layers.

The source and default paths remain resource-owned. Production and manifest
creation live in scripts.emilia.pre_vq_targets; readers expose only the common
committed prefix of both outputs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from zhuyin.env import asset_root
from zhuyin.tokenizers.pre_vq_pair import committed_prefix
from zhuyin.tokenizers.pre_vq_store import (
    INDEX_NAME,
    PreVQMaterializationStatus,
    PreVQTargetStore,
    audit_length_contract,
)
from zhuyin.tokenizers.teacher_layer_store import (
    INDEX_NAME as LAYER_INDEX_NAME,
)
from zhuyin.tokenizers.teacher_layer_store import (
    TeacherLayerStore,
)

from ._feature_sources import close, index_count
from .emilia import Emilia

_TARGET_DEFINITION = "original"
_DEFAULT_LAYER_IDS = (8, 16)


@dataclass(frozen=True)
class EmiliaPreVQTargets:
    """Append-only original-waveform GLM pre-VQ target resource.

    ``produce`` also writes teacher layers 8/16 under ``output_dir/layers`` in
    the same encoder pass, so aux training does not need a separate FE store.
    """

    source: Emilia
    bicodec_root: Path | None = None
    root: Path | None = None
    feature_dtype: str = "float32"
    layer_ids: tuple[int, ...] = _DEFAULT_LAYER_IDS

    def __post_init__(self) -> None:
        if self.feature_dtype not in {"float32", "float16", "bfloat16"}:
            raise ValueError("pre-VQ feature dtype must be float32, float16, or bfloat16.")
        if not self.layer_ids:
            raise ValueError("layer_ids must not be empty.")
        if tuple(sorted(set(self.layer_ids))) != tuple(sorted(self.layer_ids)):
            raise ValueError("layer_ids must be unique.")
        if any(
            isinstance(layer_id, bool) or not isinstance(layer_id, int) or layer_id <= 0
            for layer_id in self.layer_ids
        ):
            raise ValueError("layer_ids must be positive integers.")

    @property
    def output_dir(self) -> Path:
        if self.root is not None:
            return self.root
        return (
            asset_root("emilia/pre_vq")
            / _TARGET_DEFINITION
            / self.source.language_name
            / self.source.split
        )

    @property
    def layer_dir(self) -> Path:
        return self.output_dir / "layers"

    def open(self) -> PreVQTargetStore:
        return PreVQTargetStore(self.output_dir, limit=committed_prefix(self.output_dir))

    def open_layers(self) -> TeacherLayerStore:
        return TeacherLayerStore(self.layer_dir, limit=committed_prefix(self.output_dir))

    def upstream_status(self) -> PreVQMaterializationStatus:
        """Return committed BiCodec-token coverage that bounds pre-VQ produce.

        Uses ``open_live`` so a still-appending BiCodec view does not rebuild its
        full sealed catalog (``status()`` can stall for minutes on Emilia EN).
        """

        view = self.source.tokenize("bicodec", root=self.bicodec_root)
        live = view.open_live(timeout=None, poll_interval=1.0)
        try:
            completed = len(live)
            sealed = getattr(live, "catalog_sealed", None)
            if sealed is None:
                sealed = bool(getattr(live, "sealed", False))
            if type(sealed) is not bool:
                raise TypeError("BiCodec live reader sealed flag must be a boolean.")
            return PreVQMaterializationStatus(
                output_dir=Path(view.output_dir),
                available_source_samples=completed,
                completed_samples=completed,
                sealed=sealed,
            )
        finally:
            close(live)

    def status(self) -> PreVQMaterializationStatus:
        upstream = self.upstream_status()
        completed = committed_prefix(self.output_dir)
        if completed > min(
            index_count(self.output_dir / INDEX_NAME),
            index_count(self.layer_dir / LAYER_INDEX_NAME),
        ):
            raise RuntimeError("pair watermark exceeds committed store coverage.")
        if completed > upstream.completed_samples:
            raise RuntimeError("pre-VQ coverage exceeds committed BiCodec coverage.")
        return PreVQMaterializationStatus(
            output_dir=self.output_dir,
            available_source_samples=upstream.completed_samples,
            completed_samples=completed,
            sealed=upstream.sealed and completed == upstream.completed_samples,
        )

    def audit_lengths(self) -> Mapping[str, object]:
        return audit_length_contract(self.open().records())


__all__ = ["EmiliaPreVQTargets"]
