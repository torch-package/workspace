"""Common commit boundary for Emilia pre-VQ targets and teacher layers.

The existing root and ``layers`` stores retain their formats. A group watermark
publishes only their shared prefix. On restart, the exclusive pair writer
rewinds index suffixes beyond that watermark, retaining immutable shard files.
Legacy stores without a watermark start at their longest aligned common prefix.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from anytrain.audio.codec.shards import atomic_json, read_index
from torch import Tensor, nn

from .pre_vq_store import PreVQAppendRecord, PreVQTargetWriter
from .teacher_layer_store import TeacherLayerAppendRecord, TeacherLayerWriter

_MARKER = "paired-prefix.json"


def committed_prefix(root: Path) -> int:
    """Read the common watermark, or the legacy common index extent."""
    try:
        value = json.loads((root / _MARKER).read_bytes())
    except FileNotFoundError:
        return min(
            len(read_index(root / "index.jsonl")), len(read_index(root / "layers" / "index.jsonl"))
        )
    if not isinstance(value, dict) or value.get("schema") != "zhuyin-pre-vq-pair-v1":
        raise ValueError("invalid pre-VQ pair commit schema.")
    count = value.get("completed_samples")
    if type(count) is not int or count < 0:
        raise ValueError("invalid pre-VQ pair committed prefix.")
    return count


class PreVQPairWriter:
    """Commit two outputs from one encoder pass as a recoverable unit."""

    def __init__(
        self,
        root: Path,
        manifest: Mapping[str, object],
        layer_manifest: Mapping[str, object],
        codebook: Tensor,
        *,
        model: nn.Module,
    ) -> None:
        self.root = root
        self._stack = ExitStack()
        try:
            # All pair writers acquire locks in the same order. The first lock
            # serializes pair recovery as well as normal production.
            self.targets = self._stack.enter_context(
                PreVQTargetWriter(root, manifest, codebook, model=model)
            )
            self.layers = self._stack.enter_context(
                TeacherLayerWriter(root / "layers", layer_manifest)
            )
            count = committed_prefix(root)
            rows = read_index(root / "index.jsonl")
            layers = read_index(root / "layers" / "index.jsonl")
            if count > min(len(rows), len(layers)):
                raise ValueError("pair watermark exceeds a committed store prefix.")
            for index in range(count):
                for field in ("source_index", "sample_id", "semantic_length"):
                    if rows[index].get(field) != layers[index].get(field):
                        raise ValueError(f"pre-VQ and layer indexes disagree at {index}: {field}.")
            # Publish the recovery boundary before hiding either suffix.
            self._publish(count)
            if self.targets.completed_samples != count or self.layers.completed_samples != count:
                warnings.warn(
                    f"Recovering pre-VQ pair to {count} committed samples; "
                    "unpublished suffixes will be regenerated.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            self.targets.truncate(count)
            self.layers.truncate(count)
            self.completed_samples = count
        except BaseException:
            self._stack.close()
            raise

    def _publish(self, count: int) -> None:
        atomic_json(
            self.root / _MARKER, {"schema": "zhuyin-pre-vq-pair-v1", "completed_samples": count}
        )

    def append(
        self, targets: Sequence[PreVQAppendRecord], layers: Sequence[TeacherLayerAppendRecord]
    ) -> None:
        if len(targets) != len(layers) or not targets:
            raise ValueError("pair append requires equal non-empty record sequences.")
        for target, layer in zip(targets, layers, strict=True):
            if (target.source_index, target.target.sample_id, target.semantic_length) != (
                layer.source_index,
                layer.target.sample_id,
                layer.semantic_length,
            ):
                raise ValueError("pair records must describe the same source samples.")
        self.targets.append(targets)
        self.layers.append(layers)
        self._publish(self.targets.completed_samples)
        self.completed_samples = self.targets.completed_samples

    def __enter__(self) -> PreVQPairWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self._stack.close()
