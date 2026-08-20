"""Convert legacy LongCat code dictionaries into aligned code tensors.

This private service accepts the legacy stored LongCat layout: semantic codes
have shape ``[frame]`` and acoustic codes have shape ``[3, frame]``. It moves
the codebook axis last, right-trims the longer sequence, and returns one
``[frame, 4]`` tensor. It does not encode audio, use a codec model, or move
values to GPU.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from anydataset.types import AudioItem, AudioView, Modality, Sample
from torch import Tensor

MergeStats = tuple[int, int, int]


def merge_codes(payload: Any) -> tuple[Tensor, MergeStats]:
    """Merge one legacy semantic/acoustic payload after right trimming."""

    if not isinstance(payload, Mapping):
        raise TypeError("legacy LongCat payload must be a mapping.")
    semantic = payload.get("semantic_codes")
    acoustic = payload.get("acoustic_codes")
    if not isinstance(semantic, Tensor) or semantic.dim() != 1:
        raise ValueError("semantic_codes must have legacy shape [frame].")
    if not isinstance(acoustic, Tensor) or acoustic.dim() != 2 or acoustic.size(0) != 3:
        raise ValueError("acoustic_codes must have legacy shape [3, frame].")
    if semantic.dtype != acoustic.dtype:
        raise TypeError("semantic_codes and acoustic_codes must use the same dtype.")
    frames = min(semantic.size(0), acoustic.size(1))
    if frames == 0:
        raise ValueError("legacy LongCat payload must contain at least one frame.")
    merged = torch.cat(
        (semantic[:frames, None], acoustic[:, :frames].transpose(0, 1)), dim=-1
    ).contiguous()
    mismatch = int(semantic.size(0) != acoustic.size(1))
    return merged, (
        mismatch,
        semantic.size(0) - frames,
        acoustic.size(1) - frames,
    )


def convert_sample(sample: Sample) -> tuple[Sample, MergeStats]:
    """Convert every legacy LongCat audio view in one logical sample."""

    output: Sample = dict(sample)
    mismatch = 0
    trimmed_semantic = 0
    trimmed_acoustic = 0
    converted = 0
    for ref, item in sample.items():
        _, modality = ref
        if modality is not Modality.AUDIO or not isinstance(item, AudioItem):
            continue
        if AudioView.LONGCAT not in item.views:
            continue
        value, stats = merge_codes(item.views[AudioView.LONGCAT])
        views = dict(item.views)
        views[AudioView.LONGCAT] = value
        output[ref] = AudioItem(views=views, meta=item.meta)
        converted += 1
        mismatch += stats[0]
        trimmed_semantic += stats[1]
        trimmed_acoustic += stats[2]
    if converted == 0:
        raise ValueError("sample has no legacy LongCat audio view.")
    return output, (mismatch, trimmed_semantic, trimmed_acoustic)


__all__ = ["MergeStats", "convert_sample", "merge_codes"]
