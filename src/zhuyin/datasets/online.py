"""Cheap online CPU safety nets for workspace datasets.

Reuse anydataset ``RejectReplaceDataset`` after offline selection. Predicates
must stay metadata-only and low reject-rate; frequent rejects belong in
committed selections, not larger online buffers.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum
from typing import Any

from anydataset.dataset import MapStyleABC
from anydataset.filter import FilterDecision, FilterPredicate, RejectReplaceDataset
from anydataset.filter.types import FilterOutput
from anydataset.types import AudioItem, AudioMeta, Modality, Role, Sample

_ACCEPT = "accept"
_DEFAULT_ROLES = (Role.SOURCE, Role.TARGET)


def max_duration(
    seconds: float,
    *,
    roles: Sequence[Role] = _DEFAULT_ROLES,
) -> FilterPredicate:
    """Accept samples whose audio ``DURATION`` meta is <= ``seconds`` for each role.

    Missing ``AudioMeta.DURATION`` raises. Waveforms are never decoded.
    """

    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        raise TypeError("seconds must be a float.")
    limit = float(seconds)
    if limit <= 0.0:
        raise ValueError("seconds must be > 0.")
    resolved = tuple(Role(role) for role in roles)
    if not resolved:
        raise ValueError("roles must be non-empty.")

    def predicate(sample: Sample) -> bool:
        for role in resolved:
            key = (role, Modality.AUDIO)
            try:
                item = sample[key]
            except KeyError as exc:
                raise KeyError(
                    f"sample is missing audio for role {role.value!r}; "
                    "max_duration requires that role."
                ) from exc
            if not isinstance(item, AudioItem):
                raise TypeError(
                    f"sample audio for role {role.value!r} must be AudioItem."
                )
            if AudioMeta.DURATION not in item.meta:
                raise KeyError(
                    f"sample audio for role {role.value!r} is missing "
                    f"{AudioMeta.DURATION.value!r}; migrate store duration meta "
                    "before using max_duration."
                )
            duration = item.meta[AudioMeta.DURATION]
            if isinstance(duration, bool) or not isinstance(duration, (int, float)):
                raise TypeError(
                    f"sample audio {AudioMeta.DURATION.value!r} for role "
                    f"{role.value!r} must be a float."
                )
            if float(duration) > limit:
                return False
        return True

    return predicate


def reject_replace(
    dataset: MapStyleABC,
    *predicates: FilterPredicate,
    **kwargs: Any,
) -> RejectReplaceDataset:
    """Wrap ``dataset`` with ``RejectReplaceDataset`` under an AND of predicates."""

    if not predicates:
        raise ValueError("reject_replace requires at least one predicate.")
    predicate = predicates[0] if len(predicates) == 1 else _all(predicates)
    return RejectReplaceDataset(dataset, predicate, **kwargs)


def _all(predicates: Sequence[FilterPredicate]) -> FilterPredicate:
    def predicate(sample: Sample) -> bool:
        return all(_accepted(item(sample)) for item in predicates)

    return predicate


def _accepted(value: FilterOutput) -> bool:
    if isinstance(value, FilterDecision):
        return _label(value.label) == _ACCEPT
    return _label(value) == _ACCEPT


def _label(value: object) -> str:
    if isinstance(value, bool):
        return _ACCEPT if value else "reject"
    if isinstance(value, Enum):
        enum_value = value.value
        return enum_value if isinstance(enum_value, str) else value.name
    if isinstance(value, str):
        if value == "":
            raise ValueError("filter label must not be empty.")
        return value
    raise TypeError("filter predicate must return bool, str, Enum, or FilterDecision.")


__all__ = ["max_duration", "reject_replace"]
