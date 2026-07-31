"""Load prepared Common Voice datasets.

This module exposes the physical Common Voice dataset entrance used by local
speech experiments. Experiment-specific resources such as speaker vocabularies
or run directories stay outside this loader. Callers choose only the dataset
root and split; language, corpus version and TSV layout are inferred from the
Common Voice directory structure.
"""

from __future__ import annotations

from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from zhuyin.env import datasets_home

if TYPE_CHECKING:
    from anydataset.presets.common_voice import CommonVoice
else:
    CommonVoice = Any


DEFAULT_SPLIT = "train"
DATASET_NAME = "common_voice"


class _Root(NamedTuple):
    """Resolved Common Voice root information."""

    path: Path
    language: str | None = None


def common_voice(
    *,
    root: str | PathLike[str] | None = None,
    split: str = DEFAULT_SPLIT,
) -> CommonVoice:
    """Load one Common Voice split."""

    from anydataset import AnyDataset, Preset

    resolved = _root(root)
    return cast(
        "CommonVoice",
        AnyDataset.preset(
            Preset.COMMON_VOICE,
            root=resolved.path,
            split=split,
            language=resolved.language,
        ),
    )


def dataset_root(root: str | PathLike[str] | None = None) -> Path:
    """Resolve the Common Voice root."""

    if root is not None:
        return _expand(root)

    return datasets_home() / DATASET_NAME


def _root(root: str | PathLike[str] | None = None) -> _Root:
    path = dataset_root(root)
    return _Root(path=path, language=_language_from_root(path))


def _language_from_root(root: Path) -> str | None:
    if root.parent.name.startswith("cv-corpus-"):
        return root.name
    return None


def _expand(value: str | PathLike[str]) -> Path:
    return Path(value).expanduser()
