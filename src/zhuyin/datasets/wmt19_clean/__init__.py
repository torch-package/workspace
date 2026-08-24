"""Load the prepared map-style WMT19 zh-en text dataset.

The public entrance returns a PyTorch map-style dataset whose samples use the
workspace-wide anydataset text schema. The physical artifact must be a
Hugging Face dataset saved with ``save_to_disk``; this package does not download
or stream WMT19 from the Hub.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any, TypedDict, cast

from anydataset.quality.rules import QualityChain, QualityLabel, Rule
from anydataset.quality.text import TextQuality, TextQualityProfile
from anydataset.quality.translation import TranslationQuality, TranslationQualityProfile
from anydataset.types import Lang, Modality, Role, Sample, TextItem, TextMeta, TextView
from torch.utils.data import Dataset

from zhuyin.env import Location, datasets_home, dynamic_home, location

DATASET_NAME = "wmt19_clean"
ROOT_ENV = "WMT19_CLEAN_ROOT"
DEFAULT_SPLIT = "train"


@dataclass(frozen=True)
class WMT19CleanFilterProfile:
    """Deterministic, strict quality thresholds for prepared zh-en WMT19."""

    min_text_chars: int = 2
    min_script_ratio: float = 0.80
    reject_script_ratio: float = 0.35
    min_script_chars: int = 4
    max_repeated_run: int = 16
    reject_min_ratio: float = 0.20
    review_min_ratio: float = 0.50
    review_max_ratio: float = 3.00
    reject_max_ratio: float = 8.00


DEFAULT_FILTER_PROFILE = WMT19CleanFilterProfile()


class FilterMetric(TypedDict):
    index: int
    decision: str
    flags: list[str]


class WMT19Clean(Dataset[Sample]):
    """Map one saved Hugging Face WMT19 split to logical text samples."""

    def __init__(self, dataset: Any, *, split: str = DEFAULT_SPLIT) -> None:
        self.dataset = dataset
        self.split = split

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Sample:
        row = self.dataset[index]
        translation = row["translation"]
        return {
            (Role.SOURCE, Modality.TEXT): TextItem(
                views={TextView.TEXT: translation["zh"]},
                meta={TextMeta.LANG: Lang.ZH},
            ),
            (Role.TARGET, Modality.TEXT): TextItem(
                views={TextView.TEXT: translation["en"]},
                meta={TextMeta.LANG: Lang.EN},
            ),
        }

    def filter(
        self,
        profile: WMT19CleanFilterProfile = DEFAULT_FILTER_PROFILE,
    ) -> WMT19Clean:
        """Return a strict deterministic quality-filtered view."""

        indexes, _metrics = filter_rows(self.dataset, profile=profile)
        return WMT19Clean(self.dataset.select(indexes), split=self.split)

    def sample_id(self, index: int) -> str:
        """Return the stable prepared-dataset ID used by WMT19-TTS export."""

        return f"{DATASET_NAME}/{self.split}/{index:08d}"

    def global_index(self, index: int) -> int:
        """Return the prepared-dataset position for one sample."""

        return index

    def universe_id(self) -> str:
        """Return the identity of this prepared WMT19 split."""

        return f"{DATASET_NAME}-source-v1:{self.split}"


def wmt19_clean(
    *,
    root: str | PathLike[str] | None = None,
    split: str = DEFAULT_SPLIT,
) -> WMT19Clean:
    """Load one prepared WMT19 clean split without enabling streaming."""

    split_path = dataset_root(root) / split
    if not split_path.is_dir():
        raise FileNotFoundError(f"WMT19 clean split does not exist: {split_path}")
    return WMT19Clean(_load_from_disk(split_path), split=split)


def dataset_root(root: str | PathLike[str] | None = None) -> Path:
    """Resolve the prepared WMT19 clean dataset root."""

    if root is not None:
        return Path(root).expanduser()
    override = os.environ.get(ROOT_ENV)
    if override is not None:
        if not override:
            raise ValueError(f"{ROOT_ENV} must not be empty.")
        return Path(override).expanduser()
    if location() is Location.US:
        return dynamic_home() / "datasets" / DATASET_NAME
    return datasets_home() / DATASET_NAME


def _load_from_disk(path: Path) -> Any:
    from datasets import load_from_disk

    return load_from_disk(str(path))


def filter_rows(
    dataset: Any,
    *,
    profile: WMT19CleanFilterProfile = DEFAULT_FILTER_PROFILE,
) -> tuple[list[int], list[FilterMetric]]:
    """Evaluate prepared rows and return accepted indexes plus audit metrics."""

    chain = _filter_chain(profile)
    accepted: list[int] = []
    metrics: list[FilterMetric] = []
    for index in range(len(dataset)):
        decision = chain(_sample_from_row(dataset[index]))
        flags = _flags(decision.metrics)
        label = cast(QualityLabel, decision.label).value
        metrics.append(
            {
                "index": index,
                "decision": label,
                "flags": flags,
            }
        )
        if label == "accept":
            accepted.append(index)
    return accepted, metrics


def _filter_chain(profile: WMT19CleanFilterProfile) -> QualityChain:
    text_profile = TextQualityProfile(
        min_chars=profile.min_text_chars,
        min_script_ratio=profile.min_script_ratio,
        reject_script_ratio=profile.reject_script_ratio,
        min_script_chars=profile.min_script_chars,
        max_repeated_run=profile.max_repeated_run,
    )
    translation_profile = TranslationQualityProfile(
        source_lang=Lang.ZH,
        target_lang=Lang.EN,
        reject_min_ratio=profile.reject_min_ratio,
        review_min_ratio=profile.review_min_ratio,
        review_max_ratio=profile.review_max_ratio,
        reject_max_ratio=profile.reject_max_ratio,
    )
    return QualityChain(
        (
            Rule("source_text", TextQuality(Role.SOURCE, Lang.ZH, text_profile)),
            Rule("target_text", TextQuality(Role.TARGET, Lang.EN, text_profile)),
            Rule("translation_pair", TranslationQuality(translation_profile)),
        )
    )


def _sample_from_row(row: Mapping[str, Any]) -> Sample:
    translation = row["translation"]
    return {
        (Role.SOURCE, Modality.TEXT): TextItem(
            views={TextView.TEXT: translation["zh"]},
            meta={TextMeta.LANG: Lang.ZH},
        ),
        (Role.TARGET, Modality.TEXT): TextItem(
            views={TextView.TEXT: translation["en"]},
            meta={TextMeta.LANG: Lang.EN},
        ),
    }


def _flags(metrics: Mapping[str, Any]) -> list[str]:
    flags = metrics.get("flags", [])
    if not isinstance(flags, Sequence) or isinstance(flags, (str, bytes)):
        raise TypeError("quality metrics flags must be a sequence of strings.")
    return [flag for flag in flags if isinstance(flag, str)]


__all__ = [
    "DATASET_NAME",
    "DEFAULT_SPLIT",
    "DEFAULT_FILTER_PROFILE",
    "WMT19CleanFilterProfile",
    "ROOT_ENV",
    "WMT19Clean",
    "dataset_root",
    "filter_rows",
    "wmt19_clean",
]
