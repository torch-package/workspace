"""Load canonical LibriTTS text-to-speech samples.

``load()`` returns a lazy :class:`anydataset.AnyDataset`.  On first access,
anydataset downloads a pinned Parquet distribution through its Hugging Face
source and stores it in the normal anydataset source cache.  The loader exposes
official LibriTTS split names while keeping the distribution repository,
configuration names and cache layout private.
"""

from __future__ import annotations

from functools import partial
from typing import Any

from anydataset import AnyDataset, Lang, Source, Spec
from anydataset.rowmap import sample_from_row
from anydataset.types import AudioMeta, AudioView, TextMeta, TextView

DEFAULT_SPLIT = "dev-clean"
DEFAULT_DATASET_REVISION = "35f26bdafa9883b5524f17931216af78632db8eb"

_HF_REPOSITORY = "mythicinfinity/libritts"
_SPLITS = {
    "dev-clean": ("dev.clean", "dev"),
    "dev-other": ("dev.other", "other"),
    "test-clean": ("test.clean", "clean"),
    "test-other": ("test.other", "other"),
    "train-clean-100": ("train.clean.100", "clean"),
    "train-clean-360": ("train.clean.360", "clean"),
    "train-other-500": ("train.other.500", "other"),
}
_RESERVED_LOAD_OPTIONS = frozenset(
    {
        "cache_dir",
        "config_name",
        "data_dir",
        "data_files",
        "name",
        "streaming",
        "trust_remote_code",
    }
)


def load(
    *,
    split: str = DEFAULT_SPLIT,
    revision: str = DEFAULT_DATASET_REVISION,
    **load_options: Any,
) -> AnyDataset:
    """Return one lazy canonical LibriTTS split.

    ``split`` uses the official LibriTTS spelling such as ``dev-clean`` or
    ``train-clean-100``.  The default ``dev-clean`` split is intended as a TTS
    validation dataset and selects the smallest upstream configuration that
    contains it.
    """

    hf_split, config_name = _split(split)
    options = _load_options(
        revision=revision,
        config_name=config_name,
        values=load_options,
    )
    return AnyDataset(
        Spec(
            source=Source.HF,
            path=_HF_REPOSITORY,
            split=hf_split,
            load_options=options,
        ),
        parse_fn=partial(
            sample_from_row,
            audio={
                "audio": AudioView.WAVEFORM,
                "speaker_id": AudioMeta.SPEAKER_ID,
            },
            text={"text_normalized": TextView.TEXT},
            text_values={TextMeta.LANG: Lang.EN},
        ),
    )


def _split(value: str) -> tuple[str, str]:
    if not isinstance(value, str):
        raise TypeError("LibriTTS split must be a string.")
    try:
        return _SPLITS[value]
    except KeyError as error:
        valid = ", ".join(sorted(_SPLITS))
        raise ValueError(f"LibriTTS split must be one of: {valid}.") from error


def _load_options(
    *,
    revision: str,
    config_name: str,
    values: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(revision, str):
        raise TypeError("LibriTTS dataset revision must be a string.")
    if not revision.strip():
        raise ValueError("LibriTTS dataset revision must not be empty.")
    conflicts = sorted(_RESERVED_LOAD_OPTIONS.intersection(values))
    if conflicts:
        names = ", ".join(conflicts)
        raise ValueError(f"LibriTTS load options must not override: {names}.")
    return {
        "config_name": config_name,
        "revision": revision,
        **values,
    }


__all__ = [
    "DEFAULT_DATASET_REVISION",
    "DEFAULT_SPLIT",
    "load",
]
