"""Read the retired US-only WMT19 MOSS-TTS colddata export.

This compatibility entrance is intentionally separate from :class:`WMT19` and
its source-owned ``synthesize()`` chain.  It opens the historical sharded CSV
export in US colddata as-is; it does not materialize, filter, or align it with
the current WMT19 resource.  New workflows must use ``WMT19`` instead.
"""

from __future__ import annotations

from os import PathLike
from pathlib import Path
from typing import Any

from anydataset import AnyDataset, Spec
from anydataset.types import (
    AudioItem,
    AudioView,
    Lang,
    Modality,
    Role,
    TextItem,
    TextMeta,
    TextView,
)

from zhuyin.env import Location, dynamic_home, location

_COLDATA_ROOT = Path("/zoomai/colddata/video/yin.zhu/datasets/text_to_speech/moss_tts_us_export")
_LEGACY_DYNAMIC_ROOT = Path("train/text_to_speech/moss_tts_us_export")
_SOURCE = "sharded_csv"


def us_moss_tts(
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
) -> AnyDataset:
    """Open the retired US colddata waveform-and-text export read-only.

    ``root`` is only for an explicit mounted copy of this same export.  The
    compatibility API is unavailable outside the US location, and it never
    falls back to a current WMT19 speech store.
    """

    if location() is not Location.US:
        raise RuntimeError("US MOSS-TTS colddata compatibility is only available with LOCATION=us.")
    resolved = _COLDATA_ROOT if root is None else Path(root).expanduser()
    return AnyDataset(
        Spec(source=_SOURCE, path=str(resolved), split=_split(split)),
        parse_fn=_parse_row,
    )


def colddata_root() -> Path:
    """Return the fixed US colddata export root."""

    return _COLDATA_ROOT


def _split(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("US MOSS-TTS export split must be a non-empty string.")
    if Path(value).name != value or value in {".", ".."}:
        raise ValueError("US MOSS-TTS export split must be one relative path segment.")
    return value


def _parse_row(row: dict[str, str]) -> dict[tuple[Role, Modality], Any]:
    """Map one historical export row into the canonical paired speech schema."""

    try:
        return {
            (Role.SOURCE, Modality.AUDIO): AudioItem(
                views={AudioView.WAVEFORM: _load_audio(_audio_path(row["source/audio"]))}
            ),
            (Role.SOURCE, Modality.TEXT): TextItem(
                views={TextView.TEXT: row["source/text"]},
                meta={TextMeta.LANG: Lang(row["source/lang"])},
            ),
            (Role.TARGET, Modality.AUDIO): AudioItem(
                views={AudioView.WAVEFORM: _load_audio(_audio_path(row["target/audio"]))}
            ),
            (Role.TARGET, Modality.TEXT): TextItem(
                views={TextView.TEXT: row["target/text"]},
                meta={TextMeta.LANG: Lang(row["target/lang"])},
            ),
        }
    except Exception as error:
        raise ValueError(f"invalid US MOSS-TTS export row: {row}") from error


def _audio_path(value: str) -> str:
    path = Path(value)
    legacy_root = dynamic_home() / _LEGACY_DYNAMIC_ROOT
    if path.is_relative_to(legacy_root):
        path = _COLDATA_ROOT / path.relative_to(legacy_root)
    elif not path.is_relative_to(_COLDATA_ROOT):
        raise ValueError(
            "US MOSS-TTS audio path must be under the historical dynamic or colddata export root: "
            f"{value}"
        )
    return str(path).replace("/rank", "/train/shard")


def _load_audio(path: str) -> Any:
    import torchaudio

    return torchaudio.load(path)


__all__ = ["colddata_root", "us_moss_tts"]
