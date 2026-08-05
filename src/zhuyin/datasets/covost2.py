"""Load canonical CoVoST 2 speech-to-text translation samples.

``load()`` returns a lazy :class:`anydataset.AnyDataset`.  The first dataset
access downloads a pinned Parquet distribution through anydataset's Hugging
Face source and reuses its source cache thereafter.  The public contract is a
source waveform and transcript paired with target translation text; Hub
repository, configuration and cache layout remain private implementation
details.

The official CoVoST 2 Hugging Face script still requires a manually prepared
Common Voice 4 corpus.  This loader therefore uses a pinned distribution mirror
that embeds the audio and can be loaded without that manual prerequisite.
"""

from __future__ import annotations

from functools import partial
from typing import Any

from anydataset import AnyDataset, Lang, Source, Spec, remap_lang
from anydataset.rowmap import audio_map, sample_from_row, text_map
from anydataset.types import (
    AudioMeta,
    AudioView,
    Modality,
    Role,
    TextMeta,
    TextView,
)

DEFAULT_SPLIT = "validation"
DEFAULT_SOURCE_LANG = Lang.ZH
DEFAULT_TARGET_LANG = Lang.EN
DEFAULT_DATASET_REVISION = "17c8c81e331e7a6929118121771a58c7ef7331d8"

_HF_REPOSITORY = "fixie-ai/covost2"
_SPLITS = frozenset({"train", "validation", "test"})
_XX_EN = frozenset(
    {
        "ar",
        "ca",
        "cy",
        "de",
        "es",
        "et",
        "fa",
        "fr",
        "id",
        "it",
        "ja",
        "lv",
        "mn",
        "nl",
        "pt",
        "ru",
        "sl",
        "sv-SE",
        "ta",
        "tr",
        "zh-CN",
    }
)
_EN_XX = frozenset(
    {
        "ar",
        "ca",
        "cy",
        "de",
        "et",
        "fa",
        "id",
        "ja",
        "lv",
        "mn",
        "sl",
        "sv-SE",
        "ta",
        "tr",
        "zh-CN",
    }
)
_CONFIGS = frozenset(
    {f"{language}_en" for language in _XX_EN}
    | {f"en_{language}" for language in _EN_XX}
)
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
    source_lang: Lang | str = DEFAULT_SOURCE_LANG,
    target_lang: Lang | str = DEFAULT_TARGET_LANG,
    revision: str = DEFAULT_DATASET_REVISION,
    **load_options: Any,
) -> AnyDataset:
    """Return one lazy canonical CoVoST 2 split.

    The default is Chinese speech translated to English text on the validation
    split.  CoVoST configurations whose language is not representable by
    :class:`anydataset.Lang` fail during construction instead of dropping or
    weakening language metadata.
    """

    resolved_split = _split(split)
    source, target, config_name = _language_pair(source_lang, target_lang)
    options = _load_options(
        revision=revision,
        config_name=config_name,
        values=load_options,
    )
    return AnyDataset(
        Spec(
            source=Source.HF,
            path=_HF_REPOSITORY,
            split=resolved_split,
            load_options=options,
        ),
        parse_fn=partial(
            sample_from_row,
            items={
                (Role.SOURCE, Modality.AUDIO): audio_map(
                    {
                        "audio": AudioView.WAVEFORM,
                        "client_id": AudioMeta.SPEAKER_ID,
                    }
                ),
                (Role.SOURCE, Modality.TEXT): text_map(
                    {"sentence": TextView.TEXT},
                    values={TextMeta.LANG: source},
                ),
                (Role.TARGET, Modality.TEXT): text_map(
                    {"translation": TextView.TEXT},
                    values={TextMeta.LANG: target},
                ),
            },
        ),
    )


def _split(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("CoVoST2 split must be a string.")
    if value not in _SPLITS:
        valid = ", ".join(sorted(_SPLITS))
        raise ValueError(f"CoVoST2 split must be one of: {valid}.")
    return value


def _language_pair(
    source_lang: Lang | str,
    target_lang: Lang | str,
) -> tuple[Lang, Lang, str]:
    source_token = _language_token("source_lang", source_lang)
    target_token = _language_token("target_lang", target_lang)
    config_name = f"{source_token}_{target_token}"
    if config_name not in _CONFIGS:
        raise ValueError(
            "unsupported CoVoST2 language pair: "
            f"{source_token!r} -> {target_token!r}."
        )
    return (
        _canonical_lang("source_lang", source_token),
        _canonical_lang("target_lang", target_token),
        config_name,
    )


def _language_token(name: str, value: Lang | str) -> str:
    if isinstance(value, Lang):
        token = value.value
    elif isinstance(value, str):
        token = value.strip().lower().replace("_", "-")
        if not token:
            raise ValueError(f"CoVoST2 {name} must not be empty.")
    else:
        raise TypeError(f"CoVoST2 {name} must be a Lang or string.")
    if token in {"zh", "zh-cn"}:
        return "zh-CN"
    if token in {"sv", "sv-se"}:
        return "sv-SE"
    return token


def _canonical_lang(name: str, token: str) -> Lang:
    try:
        return remap_lang(token)
    except ValueError as error:
        raise ValueError(
            f"CoVoST2 {name} {token!r} exists upstream but cannot be represented "
            "by the current anydataset Lang enum."
        ) from error


def _load_options(
    *,
    revision: str,
    config_name: str,
    values: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(revision, str):
        raise TypeError("CoVoST2 dataset revision must be a string.")
    if not revision.strip():
        raise ValueError("CoVoST2 dataset revision must not be empty.")
    conflicts = sorted(_RESERVED_LOAD_OPTIONS.intersection(values))
    if conflicts:
        names = ", ".join(conflicts)
        raise ValueError(f"CoVoST2 load options must not override: {names}.")
    return {
        "config_name": config_name,
        "revision": revision,
        **values,
    }


__all__ = [
    "DEFAULT_DATASET_REVISION",
    "DEFAULT_SOURCE_LANG",
    "DEFAULT_SPLIT",
    "DEFAULT_TARGET_LANG",
    "load",
]
