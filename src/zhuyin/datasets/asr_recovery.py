"""CoVoST2 ASR-recovery: sealed keep table joined to published token views.

Training tasks ``ASR_COT`` / ``S2TT_COT`` expect::

    (SOURCE, AUDIO)  composed glm4 semantic + bicodec global
    (SOURCE, TEXT)   true transcript
    (DEFAULT, TEXT)  draft / false ASR hyp
    (TARGET, TEXT)   gold translation

Physical seal (v1)::

    $STATIC_HOME/datasets/asr_recovery/covost2/<config>/<split>/<revision>/
      manifest.json
      keep.jsonl
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any, cast, final, override

from anydataset import remap_lang
from anydataset.dataset import MapStyleABC
from anydataset.types import (
    AudioItem,
    AudioView,
    Lang,
    Modality,
    Role,
    Sample,
    TextItem,
    TextMeta,
    TextView,
)
from torch import Tensor

from zhuyin.datasets.covost2 import CoVoST2
from zhuyin.env import asset_root

DEFAULT_SPLIT = "train"
DEFAULT_SOURCE_LANG = Lang.EN
DEFAULT_TARGET_LANG = Lang.ZH
DEFAULT_REVISION = "r53-46b-covost2-en-zh-strict-v1"
_KEEP_SCHEMA = "speech-to-speech-asr-recovery-keep-v1"
_SEAL_SCHEMA = "speech-to-speech-asr-recovery-seal-v1"


@dataclass(frozen=True)
class CoVoST2AsrRecovery:
    """Immutable CoVoST2 ASR-recovery resource over one sealed keep revision."""

    split: str = DEFAULT_SPLIT
    source_lang: Lang | str = DEFAULT_SOURCE_LANG
    target_lang: Lang | str = DEFAULT_TARGET_LANG
    revision: str = DEFAULT_REVISION
    root: str | PathLike[str] | None = None
    clean_ratio: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.clean_ratio, (int, float)) or isinstance(self.clean_ratio, bool):
            raise TypeError("clean_ratio must be a float.")
        if not 0.0 <= float(self.clean_ratio) <= 1.0:
            raise ValueError("clean_ratio must be within [0, 1].")

    def load(self) -> MapStyleABC:
        """Open sealed keep rows joined to glm4+bicodec SOURCE speech codes."""

        seal_dir = self._seal_dir()
        manifest_path = seal_dir / "manifest.json"
        keep_path = seal_dir / "keep.jsonl"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"ASR-recovery seal missing manifest: {manifest_path}. "
                "Produce with speech-to-speech/jobs/088/14_seal_covost2_en_asr_recovery.sh "
                "or jobs/088/16_seal_covost2_zh_asr_recovery.sh"
            )
        if not keep_path.is_file():
            raise FileNotFoundError(f"ASR-recovery seal missing keep.jsonl: {keep_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema") != _SEAL_SCHEMA:
            raise ValueError(
                f"unexpected ASR-recovery seal schema at {manifest_path}: "
                f"{manifest.get('schema')!r}"
            )
        if str(manifest.get("revision")) != self.revision:
            raise ValueError(
                f"seal revision mismatch: resource={self.revision!r} "
                f"manifest={manifest.get('revision')!r}"
            )
        keeps = _load_keeps(keep_path)
        if not keeps:
            raise RuntimeError(f"ASR-recovery seal is empty: {keep_path}")

        resource = CoVoST2(
            split=self.split,
            source_lang=self.source_lang,
            target_lang=self.target_lang,
        )
        glm4 = resource.tokenize("glm4").open()
        try:
            bicodec = resource.tokenize("bicodec").open()
        except BaseException:
            _close(glm4)
            raise
        try:
            return _JoinedCoVoST2AsrRecovery(
                keeps=keeps,
                glm4=glm4,
                bicodec=bicodec,
                source_lang=_lang(self.source_lang),
                target_lang=_lang(self.target_lang),
                revision=self.revision,
                seal_dir=seal_dir,
                clean_ratio=float(self.clean_ratio),
            )
        except BaseException:
            _close(bicodec)
            _close(glm4)
            raise

    def _seal_dir(self) -> Path:
        config_name = CoVoST2(
            split=self.split,
            source_lang=self.source_lang,
            target_lang=self.target_lang,
        ).config_name
        relative = Path("covost2") / config_name / self.split / self.revision
        if self.root is not None:
            return Path(self.root).expanduser() / relative
        return asset_root("asr_recovery/covost2") / relative


@final
class _JoinedCoVoST2AsrRecovery(MapStyleABC):
    """Index keep rows; random-access CoVoST2 token stores by sealed ``index``."""

    def __init__(
        self,
        *,
        keeps: Sequence[Mapping[str, Any]],
        glm4: MapStyleABC,
        bicodec: MapStyleABC,
        source_lang: Lang,
        target_lang: Lang,
        revision: str,
        seal_dir: Path,
        clean_ratio: float = 0.0,
    ) -> None:
        self._keeps = tuple(keeps)
        self._glm4 = glm4
        self._bicodec = bicodec
        self._source_lang = source_lang
        self._target_lang = target_lang
        self._revision = revision
        self._seal_dir = seal_dir
        self._clean_ratio = clean_ratio
        self._count = len(self._keeps)
        self._closed = False
        n_g, n_b = len(glm4), len(bicodec)
        if n_g == 0 or n_b == 0:
            raise RuntimeError(
                f"CoVoST2 tokenized views empty for ASR-recovery join (glm4={n_g}, bicodec={n_b})."
            )
        if n_g != n_b:
            raise RuntimeError(
                f"CoVoST2 glm4/bicodec length mismatch for ASR-recovery: {n_g} vs {n_b}."
            )
        self._store_len = n_g

    def __len__(self) -> int:
        self._ensure_open()
        return self._count

    @override
    def __getitem__(self, index: int) -> Sample:
        keep = self._keep(index)
        covost_index = int(keep["index"])
        if covost_index < 0 or covost_index >= self._store_len:
            raise IndexError(
                f"sealed covost2 index {covost_index} out of range for store len={self._store_len}"
            )
        glm4_sample = self._glm4[covost_index]
        bicodec_sample = self._bicodec[covost_index]
        source_audio = _compose_source_audio(
            glm4_sample[(Role.SOURCE, Modality.AUDIO)],
            bicodec_sample[(Role.SOURCE, Modality.AUDIO)],
        )
        source_text = str(keep["source_ref"])
        target_text = str(keep["target_ref"])
        asr_hyp = str(keep["asr_hyp"])
        if self._clean_ratio > 0.0 and _clean_draw(
            int(keep["index"]), int(keep["sample_k"]), self._clean_ratio
        ):
            asr_hyp = source_text
        return cast(
            Sample,
            {
                (Role.SOURCE, Modality.AUDIO): source_audio,
                (Role.SOURCE, Modality.TEXT): _text(source_text, self._source_lang),
                (Role.TARGET, Modality.TEXT): _text(target_text, self._target_lang),
                (Role.DEFAULT, Modality.TEXT): _text(asr_hyp, self._source_lang),
            },
        )

    def sample_id(self, index: int) -> str:
        keep = self._keep(index)
        return f"asr-recovery:{self._revision}:{int(keep['index'])}:{int(keep['sample_k'])}"

    def universe_id(self) -> str | None:
        return (
            f"asr-recovery:covost2:{self._revision}:n={self._count}"
            f":clean={self._clean_ratio}:{self._seal_dir}"
        )

    def cost_row(self, index: int) -> dict[str, int]:
        keep = self._keep(index)
        covost_index = int(keep["index"])
        audio = self._glm4[covost_index][(Role.SOURCE, Modality.AUDIO)]
        if not isinstance(audio, AudioItem):
            raise TypeError("glm4 SOURCE audio must be AudioItem.")
        frames = int(audio.frame_codes(AudioView.GLM4).shape[0])
        return {"frames": frames}

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        _close(self._glm4)
        _close(self._bicodec)

    def _keep(self, index: int) -> Mapping[str, Any]:
        self._ensure_open()
        position = index if index >= 0 else index + self._count
        if position < 0 or position >= self._count:
            raise IndexError("ASR-recovery dataset index out of range")
        return self._keeps[position]

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("ASR-recovery dataset is closed.")


def _clean_draw(index: int, sample_k: int, ratio: float) -> bool:
    """Deterministic per-row Bernoulli draw for clean-draft mixing."""
    digest = hashlib.sha256(f"{index}:{sample_k}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < ratio


def _load_keeps(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("schema") != _KEEP_SCHEMA:
                raise ValueError(f"{path}:{line_no}: unexpected keep schema {row.get('schema')!r}")
            for key in ("index", "sample_k", "source_ref", "target_ref", "asr_hyp"):
                if key not in row:
                    raise ValueError(f"{path}:{line_no}: missing {key}")
            rows.append(row)
    return rows


def _compose_source_audio(glm4_audio: object, bicodec_audio: object) -> AudioItem:
    if not isinstance(glm4_audio, AudioItem):
        raise TypeError("glm4 SOURCE audio must be an AudioItem.")
    if not isinstance(bicodec_audio, AudioItem):
        raise TypeError("bicodec SOURCE audio must be an AudioItem.")
    glm4_audio.frame_codes(AudioView.GLM4)
    bicodec_audio.semantic_global()
    views = _merge_mapping(bicodec_audio.views, glm4_audio.views, name="audio views")
    meta = _merge_mapping(bicodec_audio.meta, glm4_audio.meta, name="audio metadata")
    return AudioItem(views=views, meta=meta)


def _merge_mapping(
    base: Mapping[Any, Any],
    incoming: Mapping[Any, Any],
    *,
    name: str,
) -> dict[Any, Any]:
    result = dict(base)
    for key, value in incoming.items():
        if key in result and not _same_value(result[key], value):
            raise ValueError(f"composed {name} conflict at {key!r}.")
        result[key] = value
    return result


def _same_value(left: object, right: object) -> bool:
    if isinstance(left, Tensor) or isinstance(right, Tensor):
        return (
            isinstance(left, Tensor)
            and isinstance(right, Tensor)
            and bool(left.shape == right.shape)
            and bool((left == right).all().item())
        )
    try:
        result = left == right
    except (TypeError, ValueError):
        return False
    return result if isinstance(result, bool) else False


def _text(value: str, language: Lang) -> TextItem:
    return TextItem(
        views={TextView.TEXT: value},
        meta={TextMeta.LANG: language},
    )


def _lang(value: Lang | str) -> Lang:
    if isinstance(value, Lang):
        return value
    return remap_lang(value)


def _close(dataset: object) -> None:
    close = getattr(dataset, "close", None)
    if callable(close):
        close()


__all__ = [
    "DEFAULT_REVISION",
    "DEFAULT_SOURCE_LANG",
    "DEFAULT_SPLIT",
    "DEFAULT_TARGET_LANG",
    "CoVoST2AsrRecovery",
]
