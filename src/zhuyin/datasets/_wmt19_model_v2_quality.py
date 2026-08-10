"""High-recall WMT19 zh-en quality filtering with a bilingual scorer.

The policy starts from raw WMT19 pairs.  Public anydataset text predicates
provide deterministic findings, while a pinned Bicleaner AI checkpoint scores
whether the English and Chinese sides are mutual translations.  The module
owns the WMT19-specific label policy and compact audit metrics; it does not
change anydataset's shared quality-rule semantics.

Model inference is an optional heavyweight path.  It requires
``bicleaner-ai==3.6`` and TensorFlow, imported only inside filter workers.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from anydataset import FilterRule, Lang, Preset
from anydataset.filter import FilterDecision
from anydataset.quality import TextQuality, TranslationQuality
from anydataset.quality.rules import QualityLabel
from anydataset.types import Modality, Role, Sample, TextItem, TextMeta, TextView

MODEL_V2_FILTER_RULE = "wmt19_zh_en_model_quality_v2"
MODEL_V2_FILTER_RULE_ID = "wmt19_zh_en_model_quality"
MODEL_V2_FILTER_VERSION = "2"

BICLEANER_PACKAGE_VERSION = "3.6"
BICLEANER_MODEL = "bitextor/bicleaner-ai-full-en-zh"
BICLEANER_MODEL_REVISION = "7bed823cb30402e331d3d653b3898bbc1b38a386"
BICLEANER_ACCEPT_MIN_SCORE = 0.45
BICLEANER_REJECT_MAX_SCORE = 0.2
BICLEANER_THRESHOLD_MARGIN = 0.001

_FILTER_DEVICE_ENV = "ANYDATASET_FILTER_DEVICE"
_REPLACEMENT_CHAR = "\ufffd"
_SPACE_RE = re.compile(r"\s+")
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9])[+-]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
)
_GROUPED_NUMBER_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_DECIMAL_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?$")
_SCALED_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?P<number>[+-]?(?:\d{1,3}(?:[,\s]\d{3})+|\d+)(?:\.\d+)?)"
    r"[\s-]*(?P<scale>万多亿|万亿|亿|万|thousand|million|billion|trillion)"
    r"(?![A-Za-z])",
    re.IGNORECASE,
)
_ZH_CENTURY_DECADE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?P<century>\d{1,2})\s*世纪\s*"
    r"(?P<decade>\d{1,2})\s*年代"
)
_ZH_MONTH_RE = re.compile(r"(?<!\d)(?P<month>1[0-2]|0?[1-9])\s*月份?")
_EN_MONTH_RE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\b"
)
_UNICODE_FRACTION_RE = re.compile(r"\d+\N{FRACTION SLASH}\d+")
_SCALE_MULTIPLIERS = {
    "万": Decimal(10_000),
    "亿": Decimal(100_000_000),
    "万亿": Decimal(1_000_000_000_000),
    "万多亿": Decimal(1_000_000_000_000),
    "thousand": Decimal(1_000),
    "million": Decimal(1_000_000),
    "billion": Decimal(1_000_000_000),
    "trillion": Decimal(1_000_000_000_000),
}
_EN_MONTHS = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}
_STRICT_PLACEHOLDER_RE = re.compile(
    r"(\{[^{}\s]+\}|%\([^)]+\)[#0+\-]?\d*(?:\.\d+)?[diouxXeEfFgGcrs]"
    r"(?![A-Za-z])|%[#0+\-]?\d*(?:\.\d+)?[diouxXeEfFgGcrs](?![A-Za-z]))"
)

_HARD_TEXT_FLAGS = frozenset(
    {
        "source_invalid_text",
        "source_empty_text",
        "source_long_repeated_run",
        "source_lang_mismatch",
        "target_invalid_text",
        "target_empty_text",
        "target_long_repeated_run",
        "target_lang_mismatch",
    }
)
_SOFT_TEXT_FLAGS = frozenset(
    {
        "source_script_low",
        "source_script_mismatch",
        "source_control_chars",
        "target_script_low",
        "target_script_mismatch",
        "target_control_chars",
    }
)
_HARD_PAIR_FLAGS = frozenset(
    {
        "invalid_pair_text",
        "target_extremely_short",
        "target_extremely_long",
        "html_tag_mismatch",
    }
)
_SOFT_PAIR_FLAGS = frozenset(
    {
        "target_short",
        "target_long",
        "identical_text",
    }
)


def _content_id() -> str:
    payload = {
        "bicleaner": {
            "accept_min_score": BICLEANER_ACCEPT_MIN_SCORE,
            "model": BICLEANER_MODEL,
            "package_version": BICLEANER_PACKAGE_VERSION,
            "reject_max_score": BICLEANER_REJECT_MAX_SCORE,
            "revision": BICLEANER_MODEL_REVISION,
            "source_lang": Lang.EN.value,
            "threshold_margin": BICLEANER_THRESHOLD_MARGIN,
            "target_lang": Lang.ZH.value,
        },
        "hard_pair_flags": sorted(_HARD_PAIR_FLAGS),
        "hard_text_flags": sorted(_HARD_TEXT_FLAGS),
        "identical_text_policy": "stripped_exact_match_review_v1",
        "number_policy": "cross_lingual_numeric_value_multiset_review_v4",
        "preset": Preset.WMT19.value,
        "replacement_char_policy": "review_v1",
        "soft_pair_flags": sorted(_SOFT_PAIR_FLAGS),
        "soft_text_flags": sorted(_SOFT_TEXT_FLAGS),
        "strict_placeholder_policy": "printf_or_braced_mismatch_reject_v1",
        "wmt_source_lang": Lang.ZH.value,
        "wmt_target_lang": Lang.EN.value,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


MODEL_V2_FILTER_CONTENT_ID = _content_id()


@dataclass(frozen=True)
class ModelV2QualityFactory:
    """Create the pinned model-v2 predicate inside one filter worker."""

    device_env: str = _FILTER_DEVICE_ENV

    def __call__(self) -> ModelV2Quality:
        return ModelV2Quality(device=os.environ.get(self.device_env, "cpu"))


def model_v2_filter_rule() -> FilterRule:
    """Return the immutable model-v2 filter identity and factory."""

    return FilterRule(
        MODEL_V2_FILTER_RULE,
        ModelV2QualityFactory(),
        rule_id=MODEL_V2_FILTER_RULE_ID,
        version=MODEL_V2_FILTER_VERSION,
        content_id=MODEL_V2_FILTER_CONTENT_ID,
    )


class ModelV2Quality:
    """Combine deterministic WMT19 findings with batched bitext scoring."""

    def __init__(self, *, device: str) -> None:
        self.device = device
        self._source_quality = TextQuality(Role.SOURCE, Lang.ZH)
        self._target_quality = TextQuality(Role.TARGET, Lang.EN)
        self._translation_quality = TranslationQuality.from_preset(
            Preset.WMT19,
            source_lang=Lang.ZH,
            target_lang=Lang.EN,
        )
        self._scorer: _BicleanerScorer | None = None

    def __call__(self, sample: Sample) -> FilterDecision:
        return self.call_batch((sample,))[0]

    def call_batch(self, samples: Sequence[Sample]) -> tuple[FilterDecision, ...]:
        samples = tuple(samples)
        if not samples:
            return ()
        states = tuple(self._state(sample) for sample in samples)
        selected = tuple(index for index, state in enumerate(states) if not state.hard_flags)
        scores: dict[int, float] = {}
        if selected:
            # The published checkpoint is English -> Chinese, so WMT's target
            # and source sides are intentionally passed in reverse order.
            english = tuple(states[index].target for index in selected)
            chinese = tuple(states[index].source for index in selected)
            values = self._bicleaner()(english, chinese)
            scores.update(zip(selected, values, strict=True))
        return tuple(_decision(state, scores.get(index)) for index, state in enumerate(states))

    def _state(self, sample: Sample) -> _State:
        source = _text(sample, Role.SOURCE, Lang.ZH)
        target = _text(sample, Role.TARGET, Lang.EN)
        text_flags = _flags(self._source_quality(sample)) + _flags(self._target_quality(sample))
        pair_flags = _flags(self._translation_quality(sample))
        hard = [flag for flag in text_flags if flag in _HARD_TEXT_FLAGS]
        hard.extend(flag for flag in pair_flags if flag in _HARD_PAIR_FLAGS)
        soft = [flag for flag in text_flags if flag in _SOFT_TEXT_FLAGS]
        soft.extend(flag for flag in pair_flags if flag in _SOFT_PAIR_FLAGS)
        if _REPLACEMENT_CHAR in source:
            soft.append("source_replacement_chars")
        if _REPLACEMENT_CHAR in target:
            soft.append("target_replacement_chars")
        if source.strip() == target.strip():
            soft.append("identical_text")

        if _counts(_strict_placeholders(source)) != _counts(_strict_placeholders(target)):
            hard.append("strict_placeholder_mismatch")
        source_numbers, target_numbers = _number_value_pair(source, target)
        if source_numbers != target_numbers:
            soft.append("number_value_mismatch")

        source_chars = _nonspace_len(source)
        target_chars = _nonspace_len(target)
        ratio = 0.0 if source_chars == 0 else target_chars / source_chars
        return _State(
            source=source,
            target=target,
            source_chars=source_chars,
            target_chars=target_chars,
            char_ratio=ratio,
            hard_flags=_unique(hard),
            soft_flags=_unique(soft),
        )

    def _bicleaner(self) -> _BicleanerScorer:
        if self._scorer is None:
            self._scorer = _BicleanerScorer(device=self.device)
        return self._scorer


@dataclass(frozen=True)
class _State:
    source: str
    target: str
    source_chars: int
    target_chars: int
    char_ratio: float
    hard_flags: tuple[str, ...]
    soft_flags: tuple[str, ...]


class _BicleanerScorer:
    def __init__(self, *, device: str) -> None:
        self.device = device
        self._classifier: Any | None = None

    def __call__(
        self,
        english: Sequence[str],
        chinese: Sequence[str],
    ) -> tuple[float, ...]:
        classifier = self._load()
        try:
            output = classifier.predict(
                list(english),
                list(chinese),
                batch_size=len(english),
                calibrated=True,
                raw=False,
                verbose=0,
            )
        except Exception as error:
            if _tensorflow_oom(error):
                raise RuntimeError("CUDA out of memory in WMT19 Bicleaner inference.") from error
            raise
        return _scores(output, len(english))

    def _load(self) -> Any:
        if self._classifier is None:
            self._classifier = _load_bicleaner_classifier(self.device)
        return self._classifier


def _load_bicleaner_classifier(device: str) -> Any:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    try:
        tf = importlib.import_module("tensorflow")
        yaml = importlib.import_module("yaml")
        bicleaner = importlib.import_module("bicleaner_ai")
        bicleaner_models = importlib.import_module("bicleaner_ai.models")
        huggingface_hub = importlib.import_module("huggingface_hub")
    except ImportError as error:
        raise ImportError(
            "WMT19 model_v2 requires bicleaner-ai==3.6 and TensorFlow; "
            "install the workspace 'wmt19-model-v2' extra."
        ) from error
    package_version = bicleaner.__version__
    if package_version != BICLEANER_PACKAGE_VERSION:
        raise RuntimeError(
            "WMT19 model_v2 requires bicleaner-ai=="
            f"{BICLEANER_PACKAGE_VERSION}, got {package_version}."
        )
    _configure_tensorflow(tf, device)
    model_dir = Path(
        huggingface_hub.snapshot_download(
            repo_id=BICLEANER_MODEL,
            revision=BICLEANER_MODEL_REVISION,
        )
    )
    metadata_path = model_dir / "metadata.yaml"
    try:
        metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    except OSError as error:
        raise RuntimeError(f"failed to read Bicleaner metadata: {metadata_path}.") from error
    if not isinstance(metadata, Mapping):
        raise TypeError("Bicleaner metadata must be a mapping.")
    if metadata.get("source_lang") != Lang.EN.value or metadata.get("target_lang") != Lang.ZH.value:
        raise RuntimeError("pinned Bicleaner model must declare the en-zh language pair.")
    settings = metadata.get("classifier_settings")
    if not isinstance(settings, Mapping):
        raise TypeError("Bicleaner metadata classifier_settings must be a mapping.")
    classifier = bicleaner_models.BCXLMRoberta(str(model_dir), dict(settings))
    classifier.load()
    return classifier


def _configure_tensorflow(tf: Any, device: str) -> None:
    physical = tuple(tf.config.list_physical_devices("GPU"))
    if device == "cpu":
        tf.config.set_visible_devices([], "GPU")
        return
    prefix = "cuda:"
    if not device.startswith(prefix) or not device.removeprefix(prefix).isdecimal():
        raise ValueError(f"WMT19 model_v2 device must be cpu or cuda:<index>, got {device!r}.")
    index = int(device.removeprefix(prefix))
    if index >= len(physical):
        raise RuntimeError(
            f"WMT19 model_v2 requested {device}, but TensorFlow found {len(physical)} GPUs."
        )
    selected = physical[index]
    tf.config.set_visible_devices([selected], "GPU")
    tf.config.experimental.set_memory_growth(selected, True)


def _decision(state: _State, score: float | None) -> FilterDecision:
    flags = list(state.hard_flags + state.soft_flags)
    if state.hard_flags:
        label = QualityLabel.REJECT
    else:
        if score is None:
            raise RuntimeError("Bicleaner batch output is missing one selected sample.")
        if score < BICLEANER_REJECT_MAX_SCORE - BICLEANER_THRESHOLD_MARGIN:
            flags.append("bicleaner_score_reject")
            label = QualityLabel.REJECT
        elif score < BICLEANER_ACCEPT_MIN_SCORE + BICLEANER_THRESHOLD_MARGIN:
            flags.append("bicleaner_score_review")
            if _near_bicleaner_threshold(score):
                flags.append("bicleaner_score_threshold_margin")
            label = QualityLabel.REVIEW
        elif state.soft_flags:
            label = QualityLabel.REVIEW
        else:
            label = QualityLabel.ACCEPT
    return FilterDecision(
        label=label,
        metrics={
            "decision": label.value,
            "flags": flags,
            "bicleaner_score": None if score is None else round(score, 6),
            "source_chars": state.source_chars,
            "target_chars": state.target_chars,
            "char_ratio": round(state.char_ratio, 6),
        },
    )


def _text(sample: Sample, role: Role, expected: Lang) -> str:
    item = sample.get((role, Modality.TEXT))
    if not isinstance(item, TextItem):
        return ""
    lang = item.meta.get(TextMeta.LANG, expected)
    if not isinstance(lang, Lang):
        raise TypeError("WMT19 TextMeta.LANG must be a Lang value.")
    value = item.views.get(TextView.TEXT)
    return value if isinstance(value, str) else ""


def _flags(decision: FilterDecision) -> list[str]:
    value = decision.metrics.get("flags")
    if not isinstance(value, list) or not all(isinstance(flag, str) for flag in value):
        raise TypeError("anydataset quality metrics must include string flags.")
    return value


def _strict_placeholders(value: str) -> tuple[str, ...]:
    return tuple(match.group(0) for match in _STRICT_PLACEHOLDER_RE.finditer(value))


def _number_values(value: str, lang: Lang, counterpart: str) -> Counter[str]:
    if lang == Lang.ZH:
        return _number_value_pair(value, counterpart)[0]
    if lang == Lang.EN:
        return _number_value_pair(counterpart, value)[1]
    raise ValueError(f"WMT19 number values require zh or en, got {lang.value!r}.")


def _number_value_pair(source: str, target: str) -> tuple[Counter[str], Counter[str]]:
    source = _numeric_text(source)
    target = _numeric_text(target)
    months = _zh_months(source) & _en_months(target) if "月" in source else set()
    return (
        _normalized_number_values(source, Lang.ZH, months),
        _normalized_number_values(target, Lang.EN, months),
    )


def _normalized_number_values(
    value: str,
    lang: Lang,
    months: set[int],
) -> Counter[str]:
    values: list[str] = []
    spans: list[tuple[int, int]] = []

    if lang == Lang.ZH and "世纪" in value and "年代" in value:
        for match in _ZH_CENTURY_DECADE_RE.finditer(value):
            century = int(match.group("century"))
            decade = int(match.group("decade"))
            if century > 0 and decade < 100:
                values.append(str((century - 1) * 100 + decade))
                spans.append((match.start(), match.end()))

    lowered = value.lower() if lang == Lang.EN else ""
    has_scale = (
        "万" in value or "亿" in value
        if lang == Lang.ZH
        else "illion" in lowered or "thousand" in lowered
    )
    if has_scale:
        for match in _SCALED_NUMBER_RE.finditer(value):
            number = match.group("number").replace(",", "")
            number = _SPACE_RE.sub("", number)
            try:
                scaled = Decimal(number) * _SCALE_MULTIPLIERS[match.group("scale").lower()]
            except InvalidOperation:
                continue
            values.append(_decimal(scaled))
            spans.append((match.start(), match.end()))

    if months:
        month_matches = _ZH_MONTH_RE.finditer(value) if lang == Lang.ZH else _EN_MONTH_RE.finditer(value)
        for match in month_matches:
            month = (
                int(match.group("month"))
                if lang == Lang.ZH
                else _EN_MONTHS[match.group(0)]
            )
            if month in months:
                values.append(str(month))
                if lang == Lang.ZH:
                    spans.append((match.start(), match.end()))

    remaining = _masked(value, spans) if spans else value
    values.extend(_number(match.group(0)) for match in _NUMBER_RE.finditer(remaining))
    return Counter(values)


def _numeric_text(value: str) -> str:
    if "\N{FULLWIDTH HYPHEN-MINUS}" in value:
        value = value.replace("\N{FULLWIDTH HYPHEN-MINUS}", "\N{EN DASH}")
    normalized = value if value.isascii() else unicodedata.normalize("NFKC", value)
    if "\N{FRACTION SLASH}" in normalized:
        return _UNICODE_FRACTION_RE.sub(" ", normalized)
    return normalized


def _zh_months(value: str) -> set[int]:
    return {int(match.group("month")) for match in _ZH_MONTH_RE.finditer(value)}


def _en_months(value: str) -> set[int]:
    return {_EN_MONTHS[match.group(0)] for match in _EN_MONTH_RE.finditer(value)}


def _number(value: str) -> str:
    if _GROUPED_NUMBER_RE.fullmatch(value) is not None:
        value = value.replace(",", "")
    if _DECIMAL_RE.fullmatch(value) is not None:
        try:
            return _decimal(Decimal(value))
        except InvalidOperation:
            pass
    return value


def _decimal(value: Decimal) -> str:
    return format(value.normalize(), "f")


def _masked(value: str, spans: Sequence[tuple[int, int]]) -> str:
    masked = list(value)
    for start, end in spans:
        masked[start:end] = " " * (end - start)
    return "".join(masked)


def _counts(values: Sequence[str]) -> Counter[str]:
    return Counter(values)


def _nonspace_len(value: str) -> int:
    return sum(1 for char in _SPACE_RE.sub("", value))


def _unique(values: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


def _scores(output: Any, count: int) -> tuple[float, ...]:
    if hasattr(output, "tolist"):
        output = output.tolist()
    if isinstance(output, (str, bytes)) or not isinstance(output, Sequence):
        raise TypeError("Bicleaner output must be an ordered sequence.")
    if len(output) != count:
        raise ValueError(f"Bicleaner returned {len(output)} scores for {count} inputs.")
    scores: list[float] = []
    for row in output:
        if hasattr(row, "tolist"):
            row = row.tolist()
        if not isinstance(row, (str, bytes)) and isinstance(row, Sequence):
            if len(row) != 1:
                raise ValueError("Bicleaner score rows must contain one value.")
            row = row[0]
        if isinstance(row, bool) or not isinstance(row, (int, float)):
            raise TypeError("Bicleaner scores must be numeric.")
        score = float(row)
        if not 0.0 <= score <= 1.0:
            raise ValueError("Bicleaner scores must be between zero and one.")
        scores.append(score)
    return tuple(scores)


def _tensorflow_oom(error: BaseException) -> bool:
    name = type(error).__name__.lower()
    message = str(error).lower()
    return "resourceexhausted" in name or "out of memory" in message or "oom" in message


def _near_bicleaner_threshold(score: float) -> bool:
    return any(
        abs(score - threshold) <= BICLEANER_THRESHOLD_MARGIN
        for threshold in (BICLEANER_REJECT_MAX_SCORE, BICLEANER_ACCEPT_MIN_SCORE)
    )


__all__ = [
    "BICLEANER_ACCEPT_MIN_SCORE",
    "BICLEANER_MODEL",
    "BICLEANER_MODEL_REVISION",
    "BICLEANER_PACKAGE_VERSION",
    "BICLEANER_REJECT_MAX_SCORE",
    "BICLEANER_THRESHOLD_MARGIN",
    "MODEL_V2_FILTER_CONTENT_ID",
    "MODEL_V2_FILTER_RULE",
    "MODEL_V2_FILTER_RULE_ID",
    "MODEL_V2_FILTER_VERSION",
    "ModelV2Quality",
    "ModelV2QualityFactory",
    "model_v2_filter_rule",
]
