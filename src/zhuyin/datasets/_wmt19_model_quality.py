"""WMT19-specific batched neural quality rules.

The model policy belongs to workspace because it pins WMT19 language roles,
model revisions, thresholds and cache identity.  Transformers are imported
lazily inside filter workers so importing dataset loaders stays lightweight.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from typing import Any, cast

from anydataset import FilterRule, Lang, Preset
from anydataset.filter import FilterDecision
from anydataset.quality import QualityChain, Rule
from anydataset.quality.rules import QualityLabel
from anydataset.types import Modality, Role, Sample, TextItem, TextMeta, TextView

MODEL_FILTER_RULE = "wmt19_zh_en_model_quality_v1"
MODEL_FILTER_RULE_ID = "wmt19_zh_en_model_quality"
MODEL_FILTER_VERSION = "1"

GEC_MODEL = "shibing624/mengzi-t5-base-chinese-correction"
GEC_MODEL_REVISION = "e770b823df9e3ca89759f45685e5ed248236dcfb"
GEC_MAX_EDIT_RATIO = 0.05
GEC_MAX_INPUT_TOKENS = 256
GEC_MAX_NEW_TOKENS = 256

ACCEPTABILITY_MODEL = "textattack/roberta-base-CoLA"
ACCEPTABILITY_MODEL_REVISION = "3ccf3a400f2fa75ff257eac171047603ffbe84f1"
ACCEPTABILITY_MIN_SCORE = 0.7
ACCEPTABILITY_MAX_INPUT_TOKENS = 256

_FILTER_DEVICE_ENV = "ANYDATASET_FILTER_DEVICE"
_SPACE_RE = re.compile(r"\s+")
_ACCEPT_LABELS = frozenset({"1", "LABEL_1", "ACCEPT", "ACCEPTABLE"})
_REJECT_LABELS = frozenset({"0", "LABEL_0", "REJECT", "UNACCEPTABLE"})


def _content_id() -> str:
    payload = {
        "acceptability": {
            "max_input_tokens": ACCEPTABILITY_MAX_INPUT_TOKENS,
            "min_score": ACCEPTABILITY_MIN_SCORE,
            "model": ACCEPTABILITY_MODEL,
            "revision": ACCEPTABILITY_MODEL_REVISION,
        },
        "gec": {
            "max_edit_ratio": GEC_MAX_EDIT_RATIO,
            "max_input_tokens": GEC_MAX_INPUT_TOKENS,
            "max_new_tokens": GEC_MAX_NEW_TOKENS,
            "model": GEC_MODEL,
            "revision": GEC_MODEL_REVISION,
        },
        "order": ["source_zh_gec", "target_acceptability"],
        "preset": Preset.WMT19.value,
        "source_lang": Lang.ZH.value,
        "target_lang": Lang.EN.value,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


MODEL_FILTER_CONTENT_ID = _content_id()


@dataclass(frozen=True)
class ModelQualityFactory:
    """Create the pinned model-v1 predicate inside one filter worker."""

    device_env: str = _FILTER_DEVICE_ENV

    def __call__(self) -> QualityChain:
        device = os.environ.get(self.device_env, "cpu")
        return QualityChain(
            (
                Rule("source_zh_gec", BatchedChineseGEC(device=device)),
                Rule(
                    "target_acceptability",
                    BatchedTextAcceptability(device=device),
                ),
            )
        )


def model_filter_rule() -> FilterRule:
    """Return the immutable model-v1 filter identity and factory."""

    return FilterRule(
        MODEL_FILTER_RULE,
        ModelQualityFactory(),
        rule_id=MODEL_FILTER_RULE_ID,
        version=MODEL_FILTER_VERSION,
        content_id=MODEL_FILTER_CONTENT_ID,
    )


class BatchedChineseGEC:
    """Score source Chinese text with one batched correction model."""

    def __init__(self, *, device: str) -> None:
        self.device = device
        self._pipeline: Any | None = None

    def __call__(self, sample: Sample) -> FilterDecision:
        return self.call_batch((sample,))[0]

    def call_batch(self, samples: tuple[Sample, ...]) -> tuple[FilterDecision, ...]:
        states = tuple(_text(sample, Role.SOURCE, Lang.ZH) for sample in samples)
        selected = tuple(
            index for index, state in enumerate(states) if state.valid and state.lang == Lang.ZH
        )
        corrected: dict[int, str] = {}
        if selected:
            texts = [states[index].text for index in selected]
            outputs = self._corrector()(
                texts,
                batch_size=len(texts),
                truncation=True,
                max_new_tokens=GEC_MAX_NEW_TOKENS,
                do_sample=False,
                num_beams=1,
            )
            values = _generated_texts(outputs, len(texts))
            corrected.update(zip(selected, values, strict=True))

        return tuple(
            _gec_decision(state, corrected.get(index)) for index, state in enumerate(states)
        )

    def _corrector(self) -> Any:
        if self._pipeline is None:
            self._pipeline = _transformers_pipeline(
                "text2text-generation",
                model=GEC_MODEL,
                revision=GEC_MODEL_REVISION,
                device=self.device,
                input_max_length=GEC_MAX_INPUT_TOKENS,
            )
        return self._pipeline


class BatchedTextAcceptability:
    """Score target English text with one batched CoLA classifier."""

    def __init__(self, *, device: str) -> None:
        self.device = device
        self._pipeline: Any | None = None

    def __call__(self, sample: Sample) -> FilterDecision:
        return self.call_batch((sample,))[0]

    def call_batch(self, samples: tuple[Sample, ...]) -> tuple[FilterDecision, ...]:
        states = tuple(_text(sample, Role.TARGET, Lang.EN) for sample in samples)
        selected = tuple(
            index for index, state in enumerate(states) if state.valid and state.lang == Lang.EN
        )
        scores: dict[int, float] = {}
        if selected:
            texts = [states[index].text for index in selected]
            outputs = self._classifier()(
                texts,
                batch_size=len(texts),
                truncation=True,
                max_length=ACCEPTABILITY_MAX_INPUT_TOKENS,
                top_k=None,
            )
            values = _acceptability_scores(outputs, len(texts))
            scores.update(zip(selected, values, strict=True))

        return tuple(
            _acceptability_decision(state, scores.get(index)) for index, state in enumerate(states)
        )

    def _classifier(self) -> Any:
        if self._pipeline is None:
            self._pipeline = _transformers_pipeline(
                "text-classification",
                model=ACCEPTABILITY_MODEL,
                revision=ACCEPTABILITY_MODEL_REVISION,
                device=self.device,
                input_max_length=ACCEPTABILITY_MAX_INPUT_TOKENS,
            )
        return self._pipeline


@dataclass(frozen=True)
class _Text:
    text: str
    lang: Lang
    valid: bool


def _text(sample: Sample, role: Role, expected: Lang) -> _Text:
    item = sample.get((role, Modality.TEXT))
    if not isinstance(item, TextItem):
        return _Text(text="", lang=expected, valid=False)
    value = item.views.get(TextView.TEXT)
    lang = item.meta.get(TextMeta.LANG, expected)
    if not isinstance(lang, Lang):
        raise TypeError("WMT19 TextMeta.LANG must be a Lang value.")
    if not isinstance(value, str):
        return _Text(text="", lang=lang, valid=False)
    return _Text(text=value, lang=lang, valid=True)


def _gec_decision(state: _Text, corrected: str | None) -> FilterDecision:
    flags: list[str] = []
    edit_count: int | None = None
    edit_ratio: float | None = None
    if state.lang != Lang.ZH:
        flags.append("source_lang_mismatch")
    if not state.valid:
        flags.append("source_invalid_text")
    if not flags:
        if corrected is None:
            raise RuntimeError("Chinese GEC batch output is missing one selected sample.")
        source = _normalize(state.text)
        corrected = _normalize(corrected)
        edit_count = _edit_distance(source, corrected)
        edit_ratio = edit_count / max(_nonspace_len(source), 1)
        if edit_ratio > GEC_MAX_EDIT_RATIO:
            flags.append("source_gec_edit_ratio_high")
    label = QualityLabel.REJECT if flags else QualityLabel.ACCEPT
    return FilterDecision(
        label=label,
        metrics={
            "decision": label.value,
            "flags": flags,
            "items": [
                {
                    "role": Role.SOURCE.value,
                    "text": state.text,
                    "corrected_text": corrected,
                    "lang": state.lang.value,
                    "expected_lang": Lang.ZH.value,
                    "gec_model": GEC_MODEL,
                    "gec_model_revision": GEC_MODEL_REVISION,
                    "gec_edit_count": edit_count,
                    "gec_edit_ratio": None if edit_ratio is None else round(edit_ratio, 6),
                    "flags": flags,
                }
            ],
        },
    )


def _acceptability_decision(state: _Text, score: float | None) -> FilterDecision:
    flags: list[str] = []
    if state.lang != Lang.EN:
        flags.append("target_lang_mismatch")
    if not state.valid:
        flags.append("target_invalid_text")
    if not flags:
        if score is None:
            raise RuntimeError("text acceptability batch output is missing one selected sample.")
        if score < ACCEPTABILITY_MIN_SCORE:
            flags.append("target_acceptability_low")
    label = QualityLabel.REJECT if flags else QualityLabel.ACCEPT
    return FilterDecision(
        label=label,
        metrics={
            "decision": label.value,
            "flags": flags,
            "items": [
                {
                    "role": Role.TARGET.value,
                    "text": state.text,
                    "lang": state.lang.value,
                    "expected_lang": Lang.EN.value,
                    "acceptability_model": ACCEPTABILITY_MODEL,
                    "acceptability_model_revision": ACCEPTABILITY_MODEL_REVISION,
                    "acceptability_score": None if score is None else round(score, 6),
                    "flags": flags,
                }
            ],
        },
    )


def _transformers_pipeline(
    task: str,
    *,
    model: str,
    revision: str,
    device: str,
    input_max_length: int,
) -> Any:
    try:
        import torch
        from transformers import pipeline
    except ImportError as error:
        raise ImportError(
            "WMT19 model_v1 requires torch and transformers in the runtime."
        ) from error
    kwargs: dict[str, Any] = {
        "device": device,
        "model": model,
        "revision": revision,
    }
    if device.startswith("cuda"):
        kwargs["dtype"] = torch.bfloat16
    value = cast(Any, pipeline)(task, **kwargs)
    value.tokenizer.model_max_length = input_max_length
    return value


def _generated_texts(output: Any, count: int) -> tuple[str, ...]:
    rows = _batch_rows(output, count)
    values: list[str] = []
    for row in rows:
        value = next(
            (
                row[key]
                for key in ("generated_text", "summary_text", "translation_text", "text")
                if isinstance(row.get(key), str)
            ),
            None,
        )
        if not isinstance(value, str):
            raise ValueError("Chinese GEC model output requires generated text.")
        values.append(value)
    return tuple(values)


def _acceptability_scores(output: Any, count: int) -> tuple[float, ...]:
    groups = _batch_groups(output, count)
    return tuple(_acceptability_score(group) for group in groups)


def _acceptability_score(rows: list[dict[str, Any]]) -> float:
    accept = [_score(row) for row in rows if _label(row) in _ACCEPT_LABELS]
    if accept:
        return max(accept)
    reject = [_score(row) for row in rows if _label(row) in _REJECT_LABELS]
    if reject:
        return 1.0 - max(reject)
    labels = ", ".join(sorted(_label(row) for row in rows))
    raise ValueError(f"unsupported text acceptability labels: {labels}.")


def _batch_rows(output: Any, count: int) -> tuple[dict[str, Any], ...]:
    groups = _batch_groups(output, count)
    rows: list[dict[str, Any]] = []
    for group in groups:
        if not group:
            raise ValueError("model output group must not be empty.")
        rows.append(group[0])
    return tuple(rows)


def _batch_groups(output: Any, count: int) -> tuple[list[dict[str, Any]], ...]:
    if isinstance(output, dict):
        output = [output]
    if not isinstance(output, list) or not output:
        raise TypeError("batched model output must be a non-empty list.")
    if count == 1 and all(isinstance(row, dict) for row in output):
        return (output,)
    if len(output) != count:
        raise ValueError(f"batched model returned {len(output)} outputs for {count} inputs.")
    groups: list[list[dict[str, Any]]] = []
    for value in output:
        if isinstance(value, dict):
            groups.append([value])
            continue
        if (
            not isinstance(value, list)
            or not value
            or not all(isinstance(row, dict) for row in value)
        ):
            raise TypeError("each batched model output must contain mapping rows.")
        groups.append(value)
    return tuple(groups)


def _label(row: dict[str, Any]) -> str:
    value = row.get("label")
    if not isinstance(value, str) or not value:
        raise ValueError("text acceptability output requires a label.")
    return value.upper()


def _score(row: dict[str, Any]) -> float:
    value = row.get("score")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("text acceptability output requires a numeric score.")
    score = float(value)
    if not 0.0 <= score <= 1.0:
        raise ValueError("text acceptability score must be between zero and one.")
    return score


def _normalize(value: str) -> str:
    return _SPACE_RE.sub(" ", value).strip()


def _nonspace_len(value: str) -> int:
    return sum(1 for char in value if not char.isspace())


def _edit_distance(source: str, target: str) -> int:
    try:
        from rapidfuzz.distance.Levenshtein import distance
    except ImportError:
        return _python_edit_distance(source, target)
    return int(distance(source, target))


def _python_edit_distance(source: str, target: str) -> int:
    if source == target:
        return 0
    previous = list(range(len(target) + 1))
    for source_index, source_char in enumerate(source, start=1):
        current = [source_index]
        for target_index, target_char in enumerate(target, start=1):
            current.append(
                min(
                    previous[target_index] + 1,
                    current[target_index - 1] + 1,
                    previous[target_index - 1] + int(source_char != target_char),
                )
            )
        previous = current
    return previous[-1]


__all__ = [
    "ACCEPTABILITY_MAX_INPUT_TOKENS",
    "ACCEPTABILITY_MIN_SCORE",
    "ACCEPTABILITY_MODEL",
    "ACCEPTABILITY_MODEL_REVISION",
    "GEC_MAX_EDIT_RATIO",
    "GEC_MAX_INPUT_TOKENS",
    "GEC_MAX_NEW_TOKENS",
    "GEC_MODEL",
    "GEC_MODEL_REVISION",
    "MODEL_FILTER_CONTENT_ID",
    "MODEL_FILTER_RULE",
    "MODEL_FILTER_RULE_ID",
    "MODEL_FILTER_VERSION",
    "ModelQualityFactory",
    "model_filter_rule",
]
