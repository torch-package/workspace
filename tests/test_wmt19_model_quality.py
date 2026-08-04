from __future__ import annotations

from typing import Any

from anydataset.quality.rules import QualityLabel
from anydataset.types import Lang, Modality, Role, TextItem, TextMeta, TextView

from zhuyin.datasets import _wmt19_model_quality as module


class _Pipeline:
    def __init__(self, task: str, calls: list[tuple[str, tuple[str, ...], dict[str, Any]]]):
        self.task = task
        self.calls = calls

    def __call__(self, texts: list[str], **kwargs: Any) -> list[Any]:
        self.calls.append((self.task, tuple(texts), kwargs))
        if self.task == "text2text-generation":
            return [
                {"generated_text": text if text != "错误很多" else "完全不同"} for text in texts
            ]
        scores = {
            "This is acceptable.": 0.95,
            "This stays acceptable.": 0.9,
            "Bad grammar sentence.": 0.4,
        }
        return [
            [
                {"label": "LABEL_0", "score": 1.0 - scores[text]},
                {"label": "LABEL_1", "score": scores[text]},
            ]
            for text in texts
        ]


def _sample(source: str, target: str):
    return {
        (Role.SOURCE, Modality.TEXT): TextItem(
            views={TextView.TEXT: source},
            meta={TextMeta.LANG: Lang.ZH},
        ),
        (Role.TARGET, Modality.TEXT): TextItem(
            views={TextView.TEXT: target},
            meta={TextMeta.LANG: Lang.EN},
        ),
    }


def test_model_quality_batches_gec_and_acceptability(
    monkeypatch,
) -> None:
    calls: list[tuple[str, tuple[str, ...], dict[str, Any]]] = []
    input_limits: list[int] = []

    def pipeline(task: str, **kwargs: Any) -> _Pipeline:
        input_limits.append(kwargs["input_max_length"])
        return _Pipeline(task, calls)

    monkeypatch.setattr(module, "_transformers_pipeline", pipeline)
    quality = module.ModelQualityFactory()()

    decisions = quality.call_batch(
        (
            _sample("你好世界", "This is acceptable."),
            _sample("错误很多", "This stays acceptable."),
            _sample("文本正常", "Bad grammar sentence."),
        )
    )

    assert tuple(decision.label for decision in decisions) == (
        QualityLabel.ACCEPT,
        QualityLabel.REVIEW,
        QualityLabel.REJECT,
    )
    assert [call[0] for call in calls] == [
        "text2text-generation",
        "text-classification",
    ]
    assert all(call[2]["batch_size"] == 3 for call in calls)
    assert "max_length" not in calls[0][2]
    assert input_limits == [
        module.GEC_MAX_INPUT_TOKENS,
        module.ACCEPTABILITY_MAX_INPUT_TOKENS,
    ]


def test_model_filter_rule_pins_identity() -> None:
    rule = module.model_filter_rule()

    assert rule.name == module.MODEL_FILTER_RULE
    assert rule.rule_id == module.MODEL_FILTER_RULE_ID
    assert rule.version == module.MODEL_FILTER_VERSION
    assert rule.content_id == module.MODEL_FILTER_CONTENT_ID
