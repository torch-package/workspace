from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import pytest
from anydataset.filter import FilterDecision
from anydataset.quality import BicleanerAIScorer, QualityLabel
from anydataset.quality import text as text_quality
from anydataset.types import Lang, Modality, Role, TextItem, TextMeta, TextView

from zhuyin.datasets.wmt19 import _quality as module
from zhuyin.datasets.wmt19 import wmt19
from zhuyin.models import Artifact, ArtifactState


class _Scorer:
    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.calls: list[tuple[tuple[str, ...], tuple[str, ...]]] = []

    def call_batch(
        self,
        source: Sequence[str],
        target: Sequence[str],
    ) -> tuple[float, ...]:
        english = tuple(source)
        chinese = tuple(target)
        self.calls.append((english, chinese))
        return tuple(self.scores[text] for text in english)


class _PreparedScorer(_Scorer):
    def __init__(self, scores: dict[str, float]) -> None:
        super().__init__(scores)
        self.prepare_calls: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
        self.score_calls: list[tuple[tuple[str, ...], tuple[str, ...]]] = []

    def prepare_batch(
        self,
        source: Sequence[str],
        target: Sequence[str],
    ) -> object:
        value = (tuple(source), tuple(target))
        self.prepare_calls.append(value)
        return value

    def score_prepared(self, prepared: object) -> tuple[float, ...]:
        source, target = cast(tuple[tuple[str, ...], tuple[str, ...]], prepared)
        source = tuple(source)
        target = tuple(target)
        self.score_calls.append((source, target))
        return tuple(self.scores[text] for text in source)


def _sample(source: str, target: str) -> dict[Any, Any]:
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


def _flags(decision: FilterDecision) -> list[str]:
    value = decision.metrics["flags"]
    assert isinstance(value, list)
    assert all(isinstance(flag, str) for flag in value)
    return [flag for flag in value if isinstance(flag, str)]


def test_model_v1_uses_one_shared_batch_per_chain_rule(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    correct_calls: list[tuple[tuple[str, ...], dict[str, Any]]] = []
    score_calls: list[tuple[tuple[str, ...], dict[str, Any]]] = []
    ensures: list[Artifact] = []
    paths = {
        module.WMT19_GEC: tmp_path / module.WMT19_GEC.name / module.WMT19_GEC.revision,
        module.WMT19_COLA: tmp_path / module.WMT19_COLA.name / module.WMT19_COLA.revision,
    }

    def ensure(artifact: Artifact, **kwargs: Any) -> Path:
        assert kwargs == {}
        ensures.append(artifact)
        return paths[artifact]

    def correct_batch(
        texts: Sequence[str],
        **kwargs: Any,
    ) -> tuple[str, ...]:
        values = tuple(texts)
        correct_calls.append((values, kwargs))
        return tuple("完全不同" if text == "错误很多" else text for text in values)

    def score_batch(
        texts: Sequence[str],
        **kwargs: Any,
    ) -> tuple[float, ...]:
        values = tuple(texts)
        score_calls.append((values, kwargs))
        scores = {
            "This is acceptable.": 0.95,
            "This stays acceptable.": 0.9,
            "Bad grammar sentence.": 0.4,
        }
        return tuple(scores[text] for text in values)

    monkeypatch.setattr(text_quality, "_correct_batch", correct_batch)
    monkeypatch.setattr(text_quality, "_score_batch", score_batch)
    monkeypatch.setattr(Artifact, "ensure", ensure)
    quality = module.ModelV1Factory()()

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
    assert correct_calls == [
        (
            ("你好世界", "错误很多", "文本正常"),
            {
                "model": str(paths[module.WMT19_GEC]),
                "revision": None,
                "device": "cpu",
                "max_length": module.GEC_MAX_INPUT_TOKENS,
                "max_new_tokens": module.GEC_MAX_NEW_TOKENS,
                "do_sample": False,
                "num_beams": 1,
                "dtype": None,
            },
        )
    ]
    assert score_calls == [
        (
            (
                "This is acceptable.",
                "This stays acceptable.",
                "Bad grammar sentence.",
            ),
            {
                "model": str(paths[module.WMT19_COLA]),
                "revision": None,
                "device": "cpu",
                "max_length": module.ACCEPTABILITY_MAX_INPUT_TOKENS,
                "dtype": None,
            },
        )
    ]
    assert ensures == [module.WMT19_GEC, module.WMT19_COLA]


def test_model_v1_artifact_paths_and_rule_identity_are_read_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MODELS_HOME", str(tmp_path))

    def unexpected_ensure(_artifact: Artifact, **_kwargs: Any) -> Path:
        pytest.fail("path, status, and rule construction must not ensure artifacts")

    monkeypatch.setattr(Artifact, "ensure", unexpected_ensure)

    for artifact in (module.WMT19_GEC, module.WMT19_COLA):
        assert artifact.path() == tmp_path / artifact.name / artifact.revision
        assert artifact.status().state is ArtifactState.MISSING
    rule = module.model_v1_rule()
    assert rule.content_id == module._MODEL_V1_CONTENT_ID


def test_model_v2_factory_lazily_ensures_local_bicleaner_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_path = tmp_path / "bicleaner"
    ensures: list[Artifact] = []

    def ensure(artifact: Artifact, **kwargs: Any) -> Path:
        assert kwargs == {}
        ensures.append(artifact)
        return model_path

    monkeypatch.setattr(Artifact, "ensure", ensure)
    factory = module.ModelV2Factory()
    assert ensures == []

    quality = factory()

    assert ensures == [module.WMT19_BICLEANER]
    assert isinstance(quality.scorer, BicleanerAIScorer)
    assert quality.scorer.model == module.BICLEANER_MODEL
    assert quality.scorer.revision == module.BICLEANER_MODEL_REVISION
    assert quality.scorer.model_path == str(model_path.resolve())


def test_model_v2_artifact_path_status_and_rule_are_read_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MODELS_HOME", str(tmp_path))

    def unexpected_ensure(_artifact: Artifact, **_kwargs: Any) -> Path:
        pytest.fail("path, status, and rule construction must not ensure artifacts")

    monkeypatch.setattr(Artifact, "ensure", unexpected_ensure)
    artifact = module.WMT19_BICLEANER

    assert artifact.path() == tmp_path / artifact.name / artifact.revision
    assert artifact.status().state is ArtifactState.MISSING
    rule = module.model_v2_rule()
    assert rule.content_id == module._MODEL_V2_CONTENT_ID


def test_model_v2_batches_only_non_hard_rows_and_keeps_metrics_compact() -> None:
    scorer = _Scorer(
        {
            "The meeting was held in 2020.": 0.95,
            "The meeting was held in 2021.": 0.95,
            "Completely unrelated target.": 0.05,
            "Possibly related target.": 0.4,
        }
    )
    quality = module.ModelV2Quality(scorer)

    decisions = quality.call_batch(
        (
            _sample("会议于2020年举行。", "The meeting was held in 2020."),
            _sample("会议于2020年举行。", "The meeting was held in 2021."),
            _sample("会议今天举行。", "Completely unrelated target."),
            _sample("会议今天举行。", "Possibly related target."),
            _sample("欢迎{name}。", "Welcome {user}."),
        )
    )

    assert tuple(decision.label for decision in decisions) == (
        QualityLabel.ACCEPT,
        QualityLabel.REVIEW,
        QualityLabel.REJECT,
        QualityLabel.REVIEW,
        QualityLabel.REJECT,
    )
    assert scorer.calls == [
        (
            (
                "The meeting was held in 2020.",
                "The meeting was held in 2021.",
                "Completely unrelated target.",
                "Possibly related target.",
            ),
            (
                "会议于2020年举行。",
                "会议于2020年举行。",
                "会议今天举行。",
                "会议今天举行。",
            ),
        )
    ]
    assert "number_value_mismatch" in _flags(decisions[1])
    assert "bicleaner_score_reject" in _flags(decisions[2])
    assert "bicleaner_score_review" in _flags(decisions[3])
    assert "strict_placeholder_mismatch" in _flags(decisions[4])
    assert decisions[4].metrics["bicleaner_score"] is None
    assert set(decisions[0].metrics) == {
        "decision",
        "flags",
        "bicleaner_score",
        "source_chars",
        "target_chars",
        "char_ratio",
    }


def test_model_v2_prepared_boundary_keeps_inspection_order() -> None:
    scorer = _PreparedScorer(
        {
            "The meeting was held in 2020.": 0.95,
            "Completely unrelated target.": 0.05,
        }
    )
    quality = module.ModelV2Quality(scorer)
    samples = (
        _sample("会议于2020年举行。", "The meeting was held in 2020."),
        _sample("欢迎{name}。", "Welcome {user}."),
        _sample("会议今天举行。", "Completely unrelated target."),
    )

    prepared = quality.prepare_batch(samples)
    decisions = quality.score_prepared(prepared)

    assert tuple(decision.label for decision in decisions) == (
        QualityLabel.ACCEPT,
        QualityLabel.REJECT,
        QualityLabel.REJECT,
    )
    assert scorer.prepare_calls == [
        (
            ("The meeting was held in 2020.", "Completely unrelated target."),
            ("会议于2020年举行。", "会议今天举行。"),
        )
    ]
    assert scorer.score_calls == scorer.prepare_calls


def test_model_v2_reviews_complex_numbers() -> None:
    scorer = _Scorer({"The ratio is 3/4.": 0.95})

    decision = module.ModelV2Quality(scorer)(_sample("比例为¾。", "The ratio is 3/4."))

    assert decision.label == QualityLabel.REVIEW
    assert "complex_numbers" in _flags(decision)
    assert scorer.calls == [
        (("The ratio is 3/4.",), ("比例为¾。",)),
    ]


@pytest.mark.parametrize(
    "threshold",
    (module.BICLEANER_REJECT_MAX_SCORE, module.BICLEANER_ACCEPT_MIN_SCORE),
)
def test_model_v2_reviews_scores_inside_threshold_margin(threshold: float) -> None:
    state = module._State(
        source="示例。",
        target="Example.",
        source_chars=3,
        target_chars=8,
        char_ratio=8 / 3,
        hard=(),
        soft=(),
    )

    for score in (
        threshold - module.BICLEANER_THRESHOLD_MARGIN / 2,
        threshold + module.BICLEANER_THRESHOLD_MARGIN / 2,
    ):
        decision = module._decision(state, score)

        assert decision.label == QualityLabel.REVIEW
        assert "bicleaner_score_threshold_margin" in _flags(decision)


def test_model_v2_accepts_and_rejects_outside_threshold_margins() -> None:
    state = module._State(
        source="示例。",
        target="Example.",
        source_chars=3,
        target_chars=8,
        char_ratio=8 / 3,
        hard=(),
        soft=(),
    )
    epsilon = 0.0001

    rejected = module._decision(
        state,
        module.BICLEANER_REJECT_MAX_SCORE - module.BICLEANER_THRESHOLD_MARGIN - epsilon,
    )
    accepted = module._decision(
        state,
        module.BICLEANER_ACCEPT_MIN_SCORE + module.BICLEANER_THRESHOLD_MARGIN + epsilon,
    )

    assert rejected.label == QualityLabel.REJECT
    assert accepted.label == QualityLabel.ACCEPT


def test_published_model_rule_identities_and_policy_bindings_are_stable() -> None:
    model_v1 = wmt19.policy(wmt19.Filter.MODEL_V1).stages[1]
    model_v2 = wmt19.policy(wmt19.Filter.MODEL_V2).stages[0]

    assert (
        model_v1.rule.name,
        model_v1.rule.rule_id,
        model_v1.rule.version,
        model_v1.rule.content_id,
    ) == (
        "wmt19_zh_en_model_quality_v1",
        "wmt19_zh_en_model_quality",
        "1",
        "5c48c0efa9e57a1bf9474ab4520903063dcf74586f8f6aea80e389c7a6523689",
    )
    assert (
        model_v2.rule.name,
        model_v2.rule.rule_id,
        model_v2.rule.version,
        model_v2.rule.content_id,
    ) == (
        "wmt19_zh_en_model_quality_v2",
        "wmt19_zh_en_model_quality",
        "2",
        "a51516c64ba834c1781d67eaa094228a73d1cc9f83fd4e591490ca46b1cf8b0c",
    )
    assert model_v1.labels == model_v2.labels == ("accept",)
    assert model_v1.metrics is model_v2.metrics is True
