from __future__ import annotations

from collections import Counter
from typing import Any

import pytest
from anydataset.quality.rules import QualityLabel
from anydataset.types import Lang, Modality, Role, TextItem, TextMeta, TextView

from zhuyin.datasets import _wmt19_model_v2_quality as module


class _Classifier:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[str, ...], tuple[str, ...], dict[str, Any]]] = []

    def predict(
        self,
        english: list[str],
        chinese: list[str],
        **kwargs: Any,
    ) -> list[list[float]]:
        self.calls.append((tuple(english), tuple(chinese), kwargs))
        scores = {
            "The meeting was held in 2020.": 0.95,
            "The meeting was held in 2021.": 0.95,
            "Completely unrelated target.": 0.05,
            "Possibly related target.": 0.4,
            "Usable text.": 0.95,
            "Usable \ufffd text.": 0.95,
            "-4.4": 0.95,
        }
        return [[scores[text]] for text in english]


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


def test_model_v2_batches_bilingual_scores_and_preserves_review_findings(
    monkeypatch,
) -> None:
    classifier = _Classifier()
    monkeypatch.setattr(
        module,
        "_load_bicleaner_classifier",
        lambda device: classifier,
    )
    quality = module.ModelV2Quality(device="cuda:0")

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
    assert classifier.calls == [
        (
            (
                "The meeting was held in 2020.",
                "The meeting was held in 2021.",
                "Completely unrelated target.",
                "Possibly related target.",
            ),
            ("会议于2020年举行。", "会议于2020年举行。", "会议今天举行。", "会议今天举行。"),
            {
                "batch_size": 4,
                "calibrated": True,
                "raw": False,
                "verbose": 0,
            },
        )
    ]
    flags: list[list[Any]] = []
    for decision in decisions:
        value = decision.metrics["flags"]
        assert isinstance(value, list)
        flags.append(value)
    assert "number_value_mismatch" in flags[1]
    assert "bicleaner_score_reject" in flags[2]
    assert "bicleaner_score_review" in flags[3]
    assert "strict_placeholder_mismatch" in flags[4]
    assert "source" not in decisions[0].metrics
    assert "target" not in decisions[0].metrics


def test_model_v2_filter_rule_pins_identity() -> None:
    rule = module.model_v2_filter_rule()

    assert rule.name == module.MODEL_V2_FILTER_RULE
    assert rule.rule_id == module.MODEL_V2_FILTER_RULE_ID
    assert rule.version == module.MODEL_V2_FILTER_VERSION
    assert rule.content_id == module.MODEL_V2_FILTER_CONTENT_ID


@pytest.mark.parametrize(("existing", "expected"), [(None, "1"), ("0", "0")])
def test_bicleaner_uses_legacy_keras_before_tensorflow_import(
    monkeypatch,
    existing: str | None,
    expected: str,
) -> None:
    if existing is None:
        monkeypatch.delenv("TF_USE_LEGACY_KERAS", raising=False)
    else:
        monkeypatch.setenv("TF_USE_LEGACY_KERAS", existing)
    observed: list[str | None] = []

    def import_module(name: str) -> Any:
        if name == "tensorflow":
            observed.append(module.os.environ.get("TF_USE_LEGACY_KERAS"))
        raise ImportError(name)

    monkeypatch.setattr(module.importlib, "import_module", import_module)

    with pytest.raises(ImportError, match="requires bicleaner-ai"):
        module._load_bicleaner_classifier("cuda:0")

    assert observed == [expected]


def test_model_v2_routes_threshold_margin_to_review() -> None:
    state = module._State(
        source="示例。",
        target="Example.",
        source_chars=3,
        target_chars=8,
        char_ratio=8 / 3,
        hard_flags=(),
        soft_flags=(),
    )

    margin = module.BICLEANER_THRESHOLD_MARGIN
    for threshold in (
        module.BICLEANER_REJECT_MAX_SCORE,
        module.BICLEANER_ACCEPT_MIN_SCORE,
    ):
        for score in (threshold - margin / 2, threshold + margin / 2):
            decision = module._decision(state, score)
            assert decision.label == QualityLabel.REVIEW
            flags = decision.metrics["flags"]
            assert isinstance(flags, list)
            assert "bicleaner_score_threshold_margin" in flags

    assert (
        module._decision(
            state,
            module.BICLEANER_REJECT_MAX_SCORE - margin - 0.0001,
        ).label
        == QualityLabel.REJECT
    )
    assert (
        module._decision(
            state,
            module.BICLEANER_ACCEPT_MIN_SCORE + margin + 0.0001,
        ).label
        == QualityLabel.ACCEPT
    )


def test_model_v2_reviews_zero_width_control_chars(monkeypatch) -> None:
    classifier = _Classifier()
    monkeypatch.setattr(module, "_load_bicleaner_classifier", lambda device: classifier)

    decision = module.ModelV2Quality(device="cuda:0")(
        _sample("可\u200b用文本。", "Usable text.")
    )

    assert decision.label == QualityLabel.REVIEW
    flags = decision.metrics["flags"]
    assert isinstance(flags, list)
    assert "source_control_chars" in flags


@pytest.mark.parametrize(
    ("source", "target", "expected_flag"),
    [
        ("可\ufffd用文本。", "Usable text.", "source_replacement_chars"),
        ("可用文本。", "Usable \ufffd text.", "target_replacement_chars"),
    ],
)
def test_model_v2_reviews_unicode_replacement_chars(
    monkeypatch,
    source: str,
    target: str,
    expected_flag: str,
) -> None:
    classifier = _Classifier()
    monkeypatch.setattr(module, "_load_bicleaner_classifier", lambda device: classifier)

    decision = module.ModelV2Quality(device="cuda:0")(_sample(source, target))

    assert decision.label == QualityLabel.REVIEW
    flags = decision.metrics["flags"]
    assert isinstance(flags, list)
    assert expected_flag in flags


def test_model_v2_reviews_short_identical_text(monkeypatch) -> None:
    classifier = _Classifier()
    monkeypatch.setattr(module, "_load_bicleaner_classifier", lambda device: classifier)

    decision = module.ModelV2Quality(device="cuda:0")(_sample(" -4.4 ", "-4.4"))

    assert decision.label == QualityLabel.REVIEW
    flags = decision.metrics["flags"]
    assert isinstance(flags, list)
    assert "identical_text" in flags


def test_model_v2_does_not_parse_hyphenated_year_as_negative() -> None:
    assert module._number_values("mid-1980s", Lang.EN, "1980年代") == (
        module._number_values("1980年代", Lang.ZH, "mid-1980s")
    )


@pytest.mark.parametrize(
    ("source", "target"),
    [
        ("人口达到6.8亿。", "The population reached 680 million."),
        ("该国有16亿人口。", "The country has 1.6 billion people."),
        ("投资额为2.7亿元。", "The investment was 270 million yuan."),
        ("总额为1 000亿美元。", "The total was $100 billion."),
        ("全球经济产值为70万亿美元。", "The $70-trillion global economy."),
        ("流入超过1万多亿美元。", "More than $1 trillion flowed in."),
        ("统计期为2008—2009年。", "The period was 2008-2009."),
        ("统计期为2008至2009年。", "The period was 2008~2009."),
        ("这发生在20世纪90年代。", "This happened in the 1990s."),
        ("会议于2020年11月举行。", "The meeting was held in November 2020."),
        ("FOMC9月会议。", "The FOMC September meeting."),
        ("柏林－19年来一直如此。", "BERLIN – This has been true for 19 years."),
        ("会议于２０２０年１１月举行。", "The meeting was held in November 2020."),
    ],
)
def test_number_values_recognize_conservative_cross_lingual_equivalence(
    source: str,
    target: str,
) -> None:
    assert module._number_values(source, Lang.ZH, target) == module._number_values(
        target,
        Lang.EN,
        source,
    )


@pytest.mark.parametrize(
    ("source", "target"),
    [
        ("价格是128美元。", "The price was $218."),
        ("价格是21美元和35美元。", "The prices were $24 and $37."),
        ("比例从40%上升。", "The proportion rose from 60%."),
        ("事情发生在1999年。", "It happened in 1990."),
        ("2020年和2020年各举行一次。", "It was held once in 2020."),
        ("会议于2020年5月举行。", "The meeting may happen in 2020."),
        ("资源为3兆美元。", "The resources totaled $3 trillion."),
    ],
)
def test_number_values_preserve_real_mismatches(source: str, target: str) -> None:
    assert module._number_values(source, Lang.ZH, target) != module._number_values(
        target,
        Lang.EN,
        source,
    )


def test_english_may_is_only_a_month_with_matching_chinese_month() -> None:
    assert module._number_values("It may help.", Lang.EN, "这也许有帮助。") == Counter()


def test_nfkc_does_not_turn_mojibake_fraction_separator_into_numbers() -> None:
    source, target = module._number_value_pair(
        "这最终取决于判断¾这只是多种判断之一。",
        "It depends on a judgment – one of many judgments.",
    )

    assert source == target == Counter()
    assert module._number_value_pair("比例为¾。", "The ratio is 3/4.")[0] != (
        module._number_value_pair("比例为¾。", "The ratio is 3/4.")[1]
    )
