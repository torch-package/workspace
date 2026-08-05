from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, cast

import pytest
from anydataset.filter import FilterApplyResult
from anydataset.types import Lang, Modality, Role, TextItem, TextMeta, TextView

from scripts.wmt19 import filter as script


def test_config_accepts_explicit_filter_input_id() -> None:
    args = script.parse_args(
        [
            "--split",
            "train[:4096]",
            "--input-id",
            "wmt19-model-v1-probe-125-bs256",
            "--devices",
            "cuda:0,cuda:1",
        ]
    )

    config = script.config_from_args(args)

    assert config.input_id == "wmt19-model-v1-probe-125-bs256"
    assert config.devices == ("cuda:0", "cuda:1")


def test_config_selects_model_v2_raw_filter() -> None:
    args = script.parse_args(
        [
            "--filter",
            "model_v2",
            "--split",
            "train[:100000]",
            "--devices",
            "cuda:0",
        ]
    )

    config = script.config_from_args(args)

    assert config.filter == script.wmt19.Filter.MODEL_V2
    assert config.reports_dir.parts[-2:] == ("model_v2", "train__100000_")


def test_config_requires_metrics_for_sample_audit() -> None:
    args = script.parse_args(["--audit-samples-per-label", "2", "--no-metrics"])

    with pytest.raises(ValueError, match="audit samples require metrics"):
        script.config_from_args(args)


def test_audit_writes_text_samples_and_score_summary(tmp_path) -> None:
    samples = (
        _sample("样本一", "Sample one."),
        _sample("样本二", "Sample two."),
        _sample("样本三", "Sample three."),
    )

    class _Dataset:
        base = samples

        def iter_metrics(self):
            yield {
                "index": 0,
                "label": "accept",
                "metrics": {"bicleaner_score": 0.9, "flags": []},
            }
            yield {
                "index": 1,
                "label": "review",
                "metrics": {
                    "bicleaner_score": 0.4,
                    "flags": ["bicleaner_score_review"],
                },
            }
            yield {
                "index": 2,
                "label": "reject",
                "metrics": {"bicleaner_score": None, "flags": ["empty_text"]},
            }

    result = SimpleNamespace(dataset=_Dataset())
    summary = script._audit(  # pyright: ignore[reportPrivateUsage]
        cast(FilterApplyResult, result),
        tmp_path,
        samples_per_label=1,
    )

    rows = [json.loads(line) for line in (tmp_path / "sample_audit.jsonl").read_text().splitlines()]
    assert [row["label"] for row in rows] == ["accept", "reject", "review"]
    assert rows[0]["source"] == "样本一"
    assert rows[0]["target"] == "Sample one."
    assert summary["label_counts"] == {"accept": 1, "review": 1, "reject": 1}
    assert summary["scores"]["reject"]["missing"] == 1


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
